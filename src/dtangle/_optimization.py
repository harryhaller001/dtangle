"""dtangle2 constrained optimization engine."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import optimize

_TINY = np.finfo(float).tiny


def weighted_var(x: np.ndarray, w: np.ndarray) -> float:
    """Weighted variance using the reliability-weights formula."""
    sum_w = float(w.sum())
    sum_w2 = float((w**2).sum())
    denom = sum_w**2 - sum_w2
    if abs(denom) < 1e-15:
        return float("nan")
    mean_w = float((x * w).sum()) / sum_w
    return float((sum_w / denom) * float((w * (x - mean_w) ** 2).sum()))


def simplex_sample(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n points uniformly from the k-dimensional probability simplex."""
    e = rng.exponential(1.0, size=(n, k))
    return e / e.sum(axis=1, keepdims=True)


def _loss(
    p: np.ndarray,
    y_lin: np.ndarray,
    Z_lin: np.ndarray,
    W: np.ndarray,
    fit_scale: Callable[[np.ndarray], np.ndarray],
    loss_smry: str,
) -> float:
    """Loss for a single mixture sample (y_lin and Z_lin are in linear scale)."""
    predicted = np.maximum(p @ Z_lin, _TINY)
    y_safe = np.maximum(y_lin, _TINY)
    diff = fit_scale(y_safe) - fit_scale(predicted)
    if loss_smry == "L2":
        val = float(np.sum((W * diff) ** 2))
    else:
        val = weighted_var(diff, W)
    return val if np.isfinite(val) else float("inf")


def _residuals(
    p: np.ndarray,
    y_lin: np.ndarray,
    Z_lin: np.ndarray,
    fit_scale: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Residuals for a single mixture sample."""
    predicted = np.maximum(p @ Z_lin, _TINY)
    y_safe = np.maximum(y_lin, _TINY)
    return fit_scale(y_safe) - fit_scale(predicted)


def compute_weights(
    y: np.ndarray,
    pure_samples: list[np.ndarray],
    marker_idx: np.ndarray,
    weights: str | np.ndarray | None,
    fit_scale: Callable[[np.ndarray], np.ndarray],
    inv_scale: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Compute normalized per-gene weights for the optimization.

    Args:
        y: Full combined expression matrix (pure + mixture rows).
        pure_samples: List of row-index arrays for each cell type's pure samples.
        marker_idx: Column indices of all marker genes (concatenated across types).
        weights: None for uniform, "variance" for inverse-variance, or a numeric array.
        fit_scale: Transformation applied inside the loss (e.g. np.log).
        inv_scale: Inverse of the data transformation (e.g. 2**x for log2 data).

    Returns:
        Normalized weight vector of length len(marker_idx).
    """
    n_markers = len(marker_idx)
    if weights is None:
        W = np.ones(n_markers, dtype=float)
    elif isinstance(weights, str) and weights == "variance":
        # Pooled variance in fit_scale(inv_scale(Y)) space at marker genes.
        yss = fit_scale(np.maximum(inv_scale(y[:, marker_idx]), _TINY))
        ss_total = np.zeros(n_markers, dtype=float)
        for rows in pure_samples:
            yg = yss[rows, :]
            ss_total += np.sum((yg - yg.mean(axis=0)) ** 2, axis=0)
        dof = max(sum(len(r) for r in pure_samples) - len(pure_samples), 1)
        var_est = ss_total / dof
        med = np.median(var_est)
        if med > 0:
            var_est = np.maximum(var_est, med)
        W = 1.0 / np.maximum(var_est, _TINY)
    else:
        w_arr = np.asarray(weights, dtype=float)
        # If length matches n_genes, subset to marker positions; otherwise use as-is.
        W = w_arr[marker_idx] if len(w_arr) == y.shape[1] else w_arr.copy()

    total = float(np.nansum(W))
    return W / total if total > 0 else W


def _build_init_pop(k: int, ninit: int, p0: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Build the initial population for differential evolution.

    Rows: p0 (1), identity basis (k), uniform (1), simplex samples (ninit).
    """
    basis = np.eye(k)
    uniform = np.full((1, k), 1.0 / k)
    simplex_pts = simplex_sample(ninit, k, rng)
    return np.vstack([p0.reshape(1, k), basis, uniform, simplex_pts])


def _optimize_one(
    x_lin: np.ndarray,
    Z_lin: np.ndarray,
    W: np.ndarray,
    p0: np.ndarray,
    optim_opts: dict,
    fit_scale: Callable[[np.ndarray], np.ndarray],
    loss_smry: str,
    rng: np.random.Generator,
    verbose: bool,
) -> np.ndarray:
    """Run differential-evolution optimization for a single mixture sample.

    Args:
        x_lin: Linear-scale expression vector for one mixture sample (n_markers,).
        Z_lin: Linear-scale reference means per cell type (K, n_markers).
        W: Normalized gene weights (n_markers,).
        p0: Initial proportion estimate (K,).
        optim_opts: Optimization settings dict.
        fit_scale: Transformation used inside the loss.
        loss_smry: "var" or "L2".
        rng: Random number generator (used for reproducible simplex samples and DE).
        verbose: Pass disp=True to differential_evolution.

    Returns:
        Raw optimized proportion vector popt (K,), clipped to [0, 1].
    """
    K = Z_lin.shape[0]
    constr_type = optim_opts.get("constr", "box")
    maxiter = int(optim_opts.get("maxiter", 5000))
    tol = float(optim_opts.get("convtol", 1e-12))
    ninit = int(optim_opts.get("ninit", 20))

    if constr_type == "eq_solve":
        # Optimize K-1 free parameters; last = max(1 - sum, 0).
        bounds = [(0.0, 1.0)] * (K - 1)

        def obj_ineq(pm1: np.ndarray) -> float:
            p_full = np.append(pm1, max(1.0 - float(pm1.sum()), 0.0))
            return _loss(p_full, x_lin, Z_lin, W, fit_scale, loss_smry)

        init_pop = np.clip(_build_init_pop(K, ninit, p0, rng)[:, :-1], 0.0, 1.0)
        result = optimize.differential_evolution(
            obj_ineq,
            bounds=bounds,
            maxiter=maxiter,
            tol=tol,
            init=init_pop,
            seed=rng,
            disp=verbose,
        )
        pm1 = np.clip(result.x, 0.0, 1.0)
        popt = np.append(pm1, max(1.0 - float(pm1.sum()), 0.0))
    else:
        bounds = [(0.0, 1.0)] * K
        de_kwargs: dict = {
            "bounds": bounds,
            "maxiter": maxiter,
            "tol": tol,
            "init": np.clip(_build_init_pop(K, ninit, p0, rng), 0.0, 1.0),
            "seed": rng,
            "disp": verbose,
        }
        if constr_type == "ineq":
            de_kwargs["constraints"] = optimize.LinearConstraint(np.ones((1, K)), lb=0.0, ub=1.0)
        elif constr_type == "eq":
            de_kwargs["constraints"] = optimize.LinearConstraint(np.ones((1, K)), lb=1.0, ub=1.0)

        def obj(p: np.ndarray) -> float:
            return _loss(p, x_lin, Z_lin, W, fit_scale, loss_smry)

        result = optimize.differential_evolution(obj, **de_kwargs)
        popt = np.clip(result.x, 0.0, 1.0)

    return popt


def dtangle2_est_phats(
    y: np.ndarray,
    pure_samples: list[np.ndarray],
    markers: dict[str, np.ndarray],
    weights: str | np.ndarray | None,
    optim_opts: dict | None,
    sto: bool,
    inv_scale: Callable[[np.ndarray], np.ndarray],
    dtangle_init_estimates: np.ndarray | None,
    fit_scale: Callable[[np.ndarray], np.ndarray],
    loss_smry: str,
    seed: int | None,
    verbose: bool,
) -> dict:
    """Estimate proportions via constrained optimization for all mixture samples.

    Args:
        y: Full combined expression matrix with pure rows first (n_total, n_genes).
        pure_samples: List of row-index arrays per cell type.
        markers: Dict mapping cell type → marker gene column indices.
        weights: Gene weights: None, "variance", or numeric array.
        optim_opts: Optimization options (maxiter, ninit, convtol, constr, constrtol).
        sto: Normalize final estimates to sum to one.
        inv_scale: Inverse of the data transformation.
        dtangle_init_estimates: Optional dtangle1 estimates for mixture samples (n_mix, K).
        fit_scale: Transformation applied inside the loss.
        loss_smry: "var" or "L2".
        seed: Integer seed for reproducibility.
        verbose: Print per-sample progress and optimization details.

    Returns:
        Dict with keys: phats, W, resids_hat, resids_opt, loss_hat, loss_opt, popt.
    """
    opts: dict = {
        "maxiter": 5000,
        "ninit": 20,
        "convtol": 1e-12,
        "constr": "box",
        "constrtol": 1e-6,
    }
    if optim_opts:
        opts.update(optim_opts)

    rng = np.random.default_rng(seed)

    all_markers = np.concatenate(list(markers.values()))
    pure_rows = np.concatenate(pure_samples)
    mix_mask = np.ones(y.shape[0], dtype=bool)
    mix_mask[pure_rows] = False
    mix_rows = np.where(mix_mask)[0]

    # X: mixture samples at marker genes, transformed to linear scale.
    X = inv_scale(y[np.ix_(mix_rows, all_markers)])

    # Z: mean reference profile per cell type at marker genes, in linear scale.
    # Mean is taken in log space first (geometric mean of linear values).
    K = len(pure_samples)
    Z = np.zeros((K, len(all_markers)), dtype=float)
    for i, rows in enumerate(pure_samples):
        Z[i] = inv_scale(np.mean(y[np.ix_(rows, all_markers)], axis=0))

    W = compute_weights(y, pure_samples, all_markers, weights, fit_scale, inv_scale)

    n_mix = X.shape[0]
    P0 = np.full((n_mix, K), 1.0 / K)
    if dtangle_init_estimates is not None and dtangle_init_estimates.shape == (n_mix, K):
        P0 = dtangle_init_estimates

    popt_all = np.zeros((n_mix, K))
    phat_all = np.zeros((n_mix, K))
    resids_opt: list[np.ndarray] = []
    resids_hat: list[np.ndarray] = []
    loss_opt_list: list[float] = []
    loss_hat_list: list[float] = []

    for i in range(n_mix):
        if verbose:
            print(f"====> {i + 1}")

        popt = _optimize_one(X[i], Z, W, P0[i], opts, fit_scale, loss_smry, rng, verbose)
        psum = float(popt.sum())
        phat = popt / psum if psum > 0 else popt.copy()

        popt_all[i] = popt
        phat_all[i] = phat
        resids_opt.append(_residuals(popt, X[i], Z, fit_scale))
        resids_hat.append(_residuals(phat, X[i], Z, fit_scale))
        loss_opt_list.append(_loss(popt, X[i], Z, W, fit_scale, loss_smry))
        loss_hat_list.append(_loss(phat, X[i], Z, W, fit_scale, loss_smry))

    return {
        "phats": phat_all if sto else popt_all,
        "W": W,
        "resids_hat": resids_hat,
        "resids_opt": resids_opt,
        "loss_hat": loss_hat_list,
        "loss_opt": loss_opt_list,
        "popt": popt_all,
    }
