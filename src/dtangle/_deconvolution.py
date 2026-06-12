"""Public deconvolution API."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData

from dtangle._estimation import baseline_exprs, est_phats
from dtangle._input import combine_inputs, extract_input
from dtangle._markers import get_gamma, process_markers
from dtangle._optimization import dtangle2_est_phats


def _pure_samples_from_reference_obs(reference: AnnData, reference_annotation_col: str) -> Mapping[str, Sequence[str]]:
    if reference_annotation_col not in reference.obs.columns:
        raise KeyError(f"AnnData .obs has no '{reference_annotation_col}' column")

    labels = np.asarray(reference.obs[reference_annotation_col], dtype=object)
    if pd.isna(labels).any():
        raise ValueError(f"AnnData .obs['{reference_annotation_col}'] contains missing values")

    resolved: dict[str, list[str]] = {}
    sample_names = reference.obs_names.astype(str).tolist()
    for sample_name, label in zip(sample_names, labels.tolist(), strict=True):
        cell_type = str(label)
        resolved.setdefault(cell_type, []).append(str(sample_name))

    if not resolved:
        raise ValueError("references AnnData must contain at least one sample")

    return resolved


def deconvolut(
    Y: AnnData,
    references: AnnData,
    reference_annotation_col: str,
    n_markers: int | float | Sequence[int | float] | None = None,
    data_type: str | None = None,
    gamma: float | None = None,
    markers: Mapping[str, Sequence[int | str]] | Sequence[Sequence[int | str]] | None = None,
    marker_method: Literal["ratio", "regression", "diff", "p.value"] = "ratio",
    summary_fn: Callable[[np.ndarray], float] = np.mean,
    *,
    layer: str | None = None,
    var_key: str | None = None,
    key_added: str = "dtangle",
    copy: bool = False,
) -> AnnData | None:
    """Estimate cell type mixing proportions using a dtangle-style estimator.

    Args:
        Y: Mixture expression AnnData with shape (samples, genes).
        references: Reference expression AnnData where each row is a pure sample.
        reference_annotation_col: AnnData .obs column in references containing cell
            type annotations used to group pure samples.
        n_markers: Marker count control. Supports scalar integer, per-type integer
            vector, scalar fraction in (0,1), or per-type fraction vector.
        data_type: Optional data type key used to choose built-in gamma.
        gamma: Optional explicit gamma overriding data_type.
        markers: Optional marker indices per cell type. If omitted, markers are
            computed internally using marker_method.
        marker_method: Marker ranking method: ratio, regression, diff, p.value.
        summary_fn: Summary function used by baseline and per-sample aggregation.
        layer: Optional AnnData layer key to use instead of X.
        var_key: Optional adata.var key used for feature alignment and marker names.
        key_added: Output key for AnnData mode.
        copy: Return modified AnnData in AnnData mode.

    Returns:
        None (in-place) or AnnData if copy=True. Results are written to
        adata.obsm[key_added] and adata.uns[key_added].
    """
    if not isinstance(Y, AnnData):
        raise TypeError("Y must be AnnData")
    if not isinstance(references, AnnData):
        raise TypeError("references must be AnnData")

    if gamma is None:
        gamma = get_gamma(data_type)

    if gamma <= 0:
        raise ValueError("gamma must be > 0")

    pure_samples = _pure_samples_from_reference_obs(references, reference_annotation_col)

    y_in = extract_input(Y, layer=layer, var_key=var_key)
    ref_in = extract_input(references, layer=layer, var_key=var_key)

    prepared, pure_input_rows = combine_inputs(y_in, ref_in, pure_samples)

    marker_list, marker_counts = process_markers(
        prepared.y,
        prepared.pure_samples,
        prepared.cell_types,
        prepared.gene_names,
        n_markers=n_markers,
        markers=markers,
        marker_method=marker_method,
        gamma=gamma,
    )

    baseline = baseline_exprs(prepared.y, prepared.pure_samples, marker_list, summary_fn=summary_fn)
    estimates_all = est_phats(prepared.y, marker_list, baseline, gamma=gamma, summary_fn=summary_fn)

    keep_rows = np.ones(estimates_all.shape[0], dtype=bool)
    keep_rows[pure_input_rows] = False
    estimates = estimates_all[keep_rows, :]
    sample_names = y_in.sample_names

    estimates_df = pd.DataFrame(estimates, index=pd.Index(sample_names), columns=pd.Index(prepared.cell_types))

    marker_names = {
        ct: prepared.gene_names[np.asarray(vals, dtype=int)].astype(str).tolist() for ct, vals in marker_list.items()
    }

    adata = Y.copy() if copy else Y
    adata.obsm[key_added] = estimates_df
    adata.uns[key_added] = {
        "markers": marker_names,
        "n_markers": np.asarray(marker_counts, dtype=int),
        "gamma": float(gamma),
        "marker_method": marker_method,
        "cell_types": prepared.cell_types,
    }
    return adata if copy else None


def deconvolut2(
    Y: AnnData,
    references: AnnData,
    reference_annotation_col: str,
    n_markers: int | float | Sequence[int | float] | None = None,
    markers: Mapping[str, Sequence[int | str]] | Sequence[Sequence[int | str]] | None = None,
    marker_method: Literal["ratio", "regression", "diff", "p.value"] = "ratio",
    weights: str | np.ndarray | None = None,
    sto: bool = True,
    inv_scale: Callable[[np.ndarray], np.ndarray] = lambda x: np.power(2.0, x),
    fit_scale: Callable[[np.ndarray], np.ndarray] = np.log,
    loss_smry: str = "var",
    dtangle_init: bool = True,
    seed: int | None = None,
    verbose: bool = False,
    optim_opts: dict | None = None,
    *,
    layer: str | None = None,
    var_key: str | None = None,
    key_added: str = "dtangle2",
    copy: bool = False,
) -> AnnData | None:
    """Estimate cell type mixing proportions using the constrained dtangle2 estimator.

    Unlike :func:`deconvolut`, dtangle2 finds proportions via global constrained
    optimization rather than a closed-form solution, which allows gene weighting,
    explicit sum-to-one enforcement, and a choice of loss function.

    Args:
        Y: Mixture expression AnnData with shape (samples, genes).
        references: Reference expression AnnData where each row is a pure sample.
        reference_annotation_col: AnnData .obs column in references containing cell
            type annotations used to group pure samples.
        n_markers: Marker count control. Supports scalar integer, per-type integer
            vector, scalar fraction in (0,1), or per-type fraction vector.
        markers: Optional marker indices per cell type. Computed internally if None.
        marker_method: Marker ranking method: ratio, regression, diff, p.value.
        weights: Gene weights for the optimization. None for uniform weights,
            "variance" for inverse pooled-variance weighting (requires >1 reference
            per type), or a numeric array of length n_genes.
        sto: Re-normalize final estimates so that proportions sum to one.
        inv_scale: Inverse of the data transformation applied before optimization.
            Defaults to 2**x, assuming log2-transformed input data.
        fit_scale: Transformation applied inside the optimization loss. Defaults
            to np.log (natural log).
        loss_smry: Loss function summary: "var" to minimise the weighted variance
            of residuals (default), or "L2" to minimise the weighted sum of squares.
        dtangle_init: Initialise the optimiser from dtangle1 estimates. Recommended.
        seed: Integer random seed for reproducibility.
        verbose: Print per-sample progress and optimiser diagnostics.
        optim_opts: Optional dict overriding optimisation defaults. Recognised keys:
            constr ("box", "ineq", "eq", "eq_solve"), ninit, maxiter, convtol,
            constrtol.
        layer: Optional AnnData layer key to use instead of X.
        var_key: Optional adata.var key used for feature alignment and marker names.
        key_added: Output key for AnnData obsm/uns.
        copy: Return a modified AnnData copy instead of writing in-place.

    Returns:
        None (in-place) or AnnData if copy=True. Results are written to
        adata.obsm[key_added] (proportion DataFrame) and adata.uns[key_added]
        (markers, n_markers, weights, cell_types, and a diag sub-dict with
        resids_hat, resids_opt, loss_hat, loss_opt, p_opt).
    """
    if not isinstance(Y, AnnData):
        raise TypeError("Y must be AnnData")
    if not isinstance(references, AnnData):
        raise TypeError("references must be AnnData")
    if loss_smry not in ("var", "L2"):
        raise ValueError("loss_smry must be 'var' or 'L2'")

    pure_samples_map = _pure_samples_from_reference_obs(references, reference_annotation_col)

    y_in = extract_input(Y, layer=layer, var_key=var_key)
    ref_in = extract_input(references, layer=layer, var_key=var_key)

    prepared, pure_input_rows = combine_inputs(y_in, ref_in, pure_samples_map)

    # gamma=1 is fixed in dtangle2 (transformation is handled by fit/inv_scale).
    marker_list, marker_counts = process_markers(
        prepared.y,
        prepared.pure_samples,
        prepared.cell_types,
        prepared.gene_names,
        n_markers=n_markers,
        markers=markers,
        marker_method=marker_method,
        gamma=1.0,
    )

    dtangle_init_estimates: np.ndarray | None = None
    if dtangle_init:
        baseline = baseline_exprs(prepared.y, prepared.pure_samples, marker_list, summary_fn=np.mean)
        all_estimates = est_phats(prepared.y, marker_list, baseline, gamma=1.0, summary_fn=np.mean)
        mix_mask = np.ones(all_estimates.shape[0], dtype=bool)
        mix_mask[pure_input_rows] = False
        dtangle_init_estimates = all_estimates[mix_mask]

    result = dtangle2_est_phats(
        y=prepared.y,
        pure_samples=prepared.pure_samples,
        markers=marker_list,
        weights=weights,
        optim_opts=optim_opts,
        sto=sto,
        inv_scale=inv_scale,
        dtangle_init_estimates=dtangle_init_estimates,
        fit_scale=fit_scale,
        loss_smry=loss_smry,
        seed=seed,
        verbose=verbose,
    )

    sample_names = y_in.sample_names
    estimates_df = pd.DataFrame(
        result["phats"],
        index=pd.Index(sample_names),
        columns=pd.Index(prepared.cell_types),
    )

    marker_names = {
        ct: prepared.gene_names[np.asarray(vals, dtype=int)].astype(str).tolist() for ct, vals in marker_list.items()
    }

    adata = Y.copy() if copy else Y
    adata.obsm[key_added] = estimates_df
    adata.uns[key_added] = {
        "markers": marker_names,
        "n_markers": np.asarray(marker_counts, dtype=int),
        "marker_method": marker_method,
        "cell_types": prepared.cell_types,
        "weights": result["W"],
        "diag": {
            "resids_hat": result["resids_hat"],
            "resids_opt": result["resids_opt"],
            "loss_hat": result["loss_hat"],
            "loss_opt": result["loss_opt"],
            "p_opt": result["popt"],
        },
    }
    return adata if copy else None
