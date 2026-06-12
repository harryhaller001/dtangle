from __future__ import annotations

import numpy as np
import pytest
from anndata import AnnData
from scipy import sparse

from dtangle import deconvolut, deconvolut2


def _toy_matrix() -> np.ndarray:
    # 4 samples x 3 genes with two clear pure groups.
    return np.array(
        [
            [3.0, 1.0, 0.0],
            [2.8, 1.1, 0.1],
            [0.3, 2.9, 0.1],
            [0.2, 3.1, 0.0],
        ],
        dtype=float,
    )


def _make_reference_adata() -> AnnData:
    reference = AnnData(X=_toy_matrix())
    reference.obs_names = ["r0", "r1", "r2", "r3"]
    reference.var_names = ["g0", "g1", "g2"]
    reference.obs["cell_type"] = ["A", "A", "B", "B"]
    return reference


def _make_mixture_adata() -> AnnData:
    mixture = AnnData(
        X=np.array(
            [
                [2.5, 1.4, 0.0],
                [0.5, 2.7, 0.1],
            ],
            dtype=float,
        )
    )
    mixture.obs_names = ["m0", "m1"]
    mixture.var_names = ["g0", "g1", "g2"]
    return mixture


def test_deconvolut_writes_to_obsm_and_uns_inplace() -> None:
    """Test that deconvolut writes results in-place for AnnData inputs."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()

    result = deconvolut(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        key_added="deconv",
    )

    assert result is None
    assert "deconv" in mixture.obsm
    assert "deconv" in mixture.uns
    assert list(mixture.obsm["deconv"].index) == ["m0", "m1"]
    assert list(mixture.obsm["deconv"].columns) == ["A", "B"]
    assert mixture.uns["deconv"]["markers"] == {"A": ["g0"], "B": ["g1"]}
    np.testing.assert_array_equal(mixture.uns["deconv"]["n_markers"], np.array([1, 1]))
    np.testing.assert_allclose(mixture.obsm["deconv"].to_numpy().sum(axis=1), np.ones(2), rtol=1e-8, atol=1e-8)


def test_deconvolut_groups_reference_samples_by_obs_key() -> None:
    """Test that reference samples are grouped by the provided annotation key."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()
    reference.obs["alt_label"] = ["L", "L", "B", "B"]

    result = deconvolut(
        mixture,
        reference,
        "alt_label",
        markers={"L": ["g0"], "B": ["g1"]},
        n_markers=1,
        key_added="by_label",
    )

    assert result is None
    assert "by_label" in mixture.obsm
    assert list(mixture.obsm["by_label"].columns) == ["L", "B"]


def test_deconvolut_raises_when_reference_annotation_missing() -> None:
    """Test that deconvolut raises when the reference annotation column is absent."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()
    with pytest.raises(KeyError, match="AnnData .obs has no 'accession' column"):
        deconvolut(mixture, reference, "accession", markers={"A": ["g0"], "B": ["g1"]}, n_markers=1)


def test_deconvolut_raises_when_reference_annotation_has_missing_values() -> None:
    """Test that deconvolut raises when the reference annotation contains NA values."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()
    reference.obs["cell_type"] = ["A", "A", None, "B"]
    with pytest.raises(ValueError, match="contains missing values"):
        deconvolut(mixture, reference, "cell_type", markers={"A": ["g0"], "B": ["g1"]}, n_markers=1)


def test_anndata_copy_mode_returns_new_object() -> None:
    """Test that deconvolut returns a new AnnData object when copy=True."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()

    out = deconvolut(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        copy=True,
        key_added="dt",
    )

    assert isinstance(out, AnnData)
    assert out is not mixture
    assert "dt" in out.obsm
    assert "dt" in out.uns
    assert "dt" not in mixture.obsm
    assert "dt" not in mixture.uns


def test_deconvolut_raises_for_invalid_gamma() -> None:
    """Test that deconvolut raises a ValueError when gamma is invalid."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()
    with pytest.raises(ValueError, match="gamma must be > 0"):
        deconvolut(mixture, reference, "cell_type", markers={"A": ["g0"], "B": ["g1"]}, gamma=0)


def test_deconvolut_raises_for_non_anndata_inputs() -> None:
    """Test that deconvolut requires AnnData objects for both Y and references."""
    reference = _make_reference_adata()
    mixture = _make_mixture_adata()

    with pytest.raises(TypeError, match="Y must be AnnData"):
        deconvolut(_toy_matrix(), reference, "cell_type", markers={"A": ["g0"], "B": ["g1"]}, n_markers=1)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="references must be AnnData"):
        deconvolut(mixture, _toy_matrix(), "cell_type", markers={"A": ["g0"], "B": ["g1"]}, n_markers=1)  # type: ignore[arg-type]


def test_deconvolut_raises_for_unknown_data_type() -> None:
    """Test that deconvolut raises a ValueError when an unknown data_type is provided."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()
    with pytest.raises(ValueError, match="Unknown data_type"):
        deconvolut(
            mixture,
            reference,
            "cell_type",
            markers={"A": ["g0"], "B": ["g1"]},
            data_type="not-a-real-type",
        )


def test_deconvolut_raises_for_unknown_marker_gene_name() -> None:
    """Test that deconvolut raises a ValueError when a marker gene name is not found in the data."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()

    with pytest.raises(ValueError, match="Unknown marker gene"):
        deconvolut(
            mixture,
            reference,
            "cell_type",
            markers={"A": ["g0"], "B": ["missing_gene"]},
            n_markers=1,
        )


def test_deconvolut_handles_sparse_reference_matrix() -> None:
    """Test that deconvolut accepts sparse reference matrices in AnnData.X."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()
    reference.X = sparse.csr_matrix(reference.X)

    result = deconvolut(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        key_added="sparse_ref",
    )

    assert result is None
    assert "sparse_ref" in mixture.obsm
    assert "sparse_ref" in mixture.uns
    np.testing.assert_allclose(mixture.obsm["sparse_ref"].to_numpy().sum(axis=1), np.ones(2), rtol=1e-8, atol=1e-8)


def test_deconvolut_handles_sparse_mixture_and_reference() -> None:
    """Test that deconvolut accepts sparse matrices for both mixture and reference."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()
    mixture.X = sparse.csr_matrix(mixture.X)
    reference.X = sparse.csc_matrix(reference.X)

    result = deconvolut(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        key_added="sparse_both",
    )

    assert result is None
    assert "sparse_both" in mixture.obsm
    np.testing.assert_allclose(mixture.obsm["sparse_both"].to_numpy().sum(axis=1), np.ones(2), rtol=1e-8, atol=1e-8)


def test_deconvolut_handles_sparse_layer_input() -> None:
    """Test that deconvolut accepts sparse matrices stored in AnnData layers."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()
    mixture.layers["counts"] = sparse.csr_matrix(mixture.X)
    reference.layers["counts"] = sparse.csr_matrix(reference.X)

    result = deconvolut(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        layer="counts",
        key_added="sparse_layer",
    )

    assert result is None
    assert "sparse_layer" in mixture.obsm
    np.testing.assert_allclose(mixture.obsm["sparse_layer"].to_numpy().sum(axis=1), np.ones(2), rtol=1e-8, atol=1e-8)


def test_deconvolut_sparse_and_dense_inputs_match() -> None:
    """Test that sparse and dense inputs produce identical deconvolution results."""
    dense_mixture = _make_mixture_adata()
    dense_reference = _make_reference_adata()

    sparse_mixture = _make_mixture_adata()
    sparse_reference = _make_reference_adata()
    sparse_mixture.X = sparse.csr_matrix(sparse_mixture.X)
    sparse_reference.X = sparse.csr_matrix(sparse_reference.X)

    deconvolut(
        dense_mixture,
        dense_reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        key_added="dense",
    )
    deconvolut(
        sparse_mixture,
        sparse_reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        key_added="sparse",
    )

    np.testing.assert_allclose(
        dense_mixture.obsm["dense"].to_numpy(),
        sparse_mixture.obsm["sparse"].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )


def test_deconvolut_handles_duplicate_reference_feature_names() -> None:
    """Test that deconvolut tolerates duplicated feature names in references."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()
    reference.var_names = ["g0", "g1", "g1"]

    result = deconvolut(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        key_added="dup_ref",
    )

    assert result is None
    assert "dup_ref" in mixture.obsm
    assert list(mixture.obsm["dup_ref"].columns) == ["A", "B"]


def test_deconvolut_handles_duplicate_mixture_feature_names() -> None:
    """Test that deconvolut tolerates duplicated feature names in mixtures."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()
    mixture.var_names = ["g0", "g1", "g1"]

    result = deconvolut(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        key_added="dup_mix",
    )

    assert result is None
    assert "dup_mix" in mixture.obsm
    assert list(mixture.obsm["dup_mix"].columns) == ["A", "B"]


# ---------------------------------------------------------------------------
# deconvolut2 tests
# ---------------------------------------------------------------------------

_FAST_OPTS = {"maxiter": 200, "ninit": 10}


def test_deconvolut2_writes_to_obsm_and_uns_inplace() -> None:
    """deconvolut2 writes results in-place and stores diagnostics."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()

    result = deconvolut2(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        seed=0,
        optim_opts=_FAST_OPTS,
        key_added="dt2",
    )

    assert result is None
    assert "dt2" in mixture.obsm
    assert "dt2" in mixture.uns
    assert list(mixture.obsm["dt2"].index) == ["m0", "m1"]
    assert list(mixture.obsm["dt2"].columns) == ["A", "B"]
    uns = mixture.uns["dt2"]
    assert "markers" in uns
    assert "n_markers" in uns
    assert "weights" in uns
    assert "cell_types" in uns
    assert "diag" in uns
    diag = uns["diag"]
    assert all(k in diag for k in ("resids_hat", "resids_opt", "loss_hat", "loss_opt", "p_opt"))


def test_deconvolut2_proportions_sum_to_one_with_sto() -> None:
    """When sto=True (default) proportions must sum to one."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()

    deconvolut2(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        sto=True,
        seed=0,
        optim_opts=_FAST_OPTS,
        key_added="dt2_sto",
    )

    row_sums = mixture.obsm["dt2_sto"].to_numpy().sum(axis=1)
    np.testing.assert_allclose(row_sums, np.ones(2), atol=1e-6)


def test_deconvolut2_seed_reproducibility() -> None:
    """Same seed must produce identical results across two runs."""

    def _run(key: str) -> np.ndarray:
        mix = _make_mixture_adata()
        ref = _make_reference_adata()
        deconvolut2(
            mix,
            ref,
            "cell_type",
            markers={"A": ["g0"], "B": ["g1"]},
            n_markers=1,
            seed=42,
            optim_opts=_FAST_OPTS,
            key_added=key,
        )
        return mix.obsm[key].to_numpy()

    np.testing.assert_array_equal(_run("run1"), _run("run2"))


def test_deconvolut2_loss_l2() -> None:
    """L2 loss variant should run and give valid proportions."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()

    deconvolut2(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        loss_smry="L2",
        seed=0,
        optim_opts=_FAST_OPTS,
        key_added="dt2_l2",
    )

    props = mixture.obsm["dt2_l2"].to_numpy()
    assert props.shape == (2, 2)
    np.testing.assert_allclose(props.sum(axis=1), np.ones(2), atol=1e-6)


def test_deconvolut2_variance_weights() -> None:
    """weights='variance' should run without error and produce valid proportions."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()

    deconvolut2(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        weights="variance",
        seed=0,
        optim_opts=_FAST_OPTS,
        key_added="dt2_var",
    )

    props = mixture.obsm["dt2_var"].to_numpy()
    assert props.shape == (2, 2)
    assert np.all(props >= 0)
    np.testing.assert_allclose(props.sum(axis=1), np.ones(2), atol=1e-6)


def test_deconvolut2_dtangle_init_false() -> None:
    """dtangle_init=False should use uniform initialization and still converge."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()

    deconvolut2(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        dtangle_init=False,
        seed=0,
        optim_opts=_FAST_OPTS,
        key_added="dt2_noinit",
    )

    props = mixture.obsm["dt2_noinit"].to_numpy()
    assert props.shape == (2, 2)
    np.testing.assert_allclose(props.sum(axis=1), np.ones(2), atol=1e-6)


def test_deconvolut2_constr_eq_solve() -> None:
    """eq_solve constraint should run and produce valid proportions."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()

    deconvolut2(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        seed=0,
        optim_opts={**_FAST_OPTS, "constr": "eq_solve"},
        key_added="dt2_eq_solve",
    )

    props = mixture.obsm["dt2_eq_solve"].to_numpy()
    assert props.shape == (2, 2)
    np.testing.assert_allclose(props.sum(axis=1), np.ones(2), atol=1e-6)


def test_deconvolut2_copy_mode() -> None:
    """copy=True returns a new AnnData and leaves the original untouched."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()

    out = deconvolut2(
        mixture,
        reference,
        "cell_type",
        markers={"A": ["g0"], "B": ["g1"]},
        n_markers=1,
        seed=0,
        optim_opts=_FAST_OPTS,
        key_added="dt2",
        copy=True,
    )

    assert isinstance(out, AnnData)
    assert out is not mixture
    assert "dt2" in out.obsm
    assert "dt2" not in mixture.obsm


def test_deconvolut2_raises_for_invalid_loss() -> None:
    """deconvolut2 raises ValueError for an unknown loss_smry value."""
    mixture = _make_mixture_adata()
    reference = _make_reference_adata()

    with pytest.raises(ValueError, match="loss_smry must be"):
        deconvolut2(
            mixture,
            reference,
            "cell_type",
            markers={"A": ["g0"], "B": ["g1"]},
            n_markers=1,
            loss_smry="invalid",
        )


def test_deconvolut2_raises_for_non_anndata() -> None:
    """deconvolut2 raises TypeError when inputs are not AnnData."""
    reference = _make_reference_adata()
    mixture = _make_mixture_adata()

    with pytest.raises(TypeError, match="Y must be AnnData"):
        deconvolut2(_toy_matrix(), reference, "cell_type")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="references must be AnnData"):
        deconvolut2(mixture, _toy_matrix(), "cell_type")  # type: ignore[arg-type]
