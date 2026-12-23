"""
Sparse matrices in an AnnData give what the same values give dense.

Pseudobulk counts are often held sparse. The five functions of the pipeline
that take an AnnData read its matrices as dense:

    compute_tmm_factors   .X, the counts
    filter_by_expr        .X, the counts
    log2cpm               .X, the counts, kept as .layers["counts"]
    estimate_weights      .X, the log2 counts per million, and
                          .layers["counts"] for the genes of zeros and, when
                          .obs has no "lib_size", for the library sizes
    fit_models            .X, the response, and .layers["weights"]

The rule tested here: each of those matrices given as a sparse matrix, in
compressed sparse row or column form, or as a sparse array, gives the result
of the same values given dense, to the last bit. Each matrix is made dense
before any arithmetic, so there is nothing for the form to change.

The array forms of the functions, given a sparse matrix or array in place of
a numpy array, do not agree with one another in 0.2.1, and are pinned as they
are: compute_tmm_factors, filter_by_expr and log2cpm refuse it with TypeError
and say to call .toarray(); fit_models and estimate_weights make the response
and the weights dense and give the dense result.

The data: 12 samples, six donors with one sample in each of two conditions,
and 40 genes of counts with a donor effect, five of them zero in every sample.

Not covered here: a sparse counts argument to estimate_weights' array form;
other sparse forms, such as COO, which AnnData does not hold; the
memory used.
"""

import functools
import warnings

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import dreampy as dp

SEED = 11
N_DONORS = 6
N_SAMPLES = 2 * N_DONORS
N_GENES = 40
N_ZERO_GENES = 5

FORMULA = "~ condition + (1|donor)"
FORMULAS = [
    pytest.param("~ condition", id="fixed"),
    pytest.param(FORMULA, id="mixed"),
]

FORMS = {
    "csr_matrix": sparse.csr_matrix,
    "csc_matrix": sparse.csc_matrix,
    "csr_array": sparse.csr_array,
}
EACH_FORM = pytest.mark.parametrize("form", list(FORMS))


# =============================================================================
# The data
# =============================================================================


def _obs():
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], N_DONORS),
            "donor": np.repeat([f"d{i}" for i in range(N_DONORS)], 2),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )


def _var():
    return pd.DataFrame(index=[f"g{j:02d}" for j in range(N_GENES)])


@functools.cache
def _counts():
    """Samples by genes, whole numbers, the last genes zero in every sample."""
    rng = np.random.default_rng(SEED)
    means = rng.uniform(5.0, 500.0, size=N_GENES)
    donor = np.repeat(rng.normal(0.0, 0.4, size=(N_DONORS, N_GENES)), 2, axis=0)
    counts = rng.poisson(means[None, :] * np.exp(donor)).astype(np.int64)
    counts[:, N_GENES - N_ZERO_GENES :] = 0
    return counts


def _counts_as(form):
    return _counts() if form is None else FORMS[form](_counts())


def _quietly(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _counts_anndata(form=None):
    """The counts as an AnnData, with .X dense or in the form named."""
    return anndata.AnnData(X=_counts_as(form), obs=_obs(), var=_var())


# =============================================================================
# The three functions of the counts
# =============================================================================


@functools.cache
def _tmm(form):
    return _quietly(dp.compute_tmm_factors, _counts_anndata(form), assay_col=None)


@EACH_FORM
@pytest.mark.parametrize("column", ["norm_factors", "lib_size"])
def test_compute_tmm_factors_from_sparse_counts(form, column):
    np.testing.assert_array_equal(
        _tmm(form).obs[column].to_numpy(), _tmm(None).obs[column].to_numpy()
    )


@functools.cache
def _filtered(form):
    return _quietly(dp.filter_by_expr, _counts_anndata(form), assay_col=None)


def test_filter_by_expr_removes_some_genes_and_keeps_others():
    """The comparison below is not of every gene, or of none."""
    assert 0 < _filtered(None).n_vars < N_GENES


@EACH_FORM
def test_filter_by_expr_from_sparse_counts(form):
    assert list(_filtered(form).var_names) == list(_filtered(None).var_names)


@functools.cache
def _log2cpm(form):
    return _quietly(dp.log2cpm, _counts_anndata(form))


@EACH_FORM
def test_log2cpm_from_sparse_counts(form):
    np.testing.assert_array_equal(_dense(_log2cpm(form).X), _dense(_log2cpm(None).X))


@EACH_FORM
def test_log2cpm_keeps_the_counts_it_was_given(form):
    np.testing.assert_array_equal(_dense(_log2cpm(form).layers["counts"]), _counts())


# =============================================================================
# estimate_weights
# =============================================================================


def _log2cpm_anndata():
    """Normalised, with dense log2 counts per million in .X and the counts in a layer."""
    normalised = _quietly(dp.compute_tmm_factors, _counts_anndata(), assay_col=None)
    return _quietly(dp.log2cpm, normalised)


def _with_sparse_x(pb, form):
    pb.X = FORMS[form](_dense(pb.X))
    return pb


def _with_sparse_counts(pb, form):
    pb.layers["counts"] = FORMS[form](_counts())
    return pb


def _with_sparse_counts_and_no_library_sizes(pb, form):
    pb.layers["counts"] = FORMS[form](_counts())
    pb.obs = pb.obs.drop(columns="lib_size")
    return pb


def _with_dense_counts_and_no_library_sizes(pb, form):
    pb.obs = pb.obs.drop(columns="lib_size")
    return pb


WEIGHTS_INPUTS = {
    "x": (_with_sparse_x, None),
    "counts_layer": (_with_sparse_counts, None),
    "library_sizes_from_counts_layer": (
        _with_sparse_counts_and_no_library_sizes,
        _with_dense_counts_and_no_library_sizes,
    ),
}


@functools.cache
def _weights(which, form):
    """The weights layer, from the input named with its matrix in the form named, or dense."""
    pb = _log2cpm_anndata()
    make_sparse, make_dense = WEIGHTS_INPUTS[which]
    if form is not None:
        pb = make_sparse(pb, form)
    elif make_dense is not None:
        pb = make_dense(pb, form)
    out = _quietly(dp.estimate_weights, pb, FORMULA, span=0.5, n_jobs=1)
    return _dense(out.layers["weights"])


def test_the_weights_are_finite_and_positive():
    """The comparisons below are not of NaN with NaN."""
    weights = _weights("x", None)
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0)


@EACH_FORM
@pytest.mark.parametrize("which", list(WEIGHTS_INPUTS))
def test_estimate_weights_from_a_sparse_matrix(which, form):
    np.testing.assert_array_equal(_weights(which, form), _weights(which, None))


# =============================================================================
# fit_models
# =============================================================================


@functools.cache
def _weighted_anndata():
    """Dense log2 counts per million in .X and dense weights in .layers["weights"]."""
    return _quietly(dp.estimate_weights, _log2cpm_anndata(), FORMULA, span=0.5, n_jobs=1)


def _fit_x_sparse(pb, form):
    pb.X = FORMS[form](_dense(pb.X))
    return pb


def _fit_weights_sparse(pb, form):
    pb.layers["weights"] = FORMS[form](_dense(pb.layers["weights"]))
    return pb


FIT_INPUTS = {"x": _fit_x_sparse, "weights_layer": _fit_weights_sparse}
FIT_FIELDS = ["coefficients", "stdev_unscaled", "sigma", "df_resid_test"]


@functools.cache
def _fit(formula, which, form):
    pb = _weighted_anndata().copy()
    if form is not None:
        pb = FIT_INPUTS[which](pb, form)
    return _quietly(dp.fit_models, pb, formula, ddf="Satterthwaite", n_jobs=1)


@pytest.mark.parametrize("formula", FORMULAS)
def test_every_feature_is_fitted(formula):
    """The comparisons below are not of failed features."""
    fit = _fit(formula, "x", None)
    statuses = {dp.FitStatus(int(code)) for code in np.asarray(fit.fit_status)}
    assert statuses <= {dp.FitStatus.SUCCESS, dp.FitStatus.BOUNDARY}


@EACH_FORM
@pytest.mark.parametrize("field", FIT_FIELDS)
@pytest.mark.parametrize("which", list(FIT_INPUTS))
@pytest.mark.parametrize("formula", FORMULAS)
def test_fit_models_from_a_sparse_matrix(formula, which, field, form):
    np.testing.assert_array_equal(
        getattr(_fit(formula, which, form), field), getattr(_fit(formula, which, None), field)
    )


# =============================================================================
# The array forms, given a sparse matrix
# =============================================================================


def _genes_by_samples(form):
    return FORMS[form](_counts().T)


@EACH_FORM
@pytest.mark.parametrize(
    "function",
    [dp.compute_tmm_factors, dp.filter_by_expr, dp.log2cpm],
    ids=lambda function: function.__name__,
)
def test_a_function_of_the_counts_refuses_a_sparse_array(function, form):
    with pytest.raises(TypeError, match=r"\.toarray\(\)"):
        function(_genes_by_samples(form))


@functools.cache
def _log2cpm_array():
    """Log2 counts per million, genes by samples, dense."""
    return _quietly(dp.log2cpm, _counts().T.astype(np.float64))


def _lib_size():
    return _counts().sum(axis=1).astype(np.float64)


@functools.cache
def _array_weights(form):
    Y = _log2cpm_array() if form is None else FORMS[form](_log2cpm_array())
    weights, _info = _quietly(
        dp.estimate_weights, Y, FORMULA, _obs(), _lib_size(), span=0.5, n_jobs=1
    )
    return weights


@EACH_FORM
def test_estimate_weights_takes_a_sparse_response_as_dense(form):
    np.testing.assert_array_equal(_array_weights(form), _array_weights(None))


@functools.cache
def _array_fit(formula, which, form):
    Y, weights = _log2cpm_array(), _array_weights(None)
    if form is not None and which == "response":
        Y = FORMS[form](Y)
    if form is not None and which == "weights":
        weights = FORMS[form](weights)
    return _quietly(
        dp.fit_models,
        Y,
        formula,
        _obs(),
        weights=weights,
        gene_names=np.asarray(_var().index),
        ddf="Satterthwaite",
        n_jobs=1,
    )


@EACH_FORM
@pytest.mark.parametrize("field", FIT_FIELDS)
@pytest.mark.parametrize("which", ["response", "weights"])
@pytest.mark.parametrize("formula", FORMULAS)
def test_fit_models_takes_a_sparse_array_as_dense(formula, which, field, form):
    np.testing.assert_array_equal(
        getattr(_array_fit(formula, which, form), field),
        getattr(_array_fit(formula, which, None), field),
    )
