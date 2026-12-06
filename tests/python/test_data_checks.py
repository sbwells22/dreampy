"""
What fit_models and estimate_weights do with data they cannot use.

dreampy 0.1.2 checked one thing about the data: that the metadata has a row
per sample. Everything else was left to whatever the fitting code happened to
do with it, and that differed with the formula. One NaN in one gene stopped
the whole call under a formula with no random effect, and failed that one gene
under a formula with one. A weight of zero was raised to 1e-10 without a
message. A gene with the same value in every sample was reported as a
successful fit with a residual standard deviation near 1e-15.

The rules tested here:

    1. A weight that is negative, zero, NaN or infinite stops the call with a
       ValueError that says how many values in how many features. This follows
       variancePartition::dream, which stops with "All weights must be
       positive". A whole row of NaN weights is the one exception; it is
       tested with the weights that estimate_weights returns.
    2. A response that is not two-dimensional, and weights whose shape is not
       that of the response, stop the call with a ValueError that gives the
       shapes.
    3. A NaN or infinite value in the response stops the call with a
       ValueError that says how many values in how many features.
    4. Each of these stops before any feature is fitted, and does the same
       under a formula with and without a random effect, for array input and
       for AnnData input.
    5. A feature whose response has a variance below 1e-5 is a failed feature,
       with the message "Response variance is below the threshold". The other
       features are fitted as if it were not there. The threshold is that of
       variancePartition.
    6. A feature whose response the design explains exactly is a failed
       feature, with the message "Residual variance is zero". Its residual
       variance is at the level of rounding and is not exactly zero, so the
       0.1.2 rule did not catch it.
    7. When fit_models is given an AnnData with metadata passed separately,
       the sample names of the two are compared. Other names stop the call;
       the same names in another order stop it with a message that says so.
       Metadata with no names of its own, a default integer index, cannot be
       compared and is taken to be in the order of the data.
    8. estimate_weights reads the metadata of an AnnData from its .obs. Given
       an AnnData and metadata as well, it stops with a ValueError, as it does
       for a design. 0.1.2 ignored the metadata without a message, so weights
       could be estimated from one table and the model fitted from another.

Fits under the formula with a random effect run the installed optimiser, on
eight genes.

Not covered here: weights of the wrong shape inside an AnnData, which the
AnnData container refuses itself; the same comparison of sample names for a
design, which is tested with the design; worker processes.
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import dreampy as dp
from dreampy import fitting
from dreampy.de_types import FitStatus

SEED = 11
N_GENES = 8
N_DONORS = 6
N_SAMPLES = 2 * N_DONORS

FIXED = "~ condition"
MIXED = "~ condition + (1|donor)"
FORMULAS = [pytest.param(FIXED, id="fixed"), pytest.param(MIXED, id="mixed")]

LOW_VARIANCE_MESSAGE = "Response variance is below the threshold"
ZERO_RESIDUAL_MESSAGE = "Residual variance is zero"

RTOL = 1e-10


# =============================================================================
# The data
# =============================================================================


def _metadata():
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], N_DONORS),
            "donor": np.repeat([f"d{i}" for i in range(N_DONORS)], 2),
            "lib_size": np.full(N_SAMPLES, 1e6),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )


def _names(n_genes=N_GENES):
    return np.array([f"g{i:02d}" for i in range(n_genes)])


def _expression():
    """Log2 counts per million, genes by samples, with a donor effect and a spread of means."""
    rng = np.random.default_rng(SEED)
    donor_effect = np.repeat(rng.normal(0.0, 0.5, size=(N_GENES, N_DONORS)), 2, axis=1)
    noise = rng.normal(0.0, 0.3, size=(N_GENES, N_SAMPLES))
    return rng.uniform(2.0, 10.0, size=(N_GENES, 1)) + donor_effect + noise


def _good_weights():
    rng = np.random.default_rng(SEED + 1)
    return rng.uniform(0.5, 2.0, size=(N_GENES, N_SAMPLES))


def _unit_variance(seed):
    """Twelve values with mean 0 and a sample variance of exactly 1."""
    z = np.random.default_rng(seed).normal(size=N_SAMPLES)
    z = z - z.mean()
    return z / z.std(ddof=1)


def _anndata(Y, weights=None, metadata=None):
    """Samples by genes, as the pipeline passes it."""
    adata = AnnData(
        X=np.asarray(Y, dtype=np.float64).T.copy(),
        obs=_metadata() if metadata is None else metadata,
        var=pd.DataFrame(index=_names(np.shape(Y)[0])),
    )
    if weights is not None:
        adata.layers["weights"] = np.asarray(weights, dtype=np.float64).T.copy()
    return adata


# =============================================================================
# The entry points
# =============================================================================


def _fit_array(Y, formula, weights=None):
    return dp.fit_models(
        Y,
        formula,
        _metadata(),
        weights=weights,
        gene_names=_names(np.shape(Y)[0]),
        ddf=None,
        n_jobs=1,
        show_progress=False,
    )


def _fit_anndata(Y, formula, weights=None):
    """Weights, if any, passed as an argument beside the AnnData."""
    return dp.fit_models(
        _anndata(Y), formula, weights=weights, ddf=None, n_jobs=1, show_progress=False
    )


def _fit_anndata_layer(Y, formula, weights=None):
    """Weights, if any, read from .layers['weights']."""
    return dp.fit_models(
        _anndata(Y, weights=weights), formula, ddf=None, n_jobs=1, show_progress=False
    )


def _weights_array(Y, formula):
    return dp.estimate_weights(
        Y, formula, _metadata(), np.full(N_SAMPLES, 1e6), span=0.5, n_jobs=1, quiet=True
    )


def _weights_anndata(Y, formula):
    return dp.estimate_weights(_anndata(Y), formula, span=0.5, n_jobs=1, quiet=True)


FITS_WITH_WEIGHTS = [
    pytest.param(_fit_array, id="array"),
    pytest.param(_fit_anndata, id="anndata-argument"),
    pytest.param(_fit_anndata_layer, id="anndata-layer"),
]

FITS = [
    pytest.param(_fit_array, id="fit_models-array"),
    pytest.param(_fit_anndata, id="fit_models-anndata"),
]

EVERY_CALL = [
    *FITS,
    pytest.param(_weights_array, id="estimate_weights-array"),
    pytest.param(_weights_anndata, id="estimate_weights-anndata"),
]


@pytest.fixture
def fitted(monkeypatch):
    """Count the features that reach the fitter. Fits run in this process only."""
    calls = []
    real = fitting.fit_gene

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(fitting, "fit_gene", counting)
    return calls


def _quietly(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _says(message, *numbers):
    """Each number appears in the message as a number of its own."""
    return all(re.search(rf"(?<![\d.]){number}(?![\d.])", message) for number in numbers)


def _is_failed(fit, gene):
    return np.asarray(fit.fit_status)[gene] == FitStatus.FAILED


def _assert_same_rows(fit, rows, reference):
    """The named rows of one fit equal, in order, every row of another."""
    np.testing.assert_allclose(
        np.asarray(fit.coefficients)[rows], reference.coefficients, rtol=RTOL
    )
    np.testing.assert_allclose(np.asarray(fit.sigma)[rows], reference.sigma, rtol=RTOL)
    np.testing.assert_allclose(
        np.asarray(fit.stdev_unscaled)[rows], reference.stdev_unscaled, rtol=RTOL
    )


# =============================================================================
# 0. Anchor: data with nothing wrong are fitted
# =============================================================================


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("fit_models", FITS_WITH_WEIGHTS)
def test_good_data_and_good_weights_are_fitted(fit_models, formula):
    fit = _quietly(fit_models, _expression(), formula, _good_weights())

    assert not any(_is_failed(fit, gene) for gene in range(N_GENES))


def test_a_very_small_positive_weight_is_accepted():
    """It is positive and finite. What the fitter does with it is not changed here."""
    weights = _good_weights()
    weights[2, 3] = 1e-12

    fit = _quietly(_fit_array, _expression(), FIXED, weights)

    assert not _is_failed(fit, 2)


# =============================================================================
# 1. Weights that are not positive and finite
# =============================================================================

BAD_WEIGHTS = [
    pytest.param(-1.0, id="negative"),
    pytest.param(0.0, id="zero"),
    pytest.param(np.nan, id="nan"),
    pytest.param(np.inf, id="infinite"),
]


def _weights_with(bad):
    """Three bad values, in two features."""
    weights = _good_weights()
    weights[1, 0] = bad
    weights[1, 5] = bad
    weights[4, 2] = bad
    return weights


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("fit_models", FITS_WITH_WEIGHTS)
@pytest.mark.parametrize("bad", BAD_WEIGHTS)
def test_a_weight_that_is_not_positive_and_finite_stops_the_call(fitted, fit_models, formula, bad):
    with pytest.raises(ValueError, match=r"(?i)weights") as raised:
        fit_models(_expression(), formula, _weights_with(bad))

    assert _says(str(raised.value), 3, 2), f"expected the counts 3 and 2 in: {raised.value}"
    assert fitted == [], "a feature was fitted before the weights were refused"


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("fit_models", FITS_WITH_WEIGHTS)
def test_a_feature_whose_weights_are_all_zero_stops_the_call(fitted, fit_models, formula):
    """
    0.1.2 reported it as a success under a fixed-effects formula and as a
    failed gene under a mixed one. dream stops.
    """
    weights = _good_weights()
    weights[3, :] = 0.0

    with pytest.raises(ValueError, match=r"(?i)weights") as raised:
        fit_models(_expression(), formula, weights)

    assert _says(str(raised.value), N_SAMPLES, 1)
    assert fitted == []


# =============================================================================
# 2. Shapes
# =============================================================================

WRONG_SHAPES = [
    pytest.param((N_GENES, N_SAMPLES - 1), id="one_sample_short"),
    pytest.param((N_GENES - 1, N_SAMPLES), id="one_feature_short"),
    pytest.param((N_SAMPLES,), id="one_dimensional"),
    pytest.param((N_SAMPLES, N_GENES), id="transposed"),
]


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("shape", WRONG_SHAPES)
def test_weights_of_another_shape_than_the_response_stop_the_call(fitted, formula, shape):
    """0.1.2: a raw broadcasting or index error, or every gene failed with no error."""
    weights = np.ones(shape)

    with pytest.raises(ValueError, match=r"(?i)weights") as raised:
        _fit_array(_expression(), formula, weights)

    message = str(raised.value)
    assert str(shape) in message, f"the shape of the weights is not in: {message}"
    assert str((N_GENES, N_SAMPLES)) in message, f"the shape of the response is not in: {message}"
    assert fitted == []


@pytest.mark.parametrize("formula", FORMULAS)
def test_weights_of_another_shape_passed_beside_an_anndata_stop_the_call(fitted, formula):
    weights = np.ones((N_GENES, N_SAMPLES - 1))

    with pytest.raises(ValueError, match=r"(?i)weights") as raised:
        _fit_anndata(_expression(), formula, weights)

    assert str((N_GENES, N_SAMPLES - 1)) in str(raised.value)
    assert fitted == []


NOT_TWO_DIMENSIONAL = [
    pytest.param((N_SAMPLES,), id="one_dimensional"),
    pytest.param((2, N_GENES, N_SAMPLES), id="three_dimensional"),
]


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("shape", NOT_TWO_DIMENSIONAL)
def test_a_response_that_is_not_two_dimensional_stops_fit_models(fitted, formula, shape):
    """0.1.2: 'not enough values to unpack'."""
    Y = np.full(shape, 5.0)

    with pytest.raises(ValueError) as raised:
        dp.fit_models(Y, formula, _metadata(), n_jobs=1, show_progress=False)

    assert str(shape) in str(raised.value), f"the shape is not in: {raised.value}"
    assert fitted == []


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("shape", NOT_TWO_DIMENSIONAL)
def test_a_response_that_is_not_two_dimensional_stops_estimate_weights(fitted, formula, shape):
    Y = np.full(shape, 5.0)

    with pytest.raises(ValueError) as raised:
        dp.estimate_weights(
            Y, formula, _metadata(), np.full(N_SAMPLES, 1e6), span=0.5, n_jobs=1, quiet=True
        )

    assert str(shape) in str(raised.value), f"the shape is not in: {raised.value}"
    assert fitted == []


@pytest.mark.parametrize("formula", FORMULAS)
def test_metadata_of_another_length_than_the_samples_stops_the_call(fitted, formula):
    """Anchor: 0.1.2 has this check. The message gives both numbers."""
    with pytest.raises(ValueError) as raised:
        dp.fit_models(_expression(), formula, _metadata().iloc[:-1], n_jobs=1, show_progress=False)

    assert _says(str(raised.value), N_SAMPLES, N_SAMPLES - 1)
    assert fitted == []


# =============================================================================
# 3. A response value that is not finite
# =============================================================================

NOT_FINITE = [
    pytest.param(np.nan, id="nan"),
    pytest.param(np.inf, id="infinite"),
    pytest.param(-np.inf, id="minus_infinite"),
]


def _response_with(bad):
    """Three bad values, in two features."""
    Y = _expression()
    Y[0, 1] = bad
    Y[6, 4] = bad
    Y[6, 9] = bad
    return Y


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("call", EVERY_CALL)
@pytest.mark.parametrize("bad", NOT_FINITE)
def test_a_response_value_that_is_not_finite_stops_the_call(fitted, call, formula, bad):
    """
    0.1.2: the whole call failed with a message from SciPy under a
    fixed-effects formula, and one gene failed under a mixed one.
    """
    with pytest.raises(ValueError, match=r"(?i)finite") as raised:
        call(_response_with(bad), formula)

    assert _says(str(raised.value), 3, 2), f"expected the counts 3 and 2 in: {raised.value}"
    assert fitted == [], "a feature was fitted before the response was refused"


# =============================================================================
# 4. A response with next to no variance
# =============================================================================

CONSTANT = 2
BELOW_THRESHOLD = 5
ABOVE_THRESHOLD = 6


def _response_with_low_variance():
    """
    Gene 2 has one value in every sample. Gene 5 has a variance of 1e-6 and
    gene 6 a variance of 1e-4, on either side of the threshold of 1e-5 by a
    factor of ten, so the test does not depend on the divisor of the variance.
    """
    Y = _expression()
    Y[CONSTANT] = 7.25
    Y[BELOW_THRESHOLD] = 6.0 + np.sqrt(1e-6) * _unit_variance(SEED + 2)
    Y[ABOVE_THRESHOLD] = 6.0 + np.sqrt(1e-4) * _unit_variance(SEED + 3)
    return Y


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("fit_models", FITS)
@pytest.mark.parametrize("gene", [CONSTANT, BELOW_THRESHOLD], ids=["constant", "below_threshold"])
def test_a_response_with_next_to_no_variance_is_a_failed_feature(fit_models, formula, gene):
    """0.1.2: a success, with a residual standard deviation near 1e-15 for the constant one."""
    fit = _quietly(fit_models, _response_with_low_variance(), formula)

    assert _is_failed(fit, gene)
    assert LOW_VARIANCE_MESSAGE in fit.fit_messages[_names()[gene]]
    assert np.all(np.isnan(np.asarray(fit.coefficients)[gene]))
    assert np.isnan(np.asarray(fit.sigma)[gene])


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("fit_models", FITS)
def test_a_response_with_a_variance_above_the_threshold_is_fitted(fit_models, formula):
    fit = _quietly(fit_models, _response_with_low_variance(), formula)

    assert not _is_failed(fit, ABOVE_THRESHOLD)
    assert np.all(np.isfinite(np.asarray(fit.coefficients)[ABOVE_THRESHOLD]))


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("fit_models", FITS)
def test_the_other_features_are_fitted_as_if_the_failed_ones_were_not_there(fit_models, formula):
    Y = _response_with_low_variance()
    kept = [gene for gene in range(N_GENES) if gene not in (CONSTANT, BELOW_THRESHOLD)]

    fit = _quietly(fit_models, Y, formula)
    reference = _quietly(fit_models, Y[kept], formula)

    assert [gene for gene in range(N_GENES) if _is_failed(fit, gene)] == [
        CONSTANT,
        BELOW_THRESHOLD,
    ]
    _assert_same_rows(fit, kept, reference)


@pytest.mark.parametrize("formula", FORMULAS)
def test_the_variance_rule_does_not_stop_the_call_when_every_feature_fails_it(formula):
    """Every feature is failed; nothing raises."""
    Y = np.tile(np.linspace(3.0, 9.0, N_GENES)[:, None], (1, N_SAMPLES))

    fit = _quietly(_fit_array, Y, formula)

    assert all(_is_failed(fit, gene) for gene in range(N_GENES))
    assert all(LOW_VARIANCE_MESSAGE in fit.fit_messages[name] for name in _names())


# =============================================================================
# 5. A response the design explains exactly
# =============================================================================

EXACT = 3
NEARLY_EXACT = 4


def _response_explained_by_the_design():
    """
    Gene 3 is 5 in condition a and 6.5 in condition b, with nothing left over.
    Gene 4 is the same with a residual standard deviation of 1e-6, which is a
    small residual and not a rounding error.
    """
    Y = _expression()
    explained = 5.0 + 1.5 * (_metadata()["condition"].to_numpy() == "b")
    Y[EXACT] = explained
    Y[NEARLY_EXACT] = explained + 1e-6 * _unit_variance(SEED + 4)
    return Y


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("fit_models", FITS)
def test_a_response_the_design_explains_exactly_is_a_failed_feature(fit_models, formula):
    """
    0.1.2: a success with a residual standard deviation near 1e-15 under a
    fixed-effects formula; a failed gene under a mixed one.
    """
    fit = _quietly(fit_models, _response_explained_by_the_design(), formula)

    assert _is_failed(fit, EXACT)
    assert ZERO_RESIDUAL_MESSAGE in fit.fit_messages[_names()[EXACT]]
    assert np.all(np.isnan(np.asarray(fit.coefficients)[EXACT]))


@pytest.mark.parametrize("fit_models", FITS)
def test_a_small_residual_that_is_not_rounding_is_fitted(fit_models):
    """Anchor. Fixed-effects formula: the point is the size of the residual."""
    fit = _quietly(fit_models, _response_explained_by_the_design(), FIXED)

    assert not _is_failed(fit, NEARLY_EXACT)
    assert np.asarray(fit.sigma)[NEARLY_EXACT] == pytest.approx(1e-6, rel=0.2)


# =============================================================================
# 6. Sample names, when an AnnData comes with separate metadata
# =============================================================================


def _fit_anndata_with_metadata(formula, metadata):
    return dp.fit_models(
        _anndata(_expression()), formula, metadata, ddf=None, n_jobs=1, show_progress=False
    )


@pytest.mark.parametrize("formula", FORMULAS)
def test_metadata_with_other_sample_names_than_the_anndata_stops_the_call(fitted, formula):
    renamed = _metadata()
    renamed.index = [f"other{i:02d}" for i in range(N_SAMPLES)]

    with pytest.raises(ValueError, match="sample names"):
        _fit_anndata_with_metadata(formula, renamed)

    assert fitted == []


@pytest.mark.parametrize("formula", FORMULAS)
def test_metadata_in_another_order_than_the_anndata_stops_the_call_and_says_so(fitted, formula):
    """0.1.2 fitted it, with each sample given another sample's covariates."""
    reordered = _metadata().iloc[::-1]

    with pytest.raises(ValueError, match="order"):
        _fit_anndata_with_metadata(formula, reordered)

    assert fitted == []


def test_metadata_with_the_sample_names_of_the_anndata_is_used():
    """Anchor."""
    fit = _quietly(_fit_anndata_with_metadata, FIXED, _metadata())
    reference = _quietly(_fit_anndata, _expression(), FIXED)

    _assert_same_rows(fit, list(range(N_GENES)), reference)


def test_metadata_without_names_is_taken_in_the_order_of_the_data():
    """A default integer index names nothing, so there is nothing to compare."""
    unnamed = _metadata().reset_index(drop=True)

    fit = _quietly(_fit_anndata_with_metadata, FIXED, unnamed)
    reference = _quietly(_fit_anndata, _expression(), FIXED)

    _assert_same_rows(fit, list(range(N_GENES)), reference)


# =============================================================================
# 7. estimate_weights, an AnnData and metadata as well
# =============================================================================


@pytest.mark.parametrize("formula", FORMULAS)
def test_estimate_weights_stops_when_metadata_is_passed_with_an_anndata(fitted, formula):
    """
    The metadata of an AnnData is its .obs. 0.1.2 ignored the argument, even
    when it was the same table.
    """
    with pytest.raises(ValueError, match="metadata"):
        dp.estimate_weights(
            _anndata(_expression()), formula, _metadata(), span=0.5, n_jobs=1, quiet=True
        )

    assert fitted == []


def test_estimate_weights_with_an_anndata_and_no_metadata_reads_its_obs():
    """Anchor: the weights are those of array input with the same table."""
    adata = _quietly(_weights_anndata, _expression(), FIXED)
    reference, _info = _quietly(_weights_array, _expression(), FIXED)

    np.testing.assert_allclose(np.asarray(adata.layers["weights"]).T, reference, rtol=RTOL)
