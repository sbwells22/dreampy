"""
A feature whose first fit fails gets no weights, and is then a failed feature.

estimate_weights fits every feature once without weights, and builds the
mean-variance trend from the fits that gave a usable residual variance. In
dreampy 0.1.2 a feature whose first fit did not gave one was left out of the
trend and given a weight of 1.0 in every sample, and the only trace was a
printed count. fit_models then fitted it with those weights as if they were
estimates. variancePartition::voomWithDreamWeights removes such a gene from
the data; dreampy keeps every feature's row, so it marks the row.

The rules tested here:

    1. A feature whose first fit gives no usable residual variance has NaN in
       every sample of its row of weights. Which fits count is unchanged from
       0.1.2: an error, no convergence, or a residual variance that is zero or
       not finite.
    2. The weights of the other features are what they would be if the failed
       features were not in the data.
    3. estimate_weights warns once, with the number of features without
       weights, and lists them: a boolean array under "no_weights", in the
       dictionary it returns for array input and in .uns["voom_info"] for
       AnnData input.
    4. fit_models treats a feature whose weights are all NaN as a failed
       feature, with a message that says it has no weights. The other
       features are fitted as if it were not there, and it takes no part in
       empirical Bayes.
    5. A NaN in part of a feature's weights is an error in the data and stops
       fit_models.
    6. A weight that estimate_weights itself computes and that is not positive
       and finite stops estimate_weights.
    7. Unchanged: with fewer than three usable first fits every weight is 1,
       with a warning.

The failures are made by a stand-in that replaces the result of the first fit
for chosen features. It exists in this process only, so fits use one job. Most
tests use a formula with no random effect, so that no optimiser is run.
"""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import dreampy as dp
from dreampy import fitting, preprocessing
from dreampy.de_types import FitStatus
from dreampy.ebayes import ebayes

SEED = 11
N_GENES = 20
N_DONORS = 6
N_SAMPLES = 2 * N_DONORS

FIXED = "~ condition"
MIXED = "~ condition + (1|donor)"
FORMULAS = [pytest.param(FIXED, id="fixed"), pytest.param(MIXED, id="mixed")]

LIB_SIZE = np.full(N_SAMPLES, 1e6)
FAILING = [4, 13]

RTOL = 1e-10

# The ways a first fit can give no usable residual variance.
RAISED_ERROR = "raised_error"
NOT_CONVERGED = "not_converged"
ZERO_VARIANCE = "zero_variance"
FAILURE_KINDS = [RAISED_ERROR, NOT_CONVERGED, ZERO_VARIANCE]


# =============================================================================
# The data
# =============================================================================


def _metadata():
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], N_DONORS),
            "donor": np.repeat([f"d{i}" for i in range(N_DONORS)], 2),
            "lib_size": LIB_SIZE,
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


def _anndata(Y, weights=None):
    """Samples by genes, as the pipeline passes it."""
    adata = AnnData(
        X=np.asarray(Y, dtype=np.float64).T.copy(),
        obs=_metadata(),
        var=pd.DataFrame(index=_names(np.shape(Y)[0])),
    )
    if weights is not None:
        adata.layers["weights"] = np.asarray(weights, dtype=np.float64).T.copy()
    return adata


def _positive_weights():
    rng = np.random.default_rng(SEED + 1)
    return rng.uniform(0.5, 2.0, size=(N_GENES, N_SAMPLES))


# =============================================================================
# The stand-in, and the calls
# =============================================================================


def _fail_first_fits(patch, Y, genes, kind=RAISED_ERROR):
    """Replace the result of the fit for the chosen rows of Y with a failed one."""
    real = fitting.fit_gene
    rows = [np.array(Y[gene], dtype=float) for gene in genes]

    def failing(*args, **kwargs):
        y = kwargs["y"]
        if not any(np.array_equal(y, row) for row in rows):
            return real(*args, **kwargs)
        if kind == RAISED_ERROR:
            return fitting._failed_feature(
                len(y),
                kwargs["X"].shape[1],
                y,
                error="stand-in failure",
                mixed=kwargs.get("Z") is not None,
            )
        result = real(*args, **kwargs)
        if kind == NOT_CONVERGED:
            return dataclasses.replace(result, converged=False)
        if kind == ZERO_VARIANCE:
            return dataclasses.replace(result, sigma=0.0)
        raise ValueError(kind)

    patch.setattr(fitting, "fit_gene", failing)


def _weights_array(Y, formula=FIXED):
    """Returns (weights as genes by samples, the information returned)."""
    return dp.estimate_weights(Y, formula, _metadata(), LIB_SIZE, span=0.5, n_jobs=1, quiet=True)


def _weights_anndata(Y, formula=FIXED):
    """The same two things, read from the AnnData that comes back."""
    adata = dp.estimate_weights(_anndata(Y), formula, span=0.5, n_jobs=1, quiet=True)
    return np.asarray(adata.layers["weights"]).T, adata.uns["voom_info"]


BOTH_INPUTS = [
    pytest.param(_weights_array, id="array"),
    pytest.param(_weights_anndata, id="anndata"),
]


def _quietly(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _warnings_about_weights(function, *args, **kwargs):
    """The text of each warning that mentions features without weights."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function(*args, **kwargs)
    return [str(w.message) for w in caught if "no weights" in str(w.message).lower()]


def _fit_array(Y, formula, weights):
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


def _fit_anndata_layer(Y, formula, weights):
    return dp.fit_models(
        _anndata(Y, weights=weights), formula, ddf=None, n_jobs=1, show_progress=False
    )


FITS = [
    pytest.param(_fit_array, id="array"),
    pytest.param(_fit_anndata_layer, id="anndata-layer"),
]


def _is_failed(fit, gene):
    return np.asarray(fit.fit_status)[gene] == FitStatus.FAILED


# =============================================================================
# 1. A failed first fit gives a row of NaN
# =============================================================================


@pytest.mark.parametrize("weights_from", BOTH_INPUTS)
@pytest.mark.parametrize("kind", FAILURE_KINDS)
def test_a_feature_whose_first_fit_fails_has_no_weights(monkeypatch, weights_from, kind):
    """0.1.2 gave it a weight of 1.0 in every sample."""
    Y = _expression()
    _fail_first_fits(monkeypatch, Y, FAILING, kind)

    weights, _info = _quietly(weights_from, Y)

    assert weights.shape == (N_GENES, N_SAMPLES)
    assert np.all(np.isnan(weights[FAILING]))


@pytest.mark.parametrize("weights_from", BOTH_INPUTS)
def test_the_other_features_have_positive_finite_weights(monkeypatch, weights_from):
    Y = _expression()
    _fail_first_fits(monkeypatch, Y, FAILING)
    others = [gene for gene in range(N_GENES) if gene not in FAILING]

    weights, _info = _quietly(weights_from, Y)

    assert np.all(np.isfinite(weights[others]))
    assert np.all(weights[others] > 0)


@pytest.mark.parametrize("formula", FORMULAS)
def test_the_other_weights_are_those_of_the_data_without_the_failed_features(monkeypatch, formula):
    """The trend is built from the usable fits only, as in 0.1.2."""
    Y = _expression()
    others = [gene for gene in range(N_GENES) if gene not in FAILING]
    reference, _ = _quietly(_weights_array, Y[others], formula)

    _fail_first_fits(monkeypatch, Y, FAILING)
    weights, _info = _quietly(_weights_array, Y, formula)

    np.testing.assert_allclose(weights[others], reference, rtol=RTOL)


@pytest.mark.parametrize("weights_from", BOTH_INPUTS)
def test_a_feature_with_one_value_in_every_sample_has_no_weights(weights_from):
    """Its first fit has no residual variance. No stand-in is used."""
    Y = _expression()
    Y[7] = 6.5

    weights, info = _quietly(weights_from, Y)

    assert np.all(np.isnan(weights[7]))
    assert np.asarray(info["no_weights"]).tolist() == [gene == 7 for gene in range(N_GENES)]


def _response_with_a_feature_the_design_explains():
    """Gene 7 is 5 in condition a and 6.5 in condition b, with nothing left over."""
    Y = _expression()
    Y[7] = 5.0 + 1.5 * (_metadata()["condition"].to_numpy() == "b")
    return Y


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("weights_from", BOTH_INPUTS)
def test_a_feature_the_design_explains_exactly_has_no_weights(weights_from, formula):
    """
    Its residual is rounding, near 1e-15, and not an estimate. 0.1.2 counted
    the first fit as usable, because 1e-15 is above zero, and gave the feature
    weights. fit_models reports such a feature as failed whatever its weights.
    """
    weights, info = _quietly(weights_from, _response_with_a_feature_the_design_explains(), formula)

    assert np.all(np.isnan(weights[7]))
    assert np.asarray(info["no_weights"]).tolist() == [gene == 7 for gene in range(N_GENES)]


@pytest.mark.parametrize("formula", FORMULAS)
def test_a_feature_the_design_explains_exactly_takes_no_part_in_the_trend(formula):
    """
    0.1.2 put it in the mean-variance trend as a point with a variance near
    zero, which changed the weights of the other features.
    """
    Y = _response_with_a_feature_the_design_explains()
    others = [gene for gene in range(N_GENES) if gene != 7]
    reference, _ = _quietly(_weights_array, Y[others], formula)

    weights, _info = _quietly(_weights_array, Y, formula)

    np.testing.assert_allclose(weights[others], reference, rtol=RTOL)


@pytest.mark.parametrize("weights_from", BOTH_INPUTS)
def test_without_a_failed_first_fit_every_feature_has_weights(weights_from):
    """Anchor."""
    weights, _info = _quietly(weights_from, _expression())

    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0)


# =============================================================================
# 2. The warning and the list
# =============================================================================


@pytest.mark.parametrize("weights_from", BOTH_INPUTS)
def test_estimate_weights_warns_once_with_the_number_of_features(monkeypatch, weights_from):
    """0.1.2 printed a count when progress messages were on, and nothing otherwise."""
    Y = _expression()
    _fail_first_fits(monkeypatch, Y, FAILING)

    messages = _warnings_about_weights(weights_from, Y)

    assert len(messages) == 1, messages
    assert str(len(FAILING)) in messages[0]


@pytest.mark.parametrize("weights_from", BOTH_INPUTS)
def test_estimate_weights_does_not_warn_when_every_feature_has_weights(weights_from):
    assert _warnings_about_weights(weights_from, _expression()) == []


@pytest.mark.parametrize("weights_from", BOTH_INPUTS)
def test_the_features_without_weights_are_listed(monkeypatch, weights_from):
    Y = _expression()
    _fail_first_fits(monkeypatch, Y, FAILING)

    _weights, info = _quietly(weights_from, Y)

    listed = np.asarray(info["no_weights"])
    assert listed.dtype == bool
    assert listed.tolist() == [gene in FAILING for gene in range(N_GENES)]


@pytest.mark.parametrize("weights_from", BOTH_INPUTS)
def test_the_list_is_all_false_when_every_feature_has_weights(weights_from):
    _weights, info = _quietly(weights_from, _expression())

    assert np.asarray(info["no_weights"]).tolist() == [False] * N_GENES


# =============================================================================
# 3. fit_models and a feature without weights
# =============================================================================

WITHOUT = 9


def _weights_with_a_nan_row():
    weights = _positive_weights()
    weights[WITHOUT, :] = np.nan
    return weights


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("fit_models", FITS)
def test_a_feature_whose_weights_are_all_nan_is_a_failed_feature(fit_models, formula):
    fit = _quietly(fit_models, _expression(), formula, _weights_with_a_nan_row())

    assert _is_failed(fit, WITHOUT)
    assert "no weights" in fit.fit_messages[_names()[WITHOUT]].lower()
    assert np.all(np.isnan(np.asarray(fit.coefficients)[WITHOUT]))
    assert np.all(np.isnan(np.asarray(fit.stdev_unscaled)[WITHOUT]))
    assert np.isnan(np.asarray(fit.sigma)[WITHOUT])
    assert [gene for gene in range(N_GENES) if _is_failed(fit, gene)] == [WITHOUT]


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("fit_models", FITS)
def test_the_other_features_are_fitted_as_if_it_were_not_there(fit_models, formula):
    Y = _expression()
    weights = _weights_with_a_nan_row()
    others = [gene for gene in range(N_GENES) if gene != WITHOUT]

    fit = _quietly(fit_models, Y, formula, weights)
    reference = _quietly(fit_models, Y[others], formula, weights[others])

    np.testing.assert_allclose(
        np.asarray(fit.coefficients)[others], reference.coefficients, rtol=RTOL
    )
    np.testing.assert_allclose(np.asarray(fit.sigma)[others], reference.sigma, rtol=RTOL)


def test_a_feature_without_weights_takes_no_part_in_empirical_bayes():
    Y = _expression()
    weights = _weights_with_a_nan_row()
    others = [gene for gene in range(N_GENES) if gene != WITHOUT]

    moderated = _quietly(ebayes, _quietly(_fit_array, Y, FIXED, weights))
    reference = _quietly(ebayes, _quietly(_fit_array, Y[others], FIXED, weights[others]))

    assert moderated.s2_prior == pytest.approx(reference.s2_prior, rel=1e-12)
    assert moderated.df_prior == pytest.approx(reference.df_prior, rel=1e-12)


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("fit_models", FITS)
def test_a_nan_in_part_of_a_features_weights_stops_the_call(fit_models, formula):
    """Some samples of a feature with a weight and some without is an error in the data."""
    weights = _positive_weights()
    weights[WITHOUT, :5] = np.nan

    with pytest.raises(ValueError, match=r"(?i)weights"):
        fit_models(_expression(), formula, weights)


@pytest.mark.parametrize("formula", FORMULAS)
def test_a_failed_first_fit_is_a_failed_feature_at_the_end_of_the_pipeline(monkeypatch, formula):
    """estimate_weights and then fit_models on the same AnnData, as the pipeline runs them."""
    Y = _expression()
    adata = _anndata(Y)

    with monkeypatch.context() as patch:
        _fail_first_fits(patch, Y, FAILING)
        adata = _quietly(dp.estimate_weights, adata, formula, span=0.5, n_jobs=1, quiet=True)

    # The stand-in is gone: fit_models fails these features because of their weights.
    fit = _quietly(dp.fit_models, adata, formula, ddf=None, n_jobs=1, show_progress=False)

    assert [gene for gene in range(N_GENES) if _is_failed(fit, gene)] == FAILING
    for gene in FAILING:
        assert "no weights" in fit.fit_messages[_names()[gene]].lower()


# =============================================================================
# 4. A weight that estimate_weights computes and cannot be used
# =============================================================================


@pytest.mark.parametrize("weights_from", BOTH_INPUTS)
def test_a_computed_weight_that_is_not_finite_stops_estimate_weights(monkeypatch, weights_from):
    """
    A trend that is zero somewhere gives an infinite weight. 0.1.2 returned it,
    with a warning about poor smoothing.
    """

    def flat_zero(x, y, span=0.5):
        order = np.argsort(x)
        return np.asarray(x)[order], np.zeros(len(x))

    monkeypatch.setattr(preprocessing, "lowess_smooth", flat_zero)

    with pytest.raises(ValueError, match=r"(?i)weights"), np.errstate(divide="ignore"):
        _quietly(weights_from, _expression())


# =============================================================================
# 5. Unchanged: too few usable first fits
# =============================================================================


def test_with_fewer_than_three_usable_first_fits_every_weight_is_one(monkeypatch):
    """Anchor: as in 0.1.2, and with its warning."""
    Y = _expression()
    _fail_first_fits(monkeypatch, Y, list(range(2, N_GENES)))

    with pytest.warns(UserWarning, match="uniform weights"):
        weights, _info = _weights_array(Y)

    assert np.array_equal(weights, np.ones((N_GENES, N_SAMPLES)))


def test_the_same_with_anndata_input(monkeypatch):
    """0.1.2 raises KeyError: 'Amean' here, after the warning."""
    Y = _expression()
    _fail_first_fits(monkeypatch, Y, list(range(2, N_GENES)))

    with pytest.warns(UserWarning, match="uniform weights"):
        adata = dp.estimate_weights(_anndata(Y), FIXED, span=0.5, n_jobs=1, quiet=True)

    assert np.array_equal(np.asarray(adata.layers["weights"]), np.ones((N_SAMPLES, N_GENES)))
