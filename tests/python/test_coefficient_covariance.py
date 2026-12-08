"""
The covariance matrix of the coefficients, on a fit.

fit.stdev_unscaled holds, for each feature and coefficient, the standard error
divided by sigma. fit.cov_unscaled holds the whole matrix those come from: the
covariance of the coefficients divided by sigma squared, p by p for each
feature. A contrast of coefficients needs the off-diagonal entries.

Which matrix it is follows what gave the feature its standard errors:

    a model without a random effect     the inverse of X'WX, W the weights
    a mixed model                       the inverse of X'V⁻¹X, with
                                        V = Z T Z' + inverse(W), T the squared
                                        variance ratios of the random effects,
                                        and W the weights rescaled to mean 1
    a mixed model adjusted by           the adjusted matrix, divided by sigma
    Kenward-Roger                       squared
    Kenward-Roger asked for but not     the mixed-model matrix, not adjusted
    applied to the feature

The rules tested here:

    1. The matrix is on the result of one feature and on the fit, p by p for
       each feature, whatever the test degrees of freedom asked for.
    2. The square roots of its diagonal are stdev_unscaled: to the last bit
       where the matrix is not adjusted, and to rounding under Kenward-Roger.
    3. Without a random effect it is the inverse of X'WX, computed here.
    4. With random effects it is the inverse of X'V⁻¹X at the fitted variance
       ratios, computed here from the whole matrices and not from dreampy's
       factors.
    5. Under Kenward-Roger it is the matrix the adjustment returned, divided
       by sigma squared, and not the unadjusted matrix. A feature the
       adjustment was not applied to keeps the unadjusted matrix.
    6. It is symmetric.
    7. A feature with no usable fit has NaN in every entry, and the other
       features are as they are without it. The result of a fit that did not
       converge still carries its matrix; a feature whose fit raised an error
       has none.
    8. Where the cross-product cannot be factorised the matrix is NaN in
       every entry, though stdev_unscaled still has its numbers from a
       pseudoinverse.
    9. A fit object built from results that carry no matrix has None. If some
       carry one, the others are NaN. A matrix of the wrong shape is refused.
   10. ebayes() carries the matrices through unchanged.

Not covered here: the entries off the diagonal under Kenward-Roger against
pbkrtest, for which there is no reference yet, so rule 5 holds the stored
matrix to what dreampy's own adjustment returns; the diagonal against R, which
the reference tests of stdev_unscaled hold; contrasts, which do not exist yet;
AnnData input.
"""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy import de_types, fitting
from dreampy.de_types import FitStatus, create_de_fit_from_results
from dreampy.design import build_model_matrices

SEED = 11
N_FEATURES = 6
N_COEF = 3
N_BATCHES = 3
MARKED = 2  # the feature whose fit is interfered with

FIXED = "~ condition + x"
MIXED = "~ condition + x + (1|donor)"
TWO_RANDOM = "~ condition + x + (1|donor) + (1|batch)"

# Donors, two samples each. From 20 samples the default method is
# Satterthwaite; below 20 it is Kenward-Roger.
DONORS = 12
DONORS_KENWARD_ROGER = 8

# Agreement with a matrix computed here by another route.
RELATIVE = 1e-8
# Agreement between two orders of the same arithmetic.
ROUNDING = 1e-12


# -----------------------------------------------------------------------------
# The data
# -----------------------------------------------------------------------------


def _metadata(n_donors=DONORS):
    rng = np.random.default_rng(SEED)
    n_samples = 2 * n_donors
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], n_donors),
            "x": rng.normal(size=n_samples),
            "donor": np.repeat([f"d{i:02d}" for i in range(n_donors)], 2),
            "batch": [f"b{i % N_BATCHES}" for i in rng.permutation(n_samples)],
        },
        index=[f"s{i:02d}" for i in range(n_samples)],
    )


def _names():
    return np.array([f"f{i:02d}" for i in range(N_FEATURES)])


def _expression(n_donors=DONORS):
    """Features by samples, with a donor effect in every feature."""
    rng = np.random.default_rng(SEED + 1)
    donor = np.repeat(rng.normal(0.0, 0.6, size=(N_FEATURES, n_donors)), 2, axis=1)
    noise = rng.normal(0.0, 0.3, size=(N_FEATURES, 2 * n_donors))
    return rng.uniform(3.0, 9.0, size=(N_FEATURES, 1)) + donor + noise


def _weights(n_donors=DONORS):
    """Features by samples, positive, with a mean that is not 1."""
    rng = np.random.default_rng(SEED + 2)
    return rng.uniform(1.0, 4.0, size=(N_FEATURES, 2 * n_donors))


def _fit(formula=MIXED, ddf="Satterthwaite", n_donors=DONORS, weighted=True):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting.fit_models(
            _expression(n_donors),
            formula,
            _metadata(n_donors),
            weights=_weights(n_donors) if weighted else None,
            gene_names=_names(),
            ddf=ddf,
            n_jobs=1,
            show_progress=False,
        )


def _fit_one_feature(formula, feature=0, **more):
    """fit_gene() on one feature, as fit_models() calls it."""
    X, _coef_names, Z, block_sizes, re_names, _clean, _messages = build_model_matrices(
        formula, _metadata(), verbose=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting.fit_gene(
            y=_expression()[feature],
            X=X,
            Z=Z,
            block_sizes=block_sizes,
            weights=_weights()[feature],
            re_names=re_names,
            reml=True,
            **more,
        )


# The four ways a fit comes by its standard errors.
PATHS = [
    pytest.param({"formula": FIXED}, id="no_random_effect"),
    pytest.param({"formula": MIXED, "ddf": "Satterthwaite"}, id="satterthwaite"),
    pytest.param({"formula": MIXED, "ddf": None}, id="no_test_degrees_of_freedom"),
    pytest.param(
        {"formula": MIXED, "ddf": "adaptive", "n_donors": DONORS_KENWARD_ROGER},
        id="kenward_roger",
    ),
]
NOT_ADJUSTED = PATHS[:3]


def _diagonals(cov_unscaled):
    return np.einsum("gjj->gj", cov_unscaled)


# -----------------------------------------------------------------------------
# The same matrices, computed here
# -----------------------------------------------------------------------------


def _indicators(labels):
    levels = np.unique(labels)
    return (np.asarray(labels)[:, None] == levels[None, :]).astype(np.float64)


def _inverse_of_xtwx(fit, weights):
    X = fit.design_matrix
    return np.array([np.linalg.inv(X.T @ (w[:, None] * X)) for w in weights])


def _inverse_of_xt_vinverse_x(fit, weights, groupings, n_donors=DONORS):
    """
    inverse(X' inverse(V) X) for each feature, V = Z T Z' + inverse(W), with
    T the squared fitted variance ratio of each grouping on the diagonal and
    W the feature's weights rescaled to mean 1.
    """
    X = fit.design_matrix
    metadata = _metadata(n_donors)
    matrices = []
    for feature in range(N_FEATURES):
        w = weights[feature] / np.mean(weights[feature])
        V = np.diag(1.0 / w)
        for grouping in groupings:
            Z = _indicators(metadata[grouping].to_numpy())
            V = V + fit.theta[grouping][feature] ** 2 * (Z @ Z.T)
        matrices.append(np.linalg.inv(X.T @ np.linalg.solve(V, X)))
    return np.array(matrices)


# -----------------------------------------------------------------------------
# Stand-ins
# -----------------------------------------------------------------------------


def _interfere(monkeypatch, change, n_donors=DONORS):
    """fit_lmm fits the marked feature, and `change` is then applied to its result."""
    real = fitting.fit_lmm
    marked = _expression(n_donors)[MARKED]

    def stand_in(*args, **kwargs):
        result = real(*args, **kwargs)
        if np.array_equal(np.asarray(kwargs["y"], dtype=float), marked):
            result = change(result)
        return result

    monkeypatch.setattr(fitting, "fit_lmm", stand_in)


def _not_converged(result):
    return dataclasses.replace(result, converged=False)


def _too_few_residual_df(result):
    return dataclasses.replace(result, df_resid=0.5)


def _raise(result):
    raise RuntimeError("stand-in failure")


NO_USABLE_FIT = [
    pytest.param(_not_converged, FitStatus.FAILED, id="not_converged"),
    pytest.param(_too_few_residual_df, FitStatus.LOW_DF, id="too_few_residual_df"),
    pytest.param(_raise, FitStatus.FAILED, id="raised_an_error"),
]


@pytest.fixture
def adjustments(monkeypatch):
    """What the Kenward-Roger adjustment returned, one entry for each feature in order."""
    if not fitting.KENWARD_ROGER_AVAILABLE:
        pytest.skip("the Kenward-Roger module is not available")
    returned = []
    real = fitting.compute_kr_adjustment

    def recording(*args, **kwargs):
        result = real(*args, **kwargs)
        returned.append(result)
        return result

    monkeypatch.setattr(fitting, "compute_kr_adjustment", recording)
    return returned


def _do_not_apply_kenward_roger_to(monkeypatch, feature):
    """The adjustment runs, and is then reported as failed for one feature."""
    real = fitting.compute_kr_adjustment
    calls = {"n": 0}

    def stand_in(*args, **kwargs):
        result = real(*args, **kwargs)
        index = calls["n"]
        calls["n"] += 1
        if index == feature:
            result = dataclasses.replace(result, success=False, fallback_reason="stand-in")
        return result

    monkeypatch.setattr(fitting, "compute_kr_adjustment", stand_in)


def _kenward_roger_fit():
    return _fit(MIXED, ddf="adaptive", n_donors=DONORS_KENWARD_ROGER)


def _unadjusted_fit_at_sixteen_samples():
    return _fit(MIXED, ddf="Satterthwaite", n_donors=DONORS_KENWARD_ROGER)


# -----------------------------------------------------------------------------
# 1. The matrix is on the result and on the fit
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_fit_has_one_matrix_for_each_feature(path):
    assert np.shape(_fit(**path).cov_unscaled) == (N_FEATURES, N_COEF, N_COEF)


@pytest.mark.parametrize("path", PATHS)
def test_every_entry_of_a_fitted_feature_is_a_number(path):
    assert np.all(np.isfinite(_fit(**path).cov_unscaled))


@pytest.mark.parametrize("formula", [FIXED, MIXED], ids=["no_random_effect", "mixed"])
def test_result_of_one_feature_has_its_matrix(formula):
    assert np.shape(_fit_one_feature(formula).cov_unscaled) == (N_COEF, N_COEF)


@pytest.mark.parametrize("formula", [FIXED, MIXED], ids=["no_random_effect", "mixed"])
def test_fit_holds_the_matrix_of_each_result(formula):
    fit = _fit(formula)

    np.testing.assert_array_equal(fit.cov_unscaled[0], _fit_one_feature(formula).cov_unscaled)


def test_kenward_roger_was_the_method_at_sixteen_samples():
    """The fourth path is what it is called."""
    if not fitting.KENWARD_ROGER_AVAILABLE:
        pytest.skip("the Kenward-Roger module is not available")

    assert list(_kenward_roger_fit().ddf_method_used) == ["Kenward-Roger"] * N_FEATURES


# -----------------------------------------------------------------------------
# 2. Its diagonal and stdev_unscaled
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("path", NOT_ADJUSTED)
def test_square_roots_of_the_diagonal_are_stdev_unscaled(path):
    fit = _fit(**path)

    np.testing.assert_array_equal(np.sqrt(_diagonals(fit.cov_unscaled)), fit.stdev_unscaled)


def test_square_roots_of_the_diagonal_are_stdev_unscaled_under_kenward_roger():
    fit = _kenward_roger_fit()

    np.testing.assert_allclose(
        np.sqrt(_diagonals(fit.cov_unscaled)), fit.stdev_unscaled, rtol=ROUNDING, atol=0.0
    )


# -----------------------------------------------------------------------------
# 3. Without a random effect
# -----------------------------------------------------------------------------


def test_without_a_random_effect_it_is_the_inverse_of_xtwx():
    fit = _fit(FIXED)

    np.testing.assert_allclose(
        fit.cov_unscaled, _inverse_of_xtwx(fit, _weights()), rtol=RELATIVE, atol=0.0
    )


def test_without_a_random_effect_or_weights_it_is_the_inverse_of_xtx():
    fit = _fit(FIXED, weighted=False)
    ones = np.ones((N_FEATURES, 2 * DONORS))

    np.testing.assert_allclose(
        fit.cov_unscaled, _inverse_of_xtwx(fit, ones), rtol=RELATIVE, atol=0.0
    )


def test_the_weights_matter_without_a_random_effect():
    """The comparison above would pass for a matrix that ignored the weights."""
    assert not np.allclose(
        _fit(FIXED).cov_unscaled, _fit(FIXED, weighted=False).cov_unscaled, rtol=1e-3
    )


# -----------------------------------------------------------------------------
# 4. With random effects
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("ddf", ["Satterthwaite", None], ids=["satterthwaite", "none"])
@pytest.mark.parametrize("weighted", [True, False], ids=["weighted", "unweighted"])
def test_with_one_random_effect_it_is_the_inverse_of_xt_vinverse_x(weighted, ddf):
    fit = _fit(MIXED, ddf=ddf, weighted=weighted)
    weights = _weights() if weighted else np.ones((N_FEATURES, 2 * DONORS))

    np.testing.assert_allclose(
        fit.cov_unscaled,
        _inverse_of_xt_vinverse_x(fit, weights, ["donor"]),
        rtol=RELATIVE,
        atol=0.0,
    )


@pytest.mark.parametrize("ddf", ["Satterthwaite", None], ids=["satterthwaite", "none"])
def test_with_two_random_effects_it_is_the_inverse_of_xt_vinverse_x(ddf):
    fit = _fit(TWO_RANDOM, ddf=ddf)

    np.testing.assert_allclose(
        fit.cov_unscaled,
        _inverse_of_xt_vinverse_x(fit, _weights(), ["donor", "batch"]),
        rtol=RELATIVE,
        atol=0.0,
    )


def test_the_random_effect_matters():
    """The comparisons above would pass for a matrix that ignored the random effect."""
    assert not np.allclose(_fit(MIXED).cov_unscaled, _fit(FIXED).cov_unscaled, rtol=1e-3)


def test_asking_for_no_degrees_of_freedom_does_not_change_the_matrix():
    without = _fit(MIXED, ddf=None).cov_unscaled

    assert without is not None
    np.testing.assert_array_equal(without, _fit(MIXED, ddf="Satterthwaite").cov_unscaled)


# -----------------------------------------------------------------------------
# 5. Under Kenward-Roger
# -----------------------------------------------------------------------------


def test_under_kenward_roger_it_is_the_adjusted_matrix_over_sigma_squared(adjustments):
    fit = _kenward_roger_fit()

    assert len(adjustments) == N_FEATURES
    expected = np.array([adjustments[i].vcov_adj / fit.sigma[i] ** 2 for i in range(N_FEATURES)])
    np.testing.assert_allclose(fit.cov_unscaled, expected, rtol=ROUNDING, atol=0.0)


def test_under_kenward_roger_it_is_not_the_unadjusted_matrix():
    adjusted = _kenward_roger_fit().cov_unscaled
    unadjusted = _unadjusted_fit_at_sixteen_samples().cov_unscaled

    for feature in range(N_FEATURES):
        assert not np.allclose(adjusted[feature], unadjusted[feature], rtol=1e-6)


def test_a_feature_kenward_roger_was_not_applied_to_keeps_the_unadjusted_matrix(monkeypatch):
    unadjusted = _unadjusted_fit_at_sixteen_samples().cov_unscaled
    _do_not_apply_kenward_roger_to(monkeypatch, MARKED)

    fit = _kenward_roger_fit()

    np.testing.assert_array_equal(fit.cov_unscaled[MARKED], unadjusted[MARKED])


def test_the_other_features_are_still_adjusted(monkeypatch):
    adjusted = _kenward_roger_fit().cov_unscaled
    _do_not_apply_kenward_roger_to(monkeypatch, MARKED)

    fit = _kenward_roger_fit()

    others = [i for i in range(N_FEATURES) if i != MARKED]
    np.testing.assert_array_equal(fit.cov_unscaled[others], adjusted[others])


def test_the_matrix_matches_stdev_unscaled_where_kenward_roger_was_not_applied(monkeypatch):
    _do_not_apply_kenward_roger_to(monkeypatch, MARKED)

    fit = _kenward_roger_fit()

    np.testing.assert_allclose(
        np.sqrt(_diagonals(fit.cov_unscaled)), fit.stdev_unscaled, rtol=ROUNDING, atol=0.0
    )


def test_an_adjustment_that_raises_leaves_the_unadjusted_matrix(monkeypatch):
    unadjusted = _unadjusted_fit_at_sixteen_samples().cov_unscaled

    def raising(*args, **kwargs):
        raise RuntimeError("stand-in failure")

    monkeypatch.setattr(fitting, "compute_kr_adjustment", raising)

    assert unadjusted is not None
    np.testing.assert_array_equal(_kenward_roger_fit().cov_unscaled, unadjusted)


# -----------------------------------------------------------------------------
# 6. Symmetry
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_each_matrix_is_symmetric(path):
    cov_unscaled = _fit(**path).cov_unscaled

    np.testing.assert_allclose(
        cov_unscaled, np.swapaxes(cov_unscaled, 1, 2), rtol=ROUNDING, atol=1e-15
    )


# -----------------------------------------------------------------------------
# 7. A feature with no usable fit
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("change, status", NO_USABLE_FIT)
def test_a_feature_with_no_usable_fit_has_no_number_in_its_matrix(change, status, monkeypatch):
    _interfere(monkeypatch, change)

    fit = _fit(MIXED)

    assert fit.fit_status[MARKED] == status
    assert np.all(np.isnan(fit.cov_unscaled[MARKED]))


@pytest.mark.parametrize("change, status", NO_USABLE_FIT)
def test_the_other_features_keep_their_matrices(change, status, monkeypatch):
    undisturbed = _fit(MIXED).cov_unscaled
    _interfere(monkeypatch, change)

    fit = _fit(MIXED)

    others = [i for i in range(N_FEATURES) if i != MARKED]
    np.testing.assert_array_equal(fit.cov_unscaled[others], undisturbed[others])


def test_result_of_a_fit_that_did_not_converge_still_carries_its_matrix(monkeypatch):
    _interfere(monkeypatch, _not_converged)

    result = _fit_one_feature(MIXED, feature=MARKED)

    assert not result.converged
    assert np.all(np.isfinite(result.cov_unscaled))


def test_result_of_a_fit_that_raised_an_error_has_no_matrix(monkeypatch):
    _interfere(monkeypatch, _raise)

    result = _fit_one_feature(MIXED, feature=MARKED)

    assert result.error is not None
    assert result.cov_unscaled is None


# -----------------------------------------------------------------------------
# 8. A cross-product that cannot be factorised
# -----------------------------------------------------------------------------


def _design_with_a_column_of_zeros():
    rng = np.random.default_rng(SEED)
    n = 2 * DONORS
    X = np.column_stack([np.ones(n), rng.normal(size=n), np.zeros(n)])
    return X, rng.normal(size=n)


def test_fixed_effects_fit_with_a_cross_product_that_cannot_be_factorised_has_no_matrix():
    X, y = _design_with_a_column_of_zeros()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fitting.fit_lm(y=y, X=X)

    assert np.shape(result.cov_unscaled) == (3, 3)
    assert np.all(np.isnan(result.cov_unscaled))


def test_its_standard_deviations_still_come_from_a_pseudoinverse():
    X, y = _design_with_a_column_of_zeros()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fitting.fit_lm(y=y, X=X)

    assert np.all(np.isfinite(result.stdev_unscaled))


def _factors(cross_product):
    """Factors of a mixed model with this downdated cross-product, not yet factorised."""
    q = 2
    return fitting.CholeskyFactors(
        L=np.eye(q),
        RZX=np.zeros((q, cross_product.shape[0])),
        RXtRX=cross_product,
        L_RXtRX=None,
    )


def test_mixed_model_with_a_cross_product_that_cannot_be_factorised_has_no_matrix():
    cross_product = np.diag([2.0, 1.0, 0.0])

    cov_unscaled, _stdev_unscaled = fitting.compute_cov_unscaled_lmm(_factors(cross_product), 3)

    assert np.all(np.isnan(cov_unscaled))


def test_mixed_model_standard_deviations_still_come_from_a_pseudoinverse():
    cross_product = np.diag([2.0, 1.0, 0.0])

    _cov_unscaled, stdev_unscaled = fitting.compute_cov_unscaled_lmm(_factors(cross_product), 3)

    np.testing.assert_allclose(stdev_unscaled, np.sqrt([0.5, 1.0, 0.0]))


def test_mixed_model_with_a_cross_product_that_can_be_factorised_has_its_inverse():
    rng = np.random.default_rng(SEED)
    half = rng.normal(size=(8, 3))
    cross_product = half.T @ half

    cov_unscaled, stdev_unscaled = fitting.compute_cov_unscaled_lmm(_factors(cross_product), 3)

    np.testing.assert_allclose(cov_unscaled, np.linalg.inv(cross_product), rtol=RELATIVE)
    np.testing.assert_array_equal(np.sqrt(np.diag(cov_unscaled)), stdev_unscaled)


def test_the_older_function_returns_the_same_standard_deviations():
    rng = np.random.default_rng(SEED)
    half = rng.normal(size=(8, 3))
    factors = _factors(half.T @ half)

    _cov_unscaled, stdev_unscaled = fitting.compute_cov_unscaled_lmm(factors, 3)

    np.testing.assert_array_equal(fitting.compute_stdev_unscaled_lmm(factors, 3), stdev_unscaled)


# -----------------------------------------------------------------------------
# 9. Results that carry no matrix, and a matrix of the wrong shape
# -----------------------------------------------------------------------------


def _result(cov_unscaled=None):
    rng = np.random.default_rng(SEED)
    return de_types.FeatureFit(
        coefficients=rng.normal(size=N_COEF),
        stdev_unscaled=rng.uniform(0.2, 0.5, size=N_COEF),
        sigma=1.0,
        df_resid=20.0,
        converged=True,
        ave_expr=5.0,
        cov_unscaled=cov_unscaled,
    )


def _result_as_a_dictionary():
    rng = np.random.default_rng(SEED)
    return {
        "beta": rng.normal(size=N_COEF),
        "stdev_unscaled": rng.uniform(0.2, 0.5, size=N_COEF),
        "sigma": 1.0,
        "df_resid": 20.0,
        "converged": True,
        "Amean": 5.0,
    }


def _assemble(results):
    metadata = _metadata()
    design = np.column_stack(
        [np.ones(len(metadata)), np.tile([0.0, 1.0], DONORS), metadata["x"].to_numpy()]
    )
    return create_de_fit_from_results(
        results,
        np.array([f"f{i:02d}" for i in range(len(results))]),
        np.array(metadata.index),
        FIXED,
        design,
        ["(Intercept)", "condition_b", "x"],
        method="lm",
        reml=True,
    )


def test_fit_built_from_results_without_a_matrix_has_none():
    assert _assemble([_result(), _result(), _result()]).cov_unscaled is None


def test_fit_built_from_dictionaries_has_none():
    assert _assemble([_result_as_a_dictionary(), _result_as_a_dictionary()]).cov_unscaled is None


def test_a_result_without_a_matrix_among_others_is_nan():
    matrix = np.diag([1.0, 2.0, 3.0])

    fit = _assemble([_result(matrix), _result(), _result(matrix)])

    assert np.all(np.isnan(fit.cov_unscaled[1]))


def test_a_result_with_a_matrix_among_others_keeps_it():
    matrix = np.diag([1.0, 2.0, 3.0])

    fit = _assemble([_result(matrix), _result(), _result(matrix)])

    np.testing.assert_array_equal(fit.cov_unscaled[[0, 2]], np.array([matrix, matrix]))


@pytest.mark.parametrize(
    "shape",
    [(N_FEATURES, 2, 2), (N_FEATURES - 1, N_COEF, N_COEF), (N_FEATURES, N_COEF)],
    ids=["too_few_coefficients", "too_few_features", "not_matrices"],
)
def test_a_matrix_of_the_wrong_shape_is_refused(shape):
    fit = _fit(FIXED)

    with pytest.raises(ValueError, match="cov_unscaled"):
        dataclasses.replace(fit, cov_unscaled=np.zeros(shape))


# -----------------------------------------------------------------------------
# 10. ebayes()
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_ebayes_carries_the_matrices_through(path):
    fit = _fit(**path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        moderated = dp.ebayes(fit)

    assert fit.cov_unscaled is not None
    np.testing.assert_array_equal(moderated.cov_unscaled, fit.cov_unscaled)
