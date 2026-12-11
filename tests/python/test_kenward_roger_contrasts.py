"""
Contrasts with Kenward-Roger degrees of freedom, and the two rules of that
path that apply with contrasts and without.

fit_models(..., contrasts=...) with ddf="Kenward-Roger", or ddf="adaptive"
and fewer than 20 samples, fits contrasts as it does for Satterthwaite: the
contrasts stand in front of the coefficients. For a feature the adjustment
is applied to, a contrast with weights l has

    estimate                      l'b
    unscaled standard deviation   sqrt(l' C l), C the adjusted covariance
                                  over the residual variance (cov_unscaled)
    test degrees of freedom       pbkrtest's Lb_ddf for the row l

What the comparisons with R show is in
test_design_d_kenward_roger_against_dream.py. This file holds the behaviour.

     1. The layout of the fit, and that asking for contrasts changes nothing
        of the coefficients, the prior or the adjusted covariance.
     2. The statistics of a contrast.
     3. Invariants: a contrast with one weight of one repeats the
        coefficient exactly; the reverse and the double of a contrast.
     4. A feature that falls back to Satterthwaite has the Satterthwaite
        values of its contrasts too, and the unadjusted standard deviations:
        a fit by maximum likelihood, an adjustment that fails or raises, a
        module that is not available.
     5. The adjustment is not used where the correlation matrix of the
        adjusted covariance has a condition number above 1e6. The feature
        falls back, with the label
        "Satterthwaite (KR fallback: ill-conditioned adjusted covariance)".
        The number does not depend on the units of a covariate.
     6. Where the adjustment is used and the degrees of freedom of a column
        cannot be computed, that column has NaN and the others are as they
        were; the adjusted standard deviations are kept; the feature's label
        is "Kenward-Roger (df not computed: <reasons>)", each reason once, in
        the order of the columns. After ebayes the column has a t-statistic
        and no p-value.
     7. fit_models warns once for a call, with the number of features that
        have a column without degrees of freedom, whichever method they have.
     8. The functions underneath: the reason lb_ddf_and_reason gives, the
        rows compute_kr_adjustment takes, and fit_gene and
        fit_genes_parallel with a (p, k) array.

The data are the first 40 genes of the Design D reference on its 18 samples
of 6 donors, so that the fits here are fits R also made; nothing here is
compared with R.

Not covered here: tests of more than one row at once; a fit whose degrees of
freedom fail for one column on real inputs through fit_models, which checks
contrasts first and so never passes the row of zeros that produces one (the
low-level function does, and is tested with it).
"""

import dataclasses
import functools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy import fitting
from dreampy import kenward_roger as kr

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "dream_reference"
N_GENES = 40
N_SAMPLES = 18

MODELS = {
    "one": "~ stage + age + (1|donor)",
    "two": "~ stage + age + (1|donor) + (1|batch)",
}
COEFS = ["(Intercept)", "stage_early", "stage_late", "age"]
CONTRASTS = {
    "late_vs_early": "stage_late - stage_early",
    "disease_vs_control": "(stage_early + stage_late) / 2",
    "late_vs_ten_years": "stage_late - 10 * age",
}
NAMES = list(CONTRASTS)
TESTED = NAMES + COEFS
PER_COLUMN = ["coefficients", "stdev_unscaled", "df_resid_test"]
AFTER_EBAYES = ["t", "p_value", "df_total", "lods", "z_std"]
PER_FEATURE = ["sigma", "df_resid_eb", "ave_expr"]

ILL_CONDITIONED_LABEL = "Satterthwaite (KR fallback: ill-conditioned adjusted covariance)"
REML_LABEL = "Satterthwaite (KR fallback: Kenward-Roger requires REML estimation)"

# A feature, and columns of the seven tested ones, for the stand-ins
MARKED = 3
OTHERS = [g for g in range(N_GENES) if g != MARKED]

FITS = [("one", False), ("one", True), ("two", False)]

needs_kenward_roger = pytest.mark.skipif(
    not fitting.KENWARD_ROGER_AVAILABLE, reason="the Kenward-Roger module is not available"
)
pytestmark = needs_kenward_roger


# =============================================================================
# The data and the fits
# =============================================================================


@functools.cache
def _data():
    expression = pd.read_csv(REFERENCE_DIR / "design_d_expression.csv", index_col=0)
    weights = pd.read_csv(REFERENCE_DIR / "design_d_weights.csv", index_col=0)
    metadata = pd.read_csv(REFERENCE_DIR / "design_d_metadata.csv", index_col=0)
    assert list(expression.columns) == list(metadata.index)
    metadata = metadata[metadata["in_small"].astype(bool)]
    samples, genes = list(metadata.index), list(expression.index[:N_GENES])
    return (
        expression.loc[genes, samples].to_numpy(dtype=float),
        weights.loc[genes, samples].to_numpy(dtype=float),
        metadata[["donor", "batch", "stage", "age"]].copy(),
        np.array(genes),
    )


def _quietly(function, *args, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **settings)


def _fit(model="one", contrasts=None, weighted=False, **settings):
    """A fit of the 40 genes on the 18 samples. Kenward-Roger unless told otherwise."""
    expression, weights, metadata, genes = _data()
    settings.setdefault("ddf", "Kenward-Roger")
    return _quietly(
        dp.fit_models,
        expression,
        MODELS[model],
        metadata,
        weights=weights if weighted else None,
        gene_names=genes,
        n_jobs=1,
        show_progress=False,
        contrasts=contrasts,
        **settings,
    )


@functools.cache
def _stored(model="one", with_contrasts=True, weighted=False, ddf="Kenward-Roger", reml=True):
    contrasts = CONTRASTS if with_contrasts else None
    return _fit(model, contrasts, weighted=weighted, ddf=ddf, reml=reml)


@functools.cache
def _stored_ebayes(model="one", with_contrasts=True, weighted=False):
    return _quietly(dp.ebayes, _stored(model, with_contrasts, weighted))


def _column(fit, field, name):
    return getattr(fit, field)[:, list(fit.test_names).index(name)]


def _weights_of(fit, name):
    return fit.contrast_matrix[:, list(fit.contrast_names).index(name)]


def _fit_and_warnings(contrasts=CONTRASTS, **settings):
    expression, _weights, metadata, genes = _data()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = dp.fit_models(
            expression,
            MODELS["one"],
            metadata,
            gene_names=genes,
            ddf="Kenward-Roger",
            n_jobs=1,
            show_progress=False,
            contrasts=contrasts,
            **settings,
        )
    texts = [str(w.message) for w in caught if "could not be computed" in str(w.message)]
    return fit, texts


def test_the_data_are_what_the_tests_assume():
    expression, weights, metadata, genes = _data()
    assert expression.shape == weights.shape == (N_GENES, N_SAMPLES)
    assert metadata["donor"].nunique() == 6
    assert len(genes) == N_GENES


# =============================================================================
# 1. The layout, and what contrasts leave alone
# =============================================================================


@pytest.mark.parametrize("ddf", ["Kenward-Roger", "adaptive"])
def test_contrasts_are_fitted_with_kenward_roger(ddf):
    # adaptive chooses Kenward-Roger for fewer than 20 samples
    fit = _stored(ddf=ddf)
    assert list(fit.test_names) == TESTED


@pytest.mark.parametrize("ddf", ["Kenward-Roger", "adaptive"])
def test_the_method_asked_for_is_kenward_roger(ddf):
    assert _stored(ddf=ddf).ddf_method == "Kenward-Roger"


@pytest.mark.parametrize("model, weighted", FITS)
def test_every_feature_here_has_the_adjustment(model, weighted):
    fit = _stored(model, True, weighted)
    assert list(fit.ddf_method_used) == ["Kenward-Roger"] * N_GENES


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("model, weighted", FITS)
def test_a_per_column_array_has_a_column_for_each_tested_name(model, weighted, field):
    values = getattr(_stored(model, True, weighted), field)
    assert values.shape == (N_GENES, len(TESTED))
    assert np.isfinite(values).all()


@pytest.mark.parametrize("field", PER_COLUMN)
def test_adaptive_under_twenty_samples_is_the_kenward_roger_fit(field):
    np.testing.assert_array_equal(
        getattr(_stored(ddf="adaptive"), field), getattr(_stored(), field)
    )


@pytest.mark.parametrize("model, weighted", FITS)
def test_cov_unscaled_stays_in_the_space_of_the_model(model, weighted):
    assert _stored(model, True, weighted).cov_unscaled.shape == (N_GENES, len(COEFS), len(COEFS))


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_coefficient_columns_are_those_of_the_fit_without_contrasts(model, weighted, field):
    with_contrasts = getattr(_stored(model, True, weighted), field)[:, len(NAMES) :]
    without = getattr(_stored(model, False, weighted), field)
    np.testing.assert_array_equal(with_contrasts, without)


@pytest.mark.parametrize("field", [*PER_FEATURE, "cov_unscaled"])
@pytest.mark.parametrize("model, weighted", FITS)
def test_what_does_not_depend_on_contrasts_is_unchanged(model, weighted, field):
    np.testing.assert_array_equal(
        getattr(_stored(model, True, weighted), field),
        getattr(_stored(model, False, weighted), field),
    )


@pytest.mark.parametrize("field", ["s2_prior", "df_prior", "s2_post"])
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_prior_is_the_same_with_and_without_contrasts(model, weighted, field):
    np.testing.assert_array_equal(
        getattr(_stored_ebayes(model, True, weighted), field),
        getattr(_stored_ebayes(model, False, weighted), field),
    )


@pytest.mark.parametrize("field", AFTER_EBAYES)
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_statistics_of_the_coefficients_are_unchanged(model, weighted, field):
    with_contrasts = getattr(_stored_ebayes(model, True, weighted), field)[:, len(NAMES) :]
    np.testing.assert_array_equal(
        with_contrasts, getattr(_stored_ebayes(model, False, weighted), field)
    )


@pytest.mark.parametrize("name", ["hessian_negative", "hessian_near_zero", "df_not_computed"])
def test_no_satterthwaite_calculation_is_made_for_a_feature_with_the_adjustment(name):
    fit = _stored()
    assert [getattr(fit.diagnostics[g], name) for g in fit.gene_names] == [None] * N_GENES


def test_get_results_returns_the_table_of_a_contrast():
    fit = _stored_ebayes()
    table = dp.get_results(fit, coef="late_vs_early").set_index("id").loc[list(fit.gene_names)]
    np.testing.assert_allclose(
        table["logfc"].to_numpy(), _column(fit, "coefficients", "late_vs_early"), rtol=1e-12
    )
    np.testing.assert_allclose(
        table["p_value"].to_numpy(), _column(fit, "p_value", "late_vs_early"), rtol=1e-9
    )


# =============================================================================
# 2. The statistics of a contrast
# =============================================================================


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_estimate_is_the_weighted_sum_of_the_coefficients(model, weighted, name):
    fit = _stored(model, True, weighted)
    expected = fit.model_coefficients @ _weights_of(fit, name)
    np.testing.assert_allclose(_column(fit, "coefficients", name), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_standard_deviation_is_from_the_adjusted_covariance(model, weighted, name):
    fit = _stored(model, True, weighted)
    row = _weights_of(fit, name)
    expected = np.sqrt(np.einsum("i,gij,j->g", row, fit.cov_unscaled, row))
    np.testing.assert_allclose(_column(fit, "stdev_unscaled", name), expected, rtol=1e-12)


def test_with_weights_the_standard_deviation_is_not_the_unadjusted_one():
    # so that the test above cannot pass on the unadjusted matrix
    adjusted = _stored("one", True, True).stdev_unscaled[:, : len(NAMES)]
    unadjusted = _stored("one", True, True, ddf="Satterthwaite").stdev_unscaled[:, : len(NAMES)]
    assert np.max(np.abs(adjusted / unadjusted - 1)) > 1e-3


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_degrees_of_freedom_are_those_of_the_row_at_the_fitted_parameters(
    model, weighted, name
):
    _expression, weights, metadata, _genes = _data()
    fit = _stored(model, True, weighted)
    design = _quietly(dp.build_design, MODELS[model], metadata)
    X, Z = np.asarray(design.X, dtype=float), np.asarray(design.Z, dtype=float)
    Z_blocks, start = [], 0
    for size in design.block_sizes:
        Z_blocks.append(Z[:, start : start + size])
        start += size
    row = _weights_of(fit, name)
    for g in range(0, N_GENES, 5):
        w = weights[g] / weights[g].mean() if weighted else np.ones(N_SAMPLES)
        theta = np.array([fit.theta[group][g] for group in design.grouping_names])
        unadjusted = kr.compute_vcov_beta_from_fit(
            X=X, Z_blocks=Z_blocks, theta=theta, sigma_e=fit.sigma[g], weights=w
        )
        adjustment = kr.compute_kr_adjustment(
            theta=theta,
            sigma_e=fit.sigma[g],
            vcov_beta=unadjusted,
            X=X,
            Z_blocks=Z_blocks,
            weights=w,
            reml=True,
        )
        expected = kr.lb_ddf(row, unadjusted, adjustment.vcov_adj, adjustment.P, adjustment.W)
        np.testing.assert_allclose(
            _column(fit, "df_resid_test", name)[g], expected, rtol=1e-9, err_msg=f"gene {g}"
        )


@pytest.mark.parametrize("field", AFTER_EBAYES)
@pytest.mark.parametrize("model, weighted", FITS)
def test_ebayes_fills_every_statistic_of_a_contrast(model, weighted, field):
    values = getattr(_stored_ebayes(model, True, weighted), field)
    assert values.shape == (N_GENES, len(TESTED))
    assert np.isfinite(values).all()


# =============================================================================
# 3. Invariants
# =============================================================================


@functools.cache
def _with(contrasts_as_items, model="one", weighted=False):
    return _fit(model, dict(contrasts_as_items), weighted=weighted)


@functools.cache
def _with_ebayes(contrasts_as_items, model="one", weighted=False):
    return _quietly(dp.ebayes, _with(contrasts_as_items, model, weighted))


def _one_weight(coefficient):
    return (("again", f"`{coefficient}`"),)


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("coefficient", ["stage_late", "age", "(Intercept)"])
@pytest.mark.parametrize("model, weighted", FITS)
def test_one_weight_of_one_repeats_the_coefficient_exactly(model, weighted, coefficient, field):
    fit = _with(_one_weight(coefficient), model, weighted)
    np.testing.assert_array_equal(_column(fit, field, "again"), _column(fit, field, coefficient))


@pytest.mark.parametrize("field", AFTER_EBAYES)
@pytest.mark.parametrize("model, weighted", FITS)
def test_one_weight_of_one_repeats_the_statistics_of_the_coefficient(model, weighted, field):
    fit = _with_ebayes(_one_weight("stage_late"), model, weighted)
    np.testing.assert_array_equal(_column(fit, field, "again"), _column(fit, field, "stage_late"))


REVERSED = (("forward", "stage_late - stage_early"), ("backward", "stage_early - stage_late"))


@pytest.mark.parametrize("model, weighted", FITS)
def test_the_reverse_of_a_contrast_has_the_estimate_with_the_other_sign(model, weighted):
    fit = _with(REVERSED, model, weighted)
    np.testing.assert_array_equal(
        _column(fit, "coefficients", "backward"), -_column(fit, "coefficients", "forward")
    )


@pytest.mark.parametrize("field", ["stdev_unscaled", "df_resid_test"])
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_reverse_of_a_contrast_has_the_same_precision(model, weighted, field):
    fit = _with(REVERSED, model, weighted)
    np.testing.assert_allclose(
        _column(fit, field, "backward"), _column(fit, field, "forward"), rtol=1e-12
    )


DOUBLED = (("once", "stage_late - stage_early"), ("twice", "2 * (stage_late - stage_early)"))


@pytest.mark.parametrize("field", ["coefficients", "stdev_unscaled"])
@pytest.mark.parametrize("model, weighted", FITS)
def test_twice_a_contrast_has_twice_the_estimate_and_standard_deviation(model, weighted, field):
    fit = _with(DOUBLED, model, weighted)
    np.testing.assert_allclose(
        _column(fit, field, "twice"), 2 * _column(fit, field, "once"), rtol=1e-12
    )


@pytest.mark.parametrize("field", ["df_resid_test", "t", "p_value"])
@pytest.mark.parametrize("model, weighted", FITS)
def test_twice_a_contrast_is_the_same_test(model, weighted, field):
    fit = _with_ebayes(DOUBLED, model, weighted)
    np.testing.assert_allclose(_column(fit, field, "twice"), _column(fit, field, "once"), rtol=1e-9)


# =============================================================================
# 4. A feature that falls back to Satterthwaite
# =============================================================================


def _adjustment_fails_for(monkeypatch, feature):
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


def _adjustment_raises_for(monkeypatch, feature):
    real = fitting.compute_kr_adjustment
    calls = {"n": 0}

    def stand_in(*args, **kwargs):
        index = calls["n"]
        calls["n"] += 1
        if index == feature:
            raise RuntimeError("stand-in")
        return real(*args, **kwargs)

    monkeypatch.setattr(fitting, "compute_kr_adjustment", stand_in)


def _module_not_available(monkeypatch, feature):
    monkeypatch.setattr(fitting, "KENWARD_ROGER_AVAILABLE", False)


FALL_BACKS = {
    "fails": (_adjustment_fails_for, "Satterthwaite (KR fallback: stand-in)", [MARKED]),
    "raises": (_adjustment_raises_for, "Satterthwaite (KR error: stand-in)", [MARKED]),
    "unavailable": (_module_not_available, "Satterthwaite (KR unavailable)", range(N_GENES)),
}


def _fallen_back(monkeypatch, case):
    stand_in, label, features = FALL_BACKS[case]
    stand_in(monkeypatch, MARKED)
    return _fit(contrasts=CONTRASTS), label, list(features)


@pytest.mark.parametrize("case", list(FALL_BACKS))
def test_a_feature_that_falls_back_is_labelled(monkeypatch, case):
    fit, label, features = _fallen_back(monkeypatch, case)
    assert [fit.ddf_method_used[g] for g in features] == [label] * len(features)


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("case", list(FALL_BACKS))
def test_a_feature_that_falls_back_has_the_satterthwaite_values_of_every_column(
    monkeypatch, case, field
):
    fit, _label, features = _fallen_back(monkeypatch, case)
    satterthwaite = _stored(ddf="Satterthwaite")
    np.testing.assert_array_equal(
        getattr(fit, field)[features], getattr(satterthwaite, field)[features]
    )


@pytest.mark.parametrize("case", list(FALL_BACKS))
def test_a_feature_that_falls_back_has_the_unadjusted_covariance(monkeypatch, case):
    fit, _label, features = _fallen_back(monkeypatch, case)
    np.testing.assert_array_equal(
        fit.cov_unscaled[features], _stored(ddf="Satterthwaite").cov_unscaled[features]
    )


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("case", ["fails", "raises"])
def test_the_other_features_keep_the_adjustment(monkeypatch, case, field):
    fit, _label, _features = _fallen_back(monkeypatch, case)
    np.testing.assert_array_equal(getattr(fit, field)[OTHERS], getattr(_stored(), field)[OTHERS])


@pytest.mark.parametrize("name", ["hessian_negative", "hessian_near_zero", "df_not_computed"])
def test_a_feature_that_falls_back_has_the_counts_of_its_satterthwaite_calculation(
    monkeypatch, name
):
    fit, _label, _features = _fallen_back(monkeypatch, "fails")
    assert getattr(fit.diagnostics[fit.gene_names[MARKED]], name) == 0


def test_by_maximum_likelihood_every_feature_falls_back():
    fit = _stored(reml=False)
    assert list(fit.ddf_method_used) == [REML_LABEL] * N_GENES


@pytest.mark.parametrize("field", [*PER_COLUMN, "cov_unscaled"])
def test_by_maximum_likelihood_the_fit_is_the_satterthwaite_fit(field):
    np.testing.assert_array_equal(
        getattr(_stored(reml=False), field),
        getattr(_stored(ddf="Satterthwaite", reml=False), field),
    )


# =============================================================================
# 5. An ill-conditioned adjusted covariance
# =============================================================================


def test_the_limit_is_a_million():
    assert kr.KR_CONDITION_LIMIT == 1e6


def test_the_condition_of_an_identity_is_one():
    assert kr.condition_of_correlation(np.eye(3)) == pytest.approx(1.0)


@pytest.mark.parametrize("r", [0.0, 0.5, 0.999, -0.9])
def test_the_condition_of_two_correlated_coefficients(r):
    # the eigenvalues of [[1, r], [r, 1]] are 1 + r and 1 - r
    covariance = np.array([[4.0, 2.0 * 3.0 * r], [2.0 * 3.0 * r, 9.0]])
    expected = (1 + abs(r)) / (1 - abs(r))
    assert kr.condition_of_correlation(covariance) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("scale", [1e-6, 1.0 / 12.0, 365.25, 1e9])
def test_the_condition_does_not_depend_on_the_units_of_a_coefficient(scale):
    rng = np.random.default_rng(11)
    A = rng.normal(size=(8, 4))
    covariance = A.T @ A
    units = np.diag([1.0, 1.0, 1.0, scale])
    rescaled = units @ covariance @ units
    assert kr.condition_of_correlation(rescaled) == pytest.approx(
        kr.condition_of_correlation(covariance), rel=1e-6
    )


def test_the_condition_of_the_matrix_itself_does_depend_on_the_units():
    # which is why the rule is not on the matrix itself, as R's is
    rng = np.random.default_rng(11)
    A = rng.normal(size=(8, 4))
    covariance = A.T @ A
    units = np.diag([1.0, 1.0, 1.0, 1.0 / 12.0])
    assert np.linalg.cond(units @ covariance @ units) > 10 * np.linalg.cond(covariance)


@pytest.mark.parametrize(
    "covariance",
    [
        np.array([[1.0, 0.0], [0.0, 0.0]]),
        np.array([[1.0, 0.0], [0.0, -1.0]]),
        np.array([[1.0, np.nan], [np.nan, 1.0]]),
        np.array([[1.0, 0.0], [0.0, np.inf]]),
    ],
    ids=["a variance of zero", "a negative variance", "a NaN", "an infinite variance"],
)
def test_a_matrix_that_is_not_a_covariance_has_no_finite_condition(covariance):
    assert kr.condition_of_correlation(covariance) == np.inf


def _limit_of(monkeypatch, limit):
    monkeypatch.setattr(kr, "KR_CONDITION_LIMIT", limit)


@pytest.mark.parametrize("contrasts", [None, CONTRASTS], ids=["no contrasts", "contrasts"])
def test_above_the_limit_every_feature_falls_back_and_says_why(monkeypatch, contrasts):
    # the correlation matrices of these fits have condition numbers of about 30
    _limit_of(monkeypatch, 5.0)
    fit = _fit(contrasts=contrasts)
    assert list(fit.ddf_method_used) == [ILL_CONDITIONED_LABEL] * N_GENES


@pytest.mark.parametrize("field", [*PER_COLUMN, "cov_unscaled"])
def test_above_the_limit_the_fit_is_the_satterthwaite_fit(monkeypatch, field):
    _limit_of(monkeypatch, 5.0)
    fit = _fit(contrasts=CONTRASTS)
    np.testing.assert_array_equal(getattr(fit, field), getattr(_stored(ddf="Satterthwaite"), field))


def test_below_the_limit_no_feature_falls_back(monkeypatch):
    _limit_of(monkeypatch, 100.0)
    assert list(_fit(contrasts=CONTRASTS).ddf_method_used) == ["Kenward-Roger"] * N_GENES


def _matrices(model="one"):
    expression, weights, metadata, _genes = _data()
    design = _quietly(dp.build_design, MODELS[model], metadata)
    frame = _quietly(dp.make_contrasts, design, contrasts=CONTRASTS)
    X, Z = np.asarray(design.X, dtype=float), np.asarray(design.Z, dtype=float)
    return expression, weights, X, Z, list(design.block_sizes), frame.to_numpy(dtype=float)


def _adjustment(theta=1.0, sigma=0.7, hypotheses=None, **settings):
    """The adjustment for the design of the one-effect model, at a theta given."""
    _expression, _weights, X, Z, _blocks, _L = _matrices()
    weights = np.ones(N_SAMPLES)
    unadjusted = kr.compute_vcov_beta_from_fit(
        X=X, Z_blocks=[Z], theta=np.array([theta]), sigma_e=sigma, weights=weights
    )
    settings.setdefault("reml", True)
    if hypotheses is not None:
        settings["hypotheses"] = hypotheses
    adjustment = kr.compute_kr_adjustment(
        theta=np.array([theta]),
        sigma_e=sigma,
        vcov_beta=unadjusted,
        X=X,
        Z_blocks=[Z],
        weights=weights,
        **settings,
    )
    return unadjusted, adjustment


def test_the_adjustment_reports_an_ill_conditioned_matrix_as_a_failure(monkeypatch):
    _limit_of(monkeypatch, 5.0)
    _unadjusted, adjustment = _adjustment()
    assert adjustment.success is False
    assert adjustment.fallback_reason == kr.ILL_CONDITIONED == "ill-conditioned adjusted covariance"


def test_an_ill_conditioned_adjustment_returns_the_unadjusted_matrix(monkeypatch):
    _limit_of(monkeypatch, 5.0)
    unadjusted, adjustment = _adjustment()
    np.testing.assert_array_equal(adjustment.vcov_adj, unadjusted)


# =============================================================================
# 6. Degrees of freedom that cannot be computed
# =============================================================================


def _no_df_for(monkeypatch, feature, reasons_by_column):
    """
    The adjustment runs, and one feature then has no degrees of freedom in
    the columns named, each for the reason given.
    """
    real = fitting.compute_kr_adjustment
    calls = {"n": 0}

    def stand_in(*args, **kwargs):
        result = real(*args, **kwargs)
        index = calls["n"]
        calls["n"] += 1
        if index == feature:
            df = np.array(result.df, dtype=float)
            reasons = list(result.df_reasons)
            for column, reason in reasons_by_column.items():
                df[column] = np.nan
                reasons[column] = reason
            result = dataclasses.replace(result, df=df, df_reasons=tuple(reasons))
        return result

    monkeypatch.setattr(fitting, "compute_kr_adjustment", stand_in)


# column 1 is the contrast disease_vs_control, column 5 the coefficient stage_late
ONE_COLUMN = {1: "below zero"}


def test_a_feature_with_a_column_without_degrees_of_freedom_says_so(monkeypatch):
    _no_df_for(monkeypatch, MARKED, ONE_COLUMN)
    fit = _fit(contrasts=CONTRASTS)
    assert fit.ddf_method_used[MARKED] == "Kenward-Roger (df not computed: below zero)"


def test_the_other_features_are_labelled_as_they_were(monkeypatch):
    _no_df_for(monkeypatch, MARKED, ONE_COLUMN)
    fit = _fit(contrasts=CONTRASTS)
    assert [fit.ddf_method_used[g] for g in OTHERS] == ["Kenward-Roger"] * len(OTHERS)


def test_the_method_asked_for_is_not_the_label_of_a_feature(monkeypatch):
    _no_df_for(monkeypatch, 0, ONE_COLUMN)
    assert _fit(contrasts=CONTRASTS).ddf_method == "Kenward-Roger"


def test_only_that_column_has_no_degrees_of_freedom(monkeypatch):
    _no_df_for(monkeypatch, MARKED, ONE_COLUMN)
    fit = _fit(contrasts=CONTRASTS)
    missing = np.isnan(fit.df_resid_test)
    expected = np.zeros_like(missing)
    expected[MARKED, 1] = True
    np.testing.assert_array_equal(missing, expected)


def test_the_other_degrees_of_freedom_are_as_they_were(monkeypatch):
    _no_df_for(monkeypatch, MARKED, ONE_COLUMN)
    fit = _fit(contrasts=CONTRASTS)
    kept = ~np.isnan(fit.df_resid_test)
    np.testing.assert_array_equal(fit.df_resid_test[kept], _stored().df_resid_test[kept])


@pytest.mark.parametrize("field", ["coefficients", "stdev_unscaled", "cov_unscaled", "sigma"])
def test_the_adjusted_standard_deviations_and_the_estimates_are_kept(monkeypatch, field):
    _no_df_for(monkeypatch, MARKED, ONE_COLUMN)
    fit = _fit(contrasts=CONTRASTS)
    np.testing.assert_array_equal(getattr(fit, field), getattr(_stored(), field))


def test_the_status_of_the_feature_is_unchanged(monkeypatch):
    _no_df_for(monkeypatch, MARKED, ONE_COLUMN)
    fit = _fit(contrasts=CONTRASTS)
    assert list(fit.fit_status) == list(_stored().fit_status)


def test_after_ebayes_that_column_has_no_p_value(monkeypatch):
    _no_df_for(monkeypatch, MARKED, ONE_COLUMN)
    fit = _quietly(dp.ebayes, _fit(contrasts=CONTRASTS))
    missing = np.isnan(fit.p_value)
    expected = np.zeros_like(missing)
    expected[MARKED, 1] = True
    np.testing.assert_array_equal(missing, expected)


def test_after_ebayes_that_column_has_a_t_statistic(monkeypatch):
    _no_df_for(monkeypatch, MARKED, ONE_COLUMN)
    fit = _quietly(dp.ebayes, _fit(contrasts=CONTRASTS))
    assert np.isfinite(fit.t).all()


def test_after_ebayes_the_other_p_values_are_as_they_were(monkeypatch):
    _no_df_for(monkeypatch, MARKED, ONE_COLUMN)
    fit = _quietly(dp.ebayes, _fit(contrasts=CONTRASTS))
    kept = ~np.isnan(fit.p_value)
    np.testing.assert_array_equal(fit.p_value[kept], _stored_ebayes().p_value[kept])


@pytest.mark.parametrize(
    "reasons_by_column, label",
    [
        ({5: "not finite", 1: "below zero"}, "below zero; not finite"),
        ({1: "not finite", 5: "below zero"}, "not finite; below zero"),
        ({0: "zero variance", 2: "zero variance", 6: "zero variance"}, "zero variance"),
        ({6: "not finite", 0: "below zero", 3: "not finite"}, "below zero; not finite"),
        (
            {4: "zero variance", 2: "not finite", 0: "below zero"},
            "below zero; not finite; zero variance",
        ),
    ],
    ids=[
        "two reasons, given out of order",
        "two reasons",
        "one reason three times",
        "a reason repeated after another",
        "three reasons",
    ],
)
def test_each_reason_is_named_once_in_the_order_of_the_columns(
    monkeypatch, reasons_by_column, label
):
    _no_df_for(monkeypatch, MARKED, reasons_by_column)
    fit = _fit(contrasts=CONTRASTS)
    assert fit.ddf_method_used[MARKED] == f"Kenward-Roger (df not computed: {label})"


def test_without_contrasts_a_coefficient_without_degrees_of_freedom_is_labelled(monkeypatch):
    # column 2 of the four coefficients is stage_late
    _no_df_for(monkeypatch, MARKED, {2: "not finite"})
    fit = _fit()
    assert fit.ddf_method_used[MARKED] == "Kenward-Roger (df not computed: not finite)"
    assert np.isnan(fit.df_resid_test[MARKED, 2])
    assert np.isfinite(np.delete(fit.df_resid_test[MARKED], 2)).all()


# =============================================================================
# 7. The warning of fit_models
# =============================================================================


def test_fit_models_does_not_warn_ordinarily():
    assert _fit_and_warnings()[1] == []


def test_fit_models_warns_once_for_a_call(monkeypatch):
    _no_df_for(monkeypatch, MARKED, {1: "below zero", 5: "not finite"})
    assert len(_fit_and_warnings()[1]) == 1


def test_fit_models_warning_counts_one_feature(monkeypatch):
    _no_df_for(monkeypatch, MARKED, ONE_COLUMN)
    assert f"1 of {N_GENES} features has" in _fit_and_warnings()[1][0]


def test_fit_models_warning_counts_a_feature_without_contrasts(monkeypatch):
    _no_df_for(monkeypatch, MARKED, {2: "not finite"})
    assert f"1 of {N_GENES} features has" in _fit_and_warnings(contrasts=None)[1][0]


def test_fit_models_warning_counts_every_feature(monkeypatch):
    real = fitting.compute_kr_adjustment

    def stand_in(*args, **kwargs):
        result = real(*args, **kwargs)
        df = np.array(result.df, dtype=float)
        df[0] = np.nan
        reasons = ("not finite", *result.df_reasons[1:])
        return dataclasses.replace(result, df=df, df_reasons=reasons)

    monkeypatch.setattr(fitting, "compute_kr_adjustment", stand_in)
    assert f"{N_GENES} of {N_GENES} features have" in _fit_and_warnings()[1][0]


def test_fit_models_warning_says_where_the_reason_is(monkeypatch):
    _no_df_for(monkeypatch, MARKED, ONE_COLUMN)
    assert "ddf_method_used" in _fit_and_warnings()[1][0]


# =============================================================================
# 8. The functions underneath
# =============================================================================


def _unit(column, p=4):
    row = np.zeros(p)
    row[column] = 1.0
    return row


def test_a_row_with_degrees_of_freedom_has_no_reason():
    unadjusted, adjustment = _adjustment()
    df, reason = kr.lb_ddf_and_reason(
        _unit(1), unadjusted, adjustment.vcov_adj, adjustment.P, adjustment.W
    )
    assert reason is None
    assert df == kr.lb_ddf(_unit(1), unadjusted, adjustment.vcov_adj, adjustment.P, adjustment.W)


def test_a_row_of_zeros_has_zero_variance():
    unadjusted, adjustment = _adjustment()
    df, reason = kr.lb_ddf_and_reason(
        np.zeros(4), unadjusted, adjustment.vcov_adj, adjustment.P, adjustment.W
    )
    assert np.isnan(df)
    assert reason == kr.ZERO_VARIANCE == "zero variance"


def test_no_uncertainty_in_the_variance_parameters_is_not_finite():
    unadjusted, adjustment = _adjustment()
    df, reason = kr.lb_ddf_and_reason(
        _unit(1), unadjusted, adjustment.vcov_adj, adjustment.P, np.zeros_like(adjustment.W)
    )
    assert np.isnan(df)
    assert reason == kr.NOT_FINITE == "not finite"


def test_a_value_below_zero_is_named():
    unadjusted, adjustment = _adjustment()
    df, reason = kr.lb_ddf_and_reason(
        _unit(1), unadjusted, adjustment.vcov_adj, adjustment.P, -adjustment.W
    )
    assert np.isnan(df)
    assert reason == kr.BELOW_ZERO == "below zero"


def test_without_rows_the_adjustment_gives_the_coefficients():
    _unadjusted, adjustment = _adjustment()
    assert adjustment.df.shape == (4,)
    assert adjustment.df_reasons == (None,) * 4


def test_rows_of_the_identity_are_the_coefficients():
    _unadjusted, plain = _adjustment()
    _unadjusted, with_rows = _adjustment(hypotheses=np.eye(4))
    np.testing.assert_array_equal(with_rows.df, plain.df)


def test_the_adjustment_gives_degrees_of_freedom_for_each_row_given():
    L = _matrices()[5]
    rows = np.vstack([L.T, np.eye(4)])
    unadjusted, adjustment = _adjustment(hypotheses=rows)
    expected = [
        kr.lb_ddf(row, unadjusted, adjustment.vcov_adj, adjustment.P, adjustment.W) for row in rows
    ]
    np.testing.assert_array_equal(adjustment.df, expected)
    assert adjustment.df_reasons == (None,) * 7


def test_the_adjusted_standard_deviations_stay_those_of_the_coefficients():
    L = _matrices()[5]
    _unadjusted, plain = _adjustment()
    _unadjusted, with_rows = _adjustment(hypotheses=np.vstack([L.T, np.eye(4)]))
    np.testing.assert_array_equal(with_rows.stdev_unscaled_adj, plain.stdev_unscaled_adj)


def test_a_row_that_cannot_be_computed_leaves_the_other_rows():
    rows = np.vstack([np.zeros(4), np.eye(4)])
    _unadjusted, plain = _adjustment()
    _unadjusted, adjustment = _adjustment(hypotheses=rows)
    assert adjustment.success is True
    assert np.isnan(adjustment.df[0])
    np.testing.assert_array_equal(adjustment.df[1:], plain.df)
    assert adjustment.df_reasons == ("zero variance", None, None, None, None)


def test_by_maximum_likelihood_the_adjustment_is_refused_whatever_the_rows():
    _unadjusted, adjustment = _adjustment(hypotheses=np.eye(4), reml=False)
    assert adjustment.success is False


@pytest.mark.parametrize("function", ["fit_gene", "fit_genes_parallel"])
def test_the_low_level_functions_fit_contrasts_with_kenward_roger(function):
    expression, _weights, X, Z, blocks, L = _matrices()
    if function == "fit_gene":
        results = [
            fitting.fit_gene(
                expression[0], X, Z, blocks, ddf="Kenward-Roger", reml=True, contrasts=L
            )
        ]
    else:
        results = fitting.fit_genes_parallel(
            expression[:2],
            X,
            Z,
            blocks,
            n_jobs=1,
            verbose=False,
            ddf="Kenward-Roger",
            reml=True,
            contrasts=L,
        )
    for g, result in enumerate(results):
        fit = _stored()
        assert result.ddf_method == "Kenward-Roger"
        for field, stored in [
            ("coefficients", "coefficients"),
            ("stdev_unscaled", "stdev_unscaled"),
            ("df_test", "df_resid_test"),
        ]:
            np.testing.assert_array_equal(getattr(result, field), getattr(fit, stored)[g])


def _with_a_row_of_zeros():
    # fit_models refuses a contrast of zeros; the low-level function takes
    # the matrix as it is given
    expression, _weights, X, Z, blocks, L = _matrices()
    L = L.copy()
    L[:, 1] = 0.0
    return _quietly(
        fitting.fit_gene, expression[0], X, Z, blocks, ddf="Kenward-Roger", reml=True, contrasts=L
    )


def test_a_contrast_of_zeros_has_no_degrees_of_freedom_and_the_feature_says_why():
    result = _with_a_row_of_zeros()
    assert result.ddf_method == "Kenward-Roger (df not computed: zero variance)"
    assert np.isnan(result.df_test[1])


def test_a_contrast_of_zeros_leaves_the_other_columns_as_they_are():
    result = _with_a_row_of_zeros()
    kept = [0, 2, 3, 4, 5, 6]
    fit = _stored()
    np.testing.assert_array_equal(np.asarray(result.df_test)[kept], fit.df_resid_test[0, kept])
    np.testing.assert_array_equal(result.stdev_unscaled[kept], fit.stdev_unscaled[0, kept])
    assert result.coefficients[1] == 0.0
    assert result.stdev_unscaled[1] == 0.0
