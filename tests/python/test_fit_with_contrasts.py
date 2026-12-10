"""
Fitting with contrasts: fit_models(contrasts=...), for fixed-effects models and
for mixed models with Satterthwaite degrees of freedom.

A contrast is a weighted sum of the coefficients of a model, with weights l.
For each feature it gets

    estimate                      l' beta
    unscaled standard deviation   sqrt(l' C l), C the unscaled covariance of
                                  that feature's coefficients
    test degrees of freedom       n - p for a fixed-effects model; the
                                  Satterthwaite value of the row l for a mixed
                                  model, with the limits a coefficient gets

and the fit holds the contrasts in front of the coefficients, as dream does:
test_names is the contrast names and then coef_names, and every per-column
array has a column for each. coef_names, design_matrix, cov_unscaled and
model_coefficients describe the model and do not change.

The data are those of the Design D reference, read from its files: 36
samples, 12 donors with one sample at each of three stages, an age for each
donor and a batch crossed with donor. Nothing here is compared with R; that
is tests/python/test_design_d_against_dream.py.

The rules tested here:

     1. The layout of a fit with contrasts, and of one without.
     2. With contrasts, everything about the model and its coefficients is
        what it is without them, to the last bit.
     3. What a contrast holds: the estimate, the standard deviation and the
        degrees of freedom above.
     4. Invariants: a contrast with one weight of 1 repeats its coefficient
        exactly; the reverse of a contrast; a multiple of a contrast; the
        same comparison with and without an intercept, and after another
        level is made the reference.
     5. A dictionary of expressions, a dictionary of weights and a DataFrame
        with its rows in any order give the same fit, from a formula or a
        design.
     6. Empirical Bayes: the prior is estimated once for a feature, so
        s2_prior, df_prior, s2_post and every statistic of the coefficient
        columns are the same with and without contrasts, to the last bit.
     7. ebayes and then get_results: every statistic is filled for a contrast,
        and the table of a contrast is that column of the fit.
     8. A feature with no usable fit, failed or LOW_DF, is NaN in every
        column. A fit at the boundary is a fit.
     9. on_invalid: a contrast of a dictionary that names a coefficient the
        model does not have stops the call, or with "skip" is left out with a
        warning. With every contrast skipped the fit is the fit without
        contrasts.
    10. Contrasts with Kenward-Roger are refused for now, before anything is
        fitted.
    11. fitted_values, residuals and keep on a fit with contrasts.
    12. The low-level functions take a (p, k) array as it is given.
    13. Where a cross-product cannot be factorised, the standard deviation of
        a contrast comes from the pseudoinverse those of the coefficients
        come from.

Not covered here: Kenward-Roger contrasts; a Satterthwaite calculation that
fails for one column and not another, which no input here produces;
get_results on a fit without ebayes, whose degrees of freedom are wrong for a
mixed model until get_results is reworked.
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
from dreampy.contrasts import ContrastWarning, check_contrasts
from dreampy.de_types import FitStatus

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "dream_reference"
N_GENES = 40

MODELS = {
    "fixed": "~ stage + age",
    "fixed_no_intercept": "~ 0 + stage + age",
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
PER_COLUMN = ["coefficients", "stdev_unscaled", "df_resid_test"]
AFTER_EBAYES = ["t", "p_value", "df_total", "lods", "z_std"]


# =============================================================================
# Data and helpers
# =============================================================================


@functools.cache
def _data():
    expression = pd.read_csv(REFERENCE_DIR / "design_d_expression.csv", index_col=0)
    weights = pd.read_csv(REFERENCE_DIR / "design_d_weights.csv", index_col=0)
    metadata = pd.read_csv(REFERENCE_DIR / "design_d_metadata.csv", index_col=0)
    assert list(expression.columns) == list(metadata.index)
    genes = list(expression.index[:N_GENES])
    return (
        expression.loc[genes].to_numpy(dtype=float),
        weights.loc[genes].to_numpy(dtype=float),
        metadata[["donor", "batch", "stage", "age"]].copy(),
        np.array(genes),
    )


def _quietly(function, *args, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **settings)


def _fit(model="one", contrasts=None, weighted=False, Y=None, metadata=None, **settings):
    """A fit of the first 40 genes. Mixed models ask for Satterthwaite."""
    expression, weights, md, genes = _data()
    settings.setdefault("ddf", "Satterthwaite")
    return _quietly(
        dp.fit_models,
        expression if Y is None else Y,
        MODELS.get(model, model),
        md if metadata is None else metadata,
        weights=weights if weighted else None,
        gene_names=genes,
        show_progress=False,
        contrasts=contrasts,
        **settings,
    )


@functools.cache
def _stored(model, with_contrasts, weighted=False):
    """One fit for each model, with the three contrasts or without, made once."""
    return _fit(model, CONTRASTS if with_contrasts else None, weighted=weighted)


@functools.cache
def _stored_ebayes(model, with_contrasts, weighted=False):
    return _quietly(dp.ebayes, _stored(model, with_contrasts, weighted))


def _column(fit, field, name):
    return getattr(fit, field)[:, list(fit.test_names).index(name)]


def _weights_of(fit, name):
    return fit.contrast_matrix[:, list(fit.contrast_names).index(name)]


FITS = [
    pytest.param("fixed", False, id="fixed"),
    pytest.param("fixed", True, id="fixed, weighted"),
    pytest.param("one", False, id="one random effect"),
    pytest.param("one", True, id="one random effect, weighted"),
    pytest.param("two", False, id="two random effects"),
]


def test_the_data_are_what_the_tests_assume():
    expression, weights, metadata, _genes = _data()
    assert expression.shape == weights.shape == (N_GENES, 36)
    assert sorted(metadata["stage"].unique()) == ["control", "early", "late"]
    assert metadata["donor"].nunique() == 12


# =============================================================================
# 1. The layout
# =============================================================================


@pytest.mark.parametrize("model, weighted", FITS)
def test_test_names_are_the_contrasts_and_then_the_coefficients(model, weighted):
    assert list(_stored(model, True, weighted).test_names) == NAMES + COEFS


@pytest.mark.parametrize("model, weighted", FITS)
def test_contrast_names_are_those_given_in_their_order(model, weighted):
    assert list(_stored(model, True, weighted).contrast_names) == NAMES


@pytest.mark.parametrize("model, weighted", FITS)
def test_contrast_matrix_is_the_checked_matrix(model, weighted):
    _expression, _weights, metadata, _genes = _data()
    design = _quietly(dp.build_design, MODELS[model], metadata)
    expected = _quietly(check_contrasts, CONTRASTS, design).to_numpy()
    fit = _stored(model, True, weighted)
    assert fit.contrast_matrix.shape == (len(COEFS), len(NAMES))
    np.testing.assert_array_equal(fit.contrast_matrix, expected)


@pytest.mark.parametrize("model, weighted", FITS)
def test_coef_names_still_describe_the_model(model, weighted):
    fit = _stored(model, True, weighted)
    assert list(fit.coef_names) == COEFS
    assert fit.design_matrix.shape == (36, len(COEFS))


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("model, weighted", FITS)
def test_a_per_column_array_has_a_column_for_each_tested_name(model, weighted, field):
    fit = _stored(model, True, weighted)
    assert getattr(fit, field).shape == (N_GENES, len(NAMES) + len(COEFS))


@pytest.mark.parametrize("model, weighted", FITS)
def test_cov_unscaled_stays_in_the_space_of_the_model(model, weighted):
    fit = _stored(model, True, weighted)
    assert fit.cov_unscaled.shape == (N_GENES, len(COEFS), len(COEFS))


@pytest.mark.parametrize("model, weighted", FITS)
def test_n_test_counts_every_tested_column(model, weighted):
    assert _stored(model, True, weighted).n_test == len(NAMES) + len(COEFS)


@pytest.mark.parametrize("model, weighted", FITS)
def test_without_contrasts_the_fit_names_none(model, weighted):
    fit = _stored(model, False, weighted)
    assert fit.contrast_matrix is None
    assert fit.contrast_names is None
    assert list(fit.test_names) == COEFS


def test_one_contrast_is_one_column():
    fit = _fit("fixed", {"late_vs_early": "stage_late - stage_early"})
    assert list(fit.test_names) == ["late_vs_early", *COEFS]
    assert fit.contrast_matrix.shape == (len(COEFS), 1)


def test_the_fit_does_not_hold_the_matrix_it_was_given():
    _expression, _weights, metadata, _genes = _data()
    design = _quietly(dp.build_design, MODELS["fixed"], metadata)
    given = _quietly(check_contrasts, CONTRASTS, design)
    before = given.to_numpy().copy()
    fit = _fit("fixed", given)
    fit.contrast_matrix[0, 0] = 99.0
    np.testing.assert_array_equal(given.to_numpy(), before)


# =============================================================================
# 2. The model and its coefficients are what they are without contrasts
# =============================================================================


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_coefficient_columns_are_those_of_the_fit_without_contrasts(model, weighted, field):
    with_contrasts = getattr(_stored(model, True, weighted), field)[:, len(NAMES) :]
    np.testing.assert_array_equal(with_contrasts, getattr(_stored(model, False, weighted), field))


@pytest.mark.parametrize(
    "field", ["sigma", "df_resid_eb", "cov_unscaled", "ave_expr", "fit_status", "design_matrix"]
)
@pytest.mark.parametrize("model, weighted", FITS)
def test_what_does_not_depend_on_contrasts_is_unchanged(model, weighted, field):
    np.testing.assert_array_equal(
        getattr(_stored(model, True, weighted), field),
        getattr(_stored(model, False, weighted), field),
    )


@pytest.mark.parametrize("model", ["one", "two"])
def test_the_variance_parameters_are_unchanged(model):
    with_contrasts, without = _stored(model, True), _stored(model, False)
    assert set(with_contrasts.theta) == set(without.theta)
    for name in without.theta:
        np.testing.assert_array_equal(with_contrasts.theta[name], without.theta[name])


@pytest.mark.parametrize("model", ["one", "two"])
def test_the_member_effects_are_unchanged(model):
    with_contrasts, without = _stored(model, True), _stored(model, False)
    for name in without.random_effects:
        np.testing.assert_array_equal(
            with_contrasts.random_effects[name], without.random_effects[name]
        )


@pytest.mark.parametrize("model, weighted", FITS)
def test_model_coefficients_is_the_block_of_the_model(model, weighted):
    np.testing.assert_array_equal(
        _stored(model, True, weighted).model_coefficients,
        _stored(model, False, weighted).coefficients,
    )


@pytest.mark.parametrize("model", ["one", "two"])
def test_the_method_of_each_feature_is_unchanged(model):
    assert list(_stored(model, True).ddf_method_used) == list(_stored(model, False).ddf_method_used)


# =============================================================================
# 3. What a contrast holds
# =============================================================================


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_estimate_is_the_weighted_sum_of_the_coefficients(model, weighted, name):
    fit = _stored(model, True, weighted)
    expected = fit.model_coefficients @ _weights_of(fit, name)
    np.testing.assert_allclose(_column(fit, "coefficients", name), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_standard_deviation_is_from_the_covariance_of_the_feature(model, weighted, name):
    fit = _stored(model, True, weighted)
    weights = _weights_of(fit, name)
    expected = np.sqrt(np.einsum("i,gij,j->g", weights, fit.cov_unscaled, weights))
    np.testing.assert_allclose(_column(fit, "stdev_unscaled", name), expected, rtol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_with_weights_the_standard_deviation_is_exact(name):
    # From each feature's own weights, where limma takes one correlation
    # matrix, that of the design without weights, for every feature.
    _expression, weights, _metadata, _genes = _data()
    fit = _stored("fixed", True, True)
    X, contrast = fit.design_matrix, _weights_of(fit, name)
    exact = [np.sqrt(contrast @ np.linalg.inv(X.T @ (X * w[:, None])) @ contrast) for w in weights]
    np.testing.assert_allclose(_column(fit, "stdev_unscaled", name), exact, rtol=1e-10)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_a_fixed_effects_contrast_has_n_minus_p_degrees_of_freedom(weighted, name):
    fit = _stored("fixed", True, weighted)
    np.testing.assert_array_equal(_column(fit, "df_resid_test", name), 36.0 - len(COEFS))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("model, weighted", [f for f in FITS if f.values[0] != "fixed"])
def test_a_mixed_model_contrast_has_degrees_of_freedom_within_the_limits(model, weighted, name):
    df = _column(_stored(model, True, weighted), "df_resid_test", name)
    assert np.all(np.isfinite(df))
    assert np.all(df >= 1.0)
    assert np.all(df <= 36.0 - len(COEFS))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("model", ["one", "two"])
def test_the_degrees_of_freedom_are_those_of_the_row_at_the_fitted_parameters(model, name):
    _expression, _weights, metadata, _genes = _data()
    expression = _data()[0]
    fit = _stored(model, True)
    design = _quietly(dp.build_design, MODELS[model], metadata)
    X, Z = np.asarray(design.X, dtype=float), np.asarray(design.Z, dtype=float)
    row = _weights_of(fit, name)
    for g in range(0, N_GENES, 5):
        theta = np.array([fit.theta[group][g] for group in design.grouping_names])
        expected = _quietly(
            fitting.compute_satterthwaite_df_from_matrices,
            expression[g],
            X,
            Z,
            np.ones(36),
            list(design.block_sizes),
            theta,
            fit.sigma[g],
            reml=True,
            hypotheses=row,
        )
        np.testing.assert_allclose(
            _column(fit, "df_resid_test", name)[g], expected[0], rtol=1e-6, err_msg=f"gene {g}"
        )


# =============================================================================
# 4. Invariants
# =============================================================================


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("coefficient", ["stage_late", "age", "(Intercept)"])
@pytest.mark.parametrize("model, weighted", FITS)
def test_one_weight_of_one_repeats_the_coefficient_exactly(model, weighted, coefficient, field):
    fit = _fit(model, {"again": {coefficient: 1}}, weighted=weighted)
    np.testing.assert_array_equal(_column(fit, field, "again"), _column(fit, field, coefficient))


@pytest.mark.parametrize("field", AFTER_EBAYES)
@pytest.mark.parametrize("model", ["fixed", "one"])
def test_one_weight_of_one_repeats_the_statistics_of_the_coefficient(model, field):
    fit = _quietly(dp.ebayes, _fit(model, {"again": {"stage_late": 1}}))
    np.testing.assert_array_equal(_column(fit, field, "again"), _column(fit, field, "stage_late"))


REVERSED = {"forward": "stage_late - stage_early", "backward": "stage_early - stage_late"}


@pytest.mark.parametrize("model, weighted", FITS)
def test_the_reverse_of_a_contrast_has_the_estimate_with_the_other_sign(model, weighted):
    fit = _fit(model, REVERSED, weighted=weighted)
    np.testing.assert_array_equal(
        _column(fit, "coefficients", "backward"), -_column(fit, "coefficients", "forward")
    )


@pytest.mark.parametrize("field", ["stdev_unscaled", "df_resid_test"])
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_reverse_of_a_contrast_has_the_same_precision(model, weighted, field):
    fit = _fit(model, REVERSED, weighted=weighted)
    np.testing.assert_array_equal(_column(fit, field, "backward"), _column(fit, field, "forward"))


DOUBLED = {"once": "stage_late - stage_early", "twice": "2 * (stage_late - stage_early)"}


@pytest.mark.parametrize("field", ["coefficients", "stdev_unscaled"])
@pytest.mark.parametrize("model, weighted", FITS)
def test_twice_a_contrast_has_twice_the_estimate_and_standard_deviation(model, weighted, field):
    fit = _fit(model, DOUBLED, weighted=weighted)
    np.testing.assert_allclose(
        _column(fit, field, "twice"), 2.0 * _column(fit, field, "once"), rtol=1e-13
    )


@pytest.mark.parametrize("field", ["df_resid_test", "t", "p_value", "z_std"])
@pytest.mark.parametrize("model", ["fixed", "one", "two"])
def test_twice_a_contrast_is_the_same_test(model, field):
    fit = _quietly(dp.ebayes, _fit(model, DOUBLED))
    np.testing.assert_allclose(_column(fit, field, "twice"), _column(fit, field, "once"), rtol=1e-9)


COMPARISONS = {
    "with": {
        "late_vs_early": "stage_late - stage_early",
        "disease_vs_control": "(stage_early + stage_late) / 2",
    },
    "without": {
        "late_vs_early": "stage_late - stage_early",
        "disease_vs_control": "(stage_early + stage_late) / 2 - stage_control",
    },
}


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("name", ["late_vs_early", "disease_vs_control"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_a_comparison_is_the_same_with_and_without_an_intercept(weighted, name, field):
    with_intercept = _fit("fixed", COMPARISONS["with"], weighted=weighted)
    without = _quietly(_fit, "fixed_no_intercept", COMPARISONS["without"], weighted=weighted)
    np.testing.assert_allclose(
        _column(without, field, name), _column(with_intercept, field, name), rtol=1e-9, atol=1e-11
    )


def _with_reference(level):
    metadata = _data()[2].copy()
    others = [s for s in ["control", "early", "late"] if s != level]
    metadata["stage"] = pd.Categorical(metadata["stage"], categories=[level, *others])
    return metadata


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_a_contrast_of_two_levels_is_the_coefficient_under_the_other_reference(weighted, field):
    contrast = _fit("fixed", {"late_vs_early": "stage_late - stage_early"}, weighted=weighted)
    refitted = _fit("fixed", weighted=weighted, metadata=_with_reference("early"))
    np.testing.assert_allclose(
        _column(contrast, field, "late_vs_early"),
        _column(refitted, field, "stage_late"),
        rtol=1e-9,
        atol=1e-11,
    )


# =============================================================================
# 5. The ways a contrast can be given
# =============================================================================

AS_WEIGHTS = {
    "late_vs_early": {"stage_late": 1, "stage_early": -1},
    "disease_vs_control": {"stage_early": 0.5, "stage_late": 0.5},
    "late_vs_ten_years": {"stage_late": 1, "age": -10},
}


def _as_frame(model, order=None):
    design = _quietly(dp.build_design, MODELS[model], _data()[2])
    frame = _quietly(dp.make_contrasts, design, contrasts=CONTRASTS)
    return frame if order is None else frame.iloc[order]


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("model", ["fixed", "one"])
@pytest.mark.parametrize(
    "given",
    [
        pytest.param(lambda model: AS_WEIGHTS, id="weights"),
        pytest.param(lambda model: _as_frame(model), id="frame"),
        pytest.param(lambda model: _as_frame(model, [3, 1, 0, 2]), id="frame, rows reordered"),
    ],
)
def test_every_way_of_giving_a_contrast_gives_the_same_fit(given, model, field):
    fit = _fit(model, given(model))
    assert list(fit.test_names) == NAMES + COEFS
    np.testing.assert_array_equal(getattr(fit, field), getattr(_stored(model, True), field))


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("model", ["fixed", "one"])
def test_a_design_with_contrasts_gives_the_fit_of_its_formula(model, field):
    expression, _weights, metadata, genes = _data()
    design = _quietly(dp.build_design, MODELS[model], metadata)
    fit = _quietly(
        dp.fit_models,
        expression,
        design,
        gene_names=genes,
        ddf="Satterthwaite",
        show_progress=False,
        contrasts=CONTRASTS,
    )
    np.testing.assert_array_equal(getattr(fit, field), getattr(_stored(model, True), field))


def test_a_contrast_with_one_weight_warns_from_fit_models():
    expression, _weights, metadata, genes = _data()
    with pytest.warns(ContrastWarning, match="'only_late'"):
        dp.fit_models(
            expression,
            MODELS["fixed"],
            metadata,
            gene_names=genes,
            show_progress=False,
            contrasts={"only_late": "stage_late"},
        )


def test_a_frame_from_make_contrasts_does_not_warn_from_fit_models():
    expression, _weights, metadata, genes = _data()
    frame = _quietly(dp.make_contrasts, MODELS["fixed"], metadata, pairwise="stage")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = dp.fit_models(
            expression,
            MODELS["fixed"],
            metadata,
            gene_names=genes,
            show_progress=False,
            contrasts=frame,
        )
    assert list(fit.contrast_names) == ["early_vs_control", "late_vs_control", "late_vs_early"]


@pytest.mark.parametrize(
    "contrasts", ["stage_late - stage_early", ["stage_late"], 1, np.eye(4)], ids=repr
)
def test_contrasts_are_a_dictionary_or_a_data_frame(contrasts):
    with pytest.raises(TypeError, match="dictionary"):
        _fit("fixed", contrasts)


@pytest.mark.parametrize(
    "contrasts, fragment",
    [
        ({"c": "stage_late - stage_middle"}, "'stage_middle'"),
        ({"c": "stage_late - stage_late"}, "zero"),
        ({"age": "stage_late - stage_early"}, "'age'"),
        ({"c": "stage_late * stage_early"}, "linear"),
        ({}, "no contrast"),
    ],
    ids=["unknown coefficient", "every weight zero", "name of a coefficient", "not linear", "none"],
)
def test_a_contrast_that_is_refused_stops_the_call(contrasts, fragment):
    with pytest.raises(ValueError, match=fragment):
        _fit("fixed", contrasts)


def _no_fit_may_start(patch):
    def refuse(*args, **settings):
        raise AssertionError("a fit was started")

    patch.setattr(fitting, "fit_genes_parallel", refuse)


@pytest.mark.parametrize("model", ["fixed", "one"])
def test_a_contrast_is_refused_before_anything_is_fitted(monkeypatch, model):
    _no_fit_may_start(monkeypatch)
    with pytest.raises(ValueError, match="'stage_middle'"):
        _fit(model, {"c": "stage_late - stage_middle"})


# =============================================================================
# 6. Empirical Bayes: the prior does not depend on the contrasts
# =============================================================================


@pytest.mark.parametrize("field", ["s2_prior", "df_prior", "s2_post"])
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_prior_is_the_same_with_and_without_contrasts(model, weighted, field):
    np.testing.assert_array_equal(
        getattr(_stored_ebayes(model, True, weighted), field),
        getattr(_stored_ebayes(model, False, weighted), field),
    )


@pytest.mark.parametrize("field", AFTER_EBAYES)
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_statistics_of_the_coefficients_are_the_same_with_contrasts(model, weighted, field):
    np.testing.assert_array_equal(
        getattr(_stored_ebayes(model, True, weighted), field)[:, len(NAMES) :],
        getattr(_stored_ebayes(model, False, weighted), field),
    )


@pytest.mark.parametrize("model, weighted", FITS)
def test_the_prior_variance_of_each_coefficient_column_is_the_same(model, weighted):
    np.testing.assert_array_equal(
        _stored_ebayes(model, True, weighted).var_prior[len(NAMES) :],
        _stored_ebayes(model, False, weighted).var_prior,
    )


# =============================================================================
# 7. ebayes, then get_results
# =============================================================================


@pytest.mark.parametrize("field", AFTER_EBAYES)
@pytest.mark.parametrize("model, weighted", FITS)
def test_every_statistic_is_filled_for_every_contrast(model, weighted, field):
    values = getattr(_stored_ebayes(model, True, weighted), field)
    assert values.shape == (N_GENES, len(NAMES) + len(COEFS))
    assert np.all(np.isfinite(values[:, : len(NAMES)]))


@pytest.mark.parametrize("model, weighted", FITS)
def test_there_is_a_prior_variance_for_every_tested_column(model, weighted):
    var_prior = _stored_ebayes(model, True, weighted).var_prior
    assert np.shape(var_prior) == (len(NAMES) + len(COEFS),)
    assert np.all(np.isfinite(var_prior))


@pytest.mark.parametrize("model, weighted", FITS)
def test_the_moderated_t_of_a_contrast_is_its_estimate_over_its_standard_error(model, weighted):
    fit = _stored_ebayes(model, True, weighted)
    k = len(NAMES)
    expected = fit.coefficients[:, :k] / (fit.stdev_unscaled[:, :k] * np.sqrt(fit.s2_post)[:, None])
    np.testing.assert_allclose(fit.t[:, :k], expected, rtol=1e-12)


def _table(model, name, weighted=False):
    fit = _stored_ebayes(model, True, weighted)
    return dp.get_results(fit, coef=name).set_index("id").loc[list(fit.gene_names)]


TABLE_COLUMNS = {
    "logfc": "coefficients",
    "t": "t",
    "p_value": "p_value",
    "b": "lods",
    "z_std": "z_std",
}


@pytest.mark.parametrize("column", list(TABLE_COLUMNS))
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("model, weighted", FITS)
def test_the_table_of_a_contrast_is_its_column_of_the_fit(model, weighted, name, column):
    fit = _stored_ebayes(model, True, weighted)
    np.testing.assert_allclose(
        _table(model, name, weighted)[column].to_numpy(),
        _column(fit, TABLE_COLUMNS[column], name),
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("model", ["fixed", "one"])
def test_the_table_has_a_row_for_every_feature_and_names_the_contrast(model, name):
    table = dp.get_results(_stored_ebayes(model, True), coef=name)
    assert len(table) == N_GENES
    assert set(table["coef"]) == {name}


@pytest.mark.parametrize("model", ["fixed", "one"])
def test_a_contrast_can_be_asked_for_by_position(model):
    fit = _stored_ebayes(model, True)
    pd.testing.assert_frame_equal(
        dp.get_results(fit, coef=1), dp.get_results(fit, coef="disease_vs_control")
    )


@pytest.mark.parametrize("model", ["fixed", "one"])
def test_a_coefficient_is_still_asked_for_by_its_name(model):
    with_contrasts = dp.get_results(_stored_ebayes(model, True), coef="stage_late")
    without = dp.get_results(_stored_ebayes(model, False), coef="stage_late")
    pd.testing.assert_frame_equal(with_contrasts, without)


@pytest.mark.parametrize("model", ["fixed", "one"])
def test_the_table_of_a_repeated_coefficient_is_the_table_of_the_coefficient(model):
    fit = _quietly(dp.ebayes, _fit(model, {"again": {"stage_late": 1}}))
    again = dp.get_results(fit, coef="again").drop(columns="coef")
    coefficient = dp.get_results(fit, coef="stage_late").drop(columns="coef")
    pd.testing.assert_frame_equal(again, coefficient)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("model", ["fixed", "one"])
def test_the_adjustment_is_over_the_one_column(model, name):
    table = _table(model, name)
    p = table["p_value"].to_numpy()
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    expected = np.empty(len(p))
    expected[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    np.testing.assert_allclose(table["adj_p_val"].to_numpy(), expected, rtol=1e-12)


@pytest.mark.parametrize("model", ["fixed", "one"])
def test_a_name_that_is_not_tested_lists_contrasts_and_coefficients_apart(model):
    with pytest.raises(ValueError) as raised:
        dp.get_results(_stored_ebayes(model, True), coef="nothing")
    message = str(raised.value)
    assert "'nothing'" in message
    assert message.index("late_vs_ten_years") < message.index("(Intercept)")
    assert "Contrasts" in message
    assert "Coefficients" in message


# =============================================================================
# 8. Features with no usable fit, and fits at the boundary
# =============================================================================


def _with_a_constant_feature():
    expression = _data()[0].copy()
    expression[3] = 5.0
    return expression


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("model", ["fixed", "one"])
def test_a_failed_feature_is_nan_in_every_column(model, field):
    fit = _fit(model, CONTRASTS, Y=_with_a_constant_feature())
    assert fit.fit_status[3] == FitStatus.FAILED
    assert np.all(np.isnan(getattr(fit, field)[3]))


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("model", ["fixed", "one"])
def test_a_failed_feature_leaves_the_others_as_they_are(model, field):
    fit = _fit(model, CONTRASTS, Y=_with_a_constant_feature())
    others = np.arange(N_GENES) != 3
    np.testing.assert_array_equal(
        getattr(fit, field)[others], getattr(_stored(model, True), field)[others]
    )


@pytest.mark.parametrize("field", ["t", "p_value", "lods"])
@pytest.mark.parametrize("model", ["fixed", "one"])
def test_a_failed_feature_has_no_statistics_for_a_contrast(model, field):
    fit = _quietly(dp.ebayes, _fit(model, CONTRASTS, Y=_with_a_constant_feature()))
    assert np.all(np.isnan(getattr(fit, field)[3]))


def test_a_failed_feature_is_nan_in_the_table_of_a_contrast():
    fit = _quietly(dp.ebayes, _fit("one", CONTRASTS, Y=_with_a_constant_feature()))
    row = dp.get_results(fit, coef="late_vs_early").set_index("id").loc[fit.gene_names[3]]
    assert np.isnan(row["logfc"])
    assert np.isnan(row["p_value"])


def _report_no_residual_df(patch, gene):
    """Let the real fit run, then report half a residual degree of freedom for one feature."""
    real = fitting.fit_lmm
    row = np.array(_data()[0][gene], dtype=float)

    def reporting(*args, **settings):
        result = real(*args, **settings)
        if np.array_equal(settings["y"], row):
            result = dataclasses.replace(result, df_resid=0.5)
        return result

    patch.setattr(fitting, "fit_lmm", reporting)


@pytest.mark.parametrize("field", PER_COLUMN)
def test_a_low_df_feature_is_nan_in_every_column(monkeypatch, field):
    _report_no_residual_df(monkeypatch, 7)
    fit = _fit("one", CONTRASTS)
    assert fit.fit_status[7] == FitStatus.LOW_DF
    assert getattr(fit, field).shape == (N_GENES, len(NAMES) + len(COEFS))
    assert np.all(np.isnan(getattr(fit, field)[7]))


@pytest.mark.parametrize("field", PER_COLUMN)
def test_a_low_df_feature_leaves_the_others_as_they_are(monkeypatch, field):
    _report_no_residual_df(monkeypatch, 7)
    fit = _fit("one", CONTRASTS)
    others = np.arange(N_GENES) != 7
    np.testing.assert_array_equal(
        getattr(fit, field)[others], getattr(_stored("one", True), field)[others]
    )


@pytest.mark.parametrize("model", ["one", "two"])
def test_some_fits_here_are_at_the_boundary(model):
    assert np.any(_stored(model, True).fit_status == FitStatus.BOUNDARY)


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("model", ["one", "two"])
def test_a_fit_at_the_boundary_has_numbers_for_every_contrast(model, field):
    fit = _stored(model, True)
    at_boundary = fit.fit_status == FitStatus.BOUNDARY
    assert np.all(np.isfinite(getattr(fit, field)[at_boundary][:, : len(NAMES)]))


# =============================================================================
# 9. on_invalid
# =============================================================================

ONE_ABSENT = {
    "late_vs_early": "stage_late - stage_early",
    "late_vs_middle": "stage_late - stage_middle",
    "disease_vs_control": {"stage_early": 0.5, "stage_late": 0.5},
}
ALL_ABSENT = {"late_vs_middle": "stage_late - stage_middle", "other": {"stage_other": 1, "age": -1}}
PRESENT = {key: ONE_ABSENT[key] for key in ("late_vs_early", "disease_vs_control")}


def _call(contrasts, model="fixed", **settings):
    expression, _weights, metadata, genes = _data()
    return dp.fit_models(
        expression,
        MODELS.get(model, model),
        metadata,
        gene_names=genes,
        ddf="Satterthwaite",
        show_progress=False,
        contrasts=contrasts,
        **settings,
    )


@pytest.mark.parametrize("settings", [{}, {"on_invalid": "raise"}], ids=["default", "raise"])
def test_a_coefficient_the_model_lacks_stops_the_call(settings):
    with pytest.raises(ValueError, match="'stage_middle'"):
        _call(ONE_ABSENT, **settings)


@pytest.mark.parametrize("model", ["fixed", "one"])
def test_skip_leaves_the_contrast_out(model):
    fit = _quietly(_call, ONE_ABSENT, model, on_invalid="skip")
    assert list(fit.contrast_names) == ["late_vs_early", "disease_vs_control"]
    assert list(fit.test_names) == ["late_vs_early", "disease_vs_control", *COEFS]


@pytest.mark.parametrize("field", PER_COLUMN)
@pytest.mark.parametrize("model", ["fixed", "one"])
def test_skip_gives_the_fit_of_the_contrasts_that_are_left(model, field):
    skipped = _quietly(_call, ONE_ABSENT, model, on_invalid="skip")
    np.testing.assert_array_equal(getattr(skipped, field), getattr(_fit(model, PRESENT), field))


def test_skip_warns_with_the_contrast_and_the_coefficient():
    with pytest.warns(ContrastWarning) as caught:
        _call(ONE_ABSENT, on_invalid="skip")
    messages = [str(w.message) for w in caught]
    assert any("'late_vs_middle'" in m and "'stage_middle'" in m for m in messages)


def test_skip_warns_once_for_all_that_are_skipped():
    with pytest.warns(ContrastWarning) as caught:
        _call(ALL_ABSENT, on_invalid="skip")
    naming = [str(w.message) for w in caught if "'late_vs_middle'" in str(w.message)]
    assert len(naming) == 1
    assert "'other'" in naming[0]


@pytest.mark.parametrize("model", ["fixed", "one"])
def test_with_every_contrast_skipped_the_fit_names_no_contrast(model):
    fit = _quietly(_call, ALL_ABSENT, model, on_invalid="skip")
    assert fit.contrast_matrix is None
    assert fit.contrast_names is None
    assert list(fit.test_names) == COEFS


@pytest.mark.parametrize(
    "field", [*PER_COLUMN, "sigma", "df_resid_eb", "cov_unscaled", "fit_status"]
)
@pytest.mark.parametrize("model", ["fixed", "one"])
def test_with_every_contrast_skipped_the_fit_is_the_fit_without_contrasts(model, field):
    fit = _quietly(_call, ALL_ABSENT, model, on_invalid="skip")
    np.testing.assert_array_equal(getattr(fit, field), getattr(_stored(model, False), field))


@pytest.mark.filterwarnings("ignore::dreampy.DesignWarning")
def test_skip_leaves_out_a_contrast_on_a_column_the_design_removed():
    metadata = _data()[2].copy()
    metadata["age_doubled"] = 2.0 * metadata["age"]
    contrasts = {"late_vs_early": "stage_late - stage_early", "ages": "age_doubled - age"}
    with pytest.warns(ContrastWarning, match="age_doubled"):
        fit = dp.fit_models(
            _data()[0],
            "~ stage + age + age_doubled",
            metadata,
            show_progress=False,
            contrasts=contrasts,
            on_invalid="skip",
        )
    assert list(fit.contrast_names) == ["late_vs_early"]


@pytest.mark.parametrize(
    "contrasts, fragment",
    [
        ({"c": "stage_late - stage_late"}, "zero"),
        ({"age": "stage_late - stage_early"}, "'age'"),
        ({"c": "stage_late * stage_early"}, "linear"),
        ({"c": "stage_late -"}, "stage_late -"),
        ({"c": {"stage_late": float("nan")}}, "finite"),
    ],
    ids=["every weight zero", "name of a coefficient", "not linear", "unreadable", "not finite"],
)
def test_skip_is_only_for_a_coefficient_the_model_lacks(contrasts, fragment):
    with pytest.raises(ValueError, match=fragment):
        _quietly(_call, contrasts, on_invalid="skip")


def test_skip_does_not_apply_to_a_data_frame():
    frame = _as_frame("fixed").drop(index="age")
    with pytest.raises(ValueError, match="'age'"):
        _quietly(_call, frame, on_invalid="skip")


@pytest.mark.parametrize("value", ["warn", "Skip", "", None, True], ids=repr)
def test_an_unknown_value_of_on_invalid_is_refused(value):
    with pytest.raises(ValueError, match="on_invalid"):
        _quietly(_call, CONTRASTS, on_invalid=value)


def test_on_invalid_is_checked_without_contrasts_too():
    with pytest.raises(ValueError, match="on_invalid"):
        _quietly(_call, None, on_invalid="warn")


@pytest.mark.parametrize("field", PER_COLUMN)
def test_on_invalid_changes_nothing_where_every_contrast_is_valid(field):
    fit = _quietly(_call, CONTRASTS, "one", on_invalid="skip")
    np.testing.assert_array_equal(getattr(fit, field), getattr(_stored("one", True), field))


def test_check_contrasts_returns_none_when_every_contrast_is_skipped():
    design = _quietly(dp.build_design, MODELS["fixed"], _data()[2])
    assert _quietly(check_contrasts, ALL_ABSENT, design, on_invalid="skip") is None


# =============================================================================
# 10. Kenward-Roger
# =============================================================================


def _small(model, contrasts, ddf):
    expression, _weights, metadata, genes = _data()
    return dp.fit_models(
        expression[:, :18],
        MODELS[model],
        metadata.iloc[:18],
        gene_names=genes,
        ddf=ddf,
        show_progress=False,
        contrasts=contrasts,
    )


@pytest.mark.parametrize("ddf", ["Kenward-Roger", "adaptive"])
def test_contrasts_with_kenward_roger_are_refused_for_now(monkeypatch, ddf):
    # adaptive chooses Kenward-Roger for fewer than 20 samples
    _no_fit_may_start(monkeypatch)
    with pytest.raises(NotImplementedError, match="Kenward-Roger"):
        _quietly(_small, "one", CONTRASTS, ddf)


def test_the_refusal_says_what_to_pass():
    with pytest.raises(NotImplementedError, match="Satterthwaite"):
        _quietly(_small, "one", CONTRASTS, "adaptive")


@pytest.mark.parametrize("ddf", ["Kenward-Roger", "adaptive"])
def test_kenward_roger_without_contrasts_is_as_it_was(ddf):
    fit = _quietly(_small, "one", None, ddf)
    assert list(fit.test_names) == COEFS


def test_adaptive_with_twenty_samples_or_more_fits_contrasts():
    expression, _weights, metadata, genes = _data()
    fit = _quietly(
        dp.fit_models,
        expression,
        MODELS["one"],
        metadata,
        gene_names=genes,
        ddf="adaptive",
        show_progress=False,
        contrasts=CONTRASTS,
    )
    np.testing.assert_array_equal(fit.coefficients, _stored("one", True).coefficients)


@pytest.mark.parametrize("ddf", ["Kenward-Roger", "adaptive"])
def test_a_fixed_effects_model_fits_contrasts_whatever_ddf_says(ddf):
    fit = _quietly(_small, "fixed", CONTRASTS, ddf)
    assert list(fit.test_names) == NAMES + COEFS


def test_skipping_every_contrast_leaves_kenward_roger_as_it_was():
    expression, _weights, metadata, genes = _data()
    fit = _quietly(
        dp.fit_models,
        expression[:, :18],
        MODELS["one"],
        metadata.iloc[:18],
        gene_names=genes,
        ddf="Kenward-Roger",
        show_progress=False,
        contrasts=ALL_ABSENT,
        on_invalid="skip",
    )
    assert fit.contrast_names is None


# =============================================================================
# 11. Model outputs and keep
# =============================================================================


@pytest.mark.parametrize("model", ["fixed", "one", "two"])
def test_fitted_values_do_not_depend_on_contrasts(model):
    np.testing.assert_array_equal(
        dp.fitted_values(_stored(model, True)), dp.fitted_values(_stored(model, False))
    )


@pytest.mark.parametrize("model", ["fixed", "one", "two"])
def test_residuals_do_not_depend_on_contrasts(model):
    expression = _data()[0]
    np.testing.assert_array_equal(
        dp.residuals(_stored(model, True), expression),
        dp.residuals(_stored(model, False), expression),
    )


@pytest.mark.parametrize("model", ["fixed", "one"])
def test_partial_residuals_do_not_depend_on_contrasts(model):
    expression = _data()[0]
    np.testing.assert_array_equal(
        dp.partial_residuals(_stored(model, True), expression, "stage"),
        dp.partial_residuals(_stored(model, False), expression, "stage"),
    )


@pytest.mark.parametrize("name", ["residuals", "fitted_values"])
@pytest.mark.parametrize("model", ["fixed", "one"])
def test_keep_stores_the_same_arrays_with_contrasts(model, name):
    with_contrasts = _fit(model, CONTRASTS, keep=[name])
    without = _fit(model, keep=[name])
    np.testing.assert_array_equal(getattr(with_contrasts, name), getattr(without, name))


# =============================================================================
# 12. The low-level functions
# =============================================================================


def _matrices(model="one"):
    expression, weights, metadata, _genes = _data()
    design = _quietly(dp.build_design, MODELS[model], metadata)
    L = _quietly(check_contrasts, CONTRASTS, design).to_numpy()
    X = np.array(design.X)
    Z = np.array(design.Z) if design.is_mixed else None
    blocks = list(design.block_sizes) if design.is_mixed else None
    return expression, weights, X, Z, blocks, L


@pytest.mark.parametrize("model", ["fixed", "one"])
def test_fit_gene_returns_the_contrasts_and_then_the_coefficients(model):
    expression, _weights, X, Z, blocks, L = _matrices(model)
    result = _quietly(
        fitting.fit_gene, expression[0], X, Z, blocks, reml=True, ddf="Satterthwaite", contrasts=L
    )
    assert result.coefficients.shape == (len(NAMES) + len(COEFS),)
    assert result.stdev_unscaled.shape == (len(NAMES) + len(COEFS),)
    np.testing.assert_allclose(
        result.coefficients[: len(NAMES)], L.T @ result.coefficients[len(NAMES) :], rtol=1e-12
    )
    assert result.cov_unscaled.shape == (len(COEFS), len(COEFS))


def test_fit_gene_has_degrees_of_freedom_for_every_column_of_a_mixed_model():
    expression, _weights, X, Z, blocks, L = _matrices("one")
    result = _quietly(
        fitting.fit_gene, expression[0], X, Z, blocks, reml=True, ddf="Satterthwaite", contrasts=L
    )
    assert np.shape(result.df_test) == (len(NAMES) + len(COEFS),)


@pytest.mark.parametrize(
    "model, field",
    [
        ("fixed", "coefficients"),
        ("fixed", "stdev_unscaled"),
        ("one", "coefficients"),
        ("one", "stdev_unscaled"),
        ("one", "df_test"),
    ],
)
def test_fit_gene_without_contrasts_is_the_coefficient_part(model, field):
    expression, _weights, X, Z, blocks, L = _matrices(model)
    settings = dict(reml=True, ddf="Satterthwaite")
    with_contrasts = _quietly(
        fitting.fit_gene, expression[0], X, Z, blocks, contrasts=L, **settings
    )
    without = _quietly(fitting.fit_gene, expression[0], X, Z, blocks, **settings)
    np.testing.assert_array_equal(
        getattr(with_contrasts, field)[len(NAMES) :], getattr(without, field)
    )


def test_fit_gene_leaves_the_degrees_of_freedom_of_a_fixed_effects_fit_to_the_fit_object():
    expression, _weights, X, _Z, _blocks, L = _matrices("fixed")
    result = _quietly(fitting.fit_gene, expression[0], X, None, None, contrasts=L)
    assert result.coefficients.shape == (len(NAMES) + len(COEFS),)
    assert result.df_test is None


@pytest.mark.parametrize("field", ["coefficients", "stdev_unscaled"])
@pytest.mark.parametrize("model", ["fixed", "one"])
def test_fit_genes_parallel_gives_the_rows_of_fit_models(model, field):
    expression, _weights, X, Z, blocks, L = _matrices(model)
    results = _quietly(
        fitting.fit_genes_parallel,
        expression[:5],
        X,
        Z,
        blocks,
        reml=True,
        n_jobs=1,
        verbose=False,
        ddf="Satterthwaite",
        contrasts=L,
    )
    stacked = np.vstack([getattr(result, field) for result in results])
    np.testing.assert_array_equal(stacked, getattr(_stored(model, True), field)[:5])


def test_one_contrast_may_be_given_as_a_vector():
    expression, _weights, X, _Z, _blocks, L = _matrices("fixed")
    as_vector = _quietly(fitting.fit_gene, expression[0], X, None, None, contrasts=L[:, 0])
    as_column = _quietly(fitting.fit_gene, expression[0], X, None, None, contrasts=L[:, :1])
    assert as_vector.coefficients.shape == (1 + len(COEFS),)
    np.testing.assert_array_equal(as_vector.coefficients, as_column.coefficients)


@pytest.mark.parametrize("function", ["fit_gene", "fit_genes_parallel"])
@pytest.mark.parametrize("shape", [(3, 2), (5, 1), (2, 4, 1)], ids=str)
def test_contrasts_of_the_wrong_shape_are_refused(function, shape):
    expression, _weights, X, _Z, _blocks, _L = _matrices("fixed")
    with pytest.raises(ValueError, match="contrasts"):
        if function == "fit_gene":
            fitting.fit_gene(expression[0], X, None, None, contrasts=np.ones(shape))
        else:
            fitting.fit_genes_parallel(
                expression[:2], X, None, None, n_jobs=1, verbose=False, contrasts=np.ones(shape)
            )


@pytest.mark.parametrize("function", ["fit_gene", "fit_genes_parallel"])
def test_the_low_level_functions_refuse_contrasts_with_kenward_roger(function):
    expression, _weights, X, Z, blocks, L = _matrices("one")
    with pytest.raises(NotImplementedError, match="Kenward-Roger"):
        if function == "fit_gene":
            fitting.fit_gene(expression[0], X, Z, blocks, ddf="Kenward-Roger", contrasts=L)
        else:
            fitting.fit_genes_parallel(
                expression[:2],
                X,
                Z,
                blocks,
                n_jobs=1,
                verbose=False,
                ddf="Kenward-Roger",
                contrasts=L,
            )


def _satterthwaite(hypotheses=None, gene=0):
    expression, _weights, X, Z, blocks, _L = _matrices("one")
    fit = _stored("one", False)
    return _quietly(
        fitting.compute_satterthwaite_df_from_matrices,
        expression[gene],
        X,
        Z,
        np.ones(36),
        blocks,
        np.array([fit.theta["donor"][gene]]),
        fit.sigma[gene],
        reml=True,
        hypotheses=hypotheses,
    )


def test_satterthwaite_has_a_value_for_each_row_of_hypotheses():
    L = _matrices("one")[5]
    assert _satterthwaite(L.T).shape == (len(NAMES),)


def test_satterthwaite_unit_rows_are_the_values_of_the_coefficients():
    np.testing.assert_array_equal(_satterthwaite(np.eye(len(COEFS))), _satterthwaite())


def test_satterthwaite_takes_one_row_as_a_vector():
    L = _matrices("one")[5]
    np.testing.assert_array_equal(_satterthwaite(L[:, 0]), _satterthwaite(L.T)[:1])


def test_satterthwaite_does_not_depend_on_the_sign_of_a_row():
    L = _matrices("one")[5]
    np.testing.assert_array_equal(_satterthwaite(-L.T), _satterthwaite(L.T))


def test_satterthwaite_refuses_rows_of_the_wrong_width():
    with pytest.raises(ValueError, match="hypotheses"):
        _satterthwaite(np.ones((2, len(COEFS) + 1)))


# =============================================================================
# 13. A cross-product that cannot be factorised
# =============================================================================


def _design_with_a_column_of_zeros():
    rng = np.random.default_rng(11)
    X = np.column_stack([np.ones(24), rng.normal(size=24), np.zeros(24)])
    return X, rng.normal(size=24), rng.uniform(0.5, 2.5, size=24)


PSEUDO_CONTRASTS = np.array([[0.0, 1.0, 0.0], [1.0, -2.0, 0.0], [0.5, 0.5, 3.0]]).T


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_a_fixed_effects_contrast_then_comes_from_the_pseudoinverse(weighted):
    X, y, w = _design_with_a_column_of_zeros()
    weights = w if weighted else np.ones(24)
    result = _quietly(fitting.fit_lm, y=y, X=X, weights=weights, contrasts=PSEUDO_CONTRASTS)
    assert np.all(np.isnan(result.cov_unscaled))
    pseudoinverse = np.linalg.pinv(X.T @ (X * weights[:, None]))
    expected = np.sqrt(
        np.maximum(np.einsum("ik,ij,jk->k", PSEUDO_CONTRASTS, pseudoinverse, PSEUDO_CONTRASTS), 0.0)
    )
    np.testing.assert_allclose(result.contrast_stdev_unscaled, expected, rtol=1e-10, atol=1e-14)


def test_under_the_pseudoinverse_one_weight_of_one_still_repeats_the_coefficient():
    X, y, _w = _design_with_a_column_of_zeros()
    result = _quietly(fitting.fit_lm, y=y, X=X, contrasts=np.eye(3))
    np.testing.assert_array_equal(result.contrast_stdev_unscaled, result.stdev_unscaled)
    np.testing.assert_array_equal(result.contrast_estimate, result.beta)


def test_fit_gene_carries_the_pseudoinverse_values():
    X, y, _w = _design_with_a_column_of_zeros()
    result = _quietly(fitting.fit_gene, y, X, None, None, contrasts=PSEUDO_CONTRASTS)
    assert result.stdev_unscaled.shape == (6,)
    assert np.all(np.isfinite(result.stdev_unscaled))
    assert np.all(np.isnan(result.cov_unscaled))


def test_a_mixed_model_contrast_then_comes_from_the_pseudoinverse():
    cross_product = np.diag([2.0, 1.0, 0.0])
    no_matrix = np.full((3, 3), np.nan)
    stdev = fitting._contrast_stdev_unscaled(PSEUDO_CONTRASTS, no_matrix, cross_product)
    pseudoinverse = np.diag([0.5, 1.0, 0.0])
    expected = np.sqrt(np.einsum("ik,ij,jk->k", PSEUDO_CONTRASTS, pseudoinverse, PSEUDO_CONTRASTS))
    np.testing.assert_allclose(stdev, expected, rtol=1e-12)


def test_with_a_matrix_the_contrast_comes_from_the_matrix():
    rng = np.random.default_rng(11)
    half = rng.normal(size=(8, 3))
    cross_product = half.T @ half
    covariance = np.linalg.inv(cross_product)
    stdev = fitting._contrast_stdev_unscaled(PSEUDO_CONTRASTS, covariance, cross_product)
    expected = np.sqrt(np.einsum("ik,ij,jk->k", PSEUDO_CONTRASTS, covariance, PSEUDO_CONTRASTS))
    np.testing.assert_array_equal(stdev, expected)


def test_a_quadratic_form_below_zero_is_taken_as_zero():
    covariance = np.array([[1.0, 1.0 + 1e-12], [1.0 + 1e-12, 1.0]])
    stdev = fitting._contrast_stdev_unscaled(np.array([[1.0], [-1.0]]), covariance, covariance)
    assert stdev[0] == 0.0
