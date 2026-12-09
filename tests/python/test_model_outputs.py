"""
Fitted values, residuals and partial residuals of a fit.

Three functions of a fit object, each returning an array with one row for
each feature and one column for each sample, on the scale of the response and
not weighted:

    dp.fitted_values(fit, random_effects=True)
    dp.residuals(fit, response, random_effects=False)
    dp.partial_residuals(fit, response, term, random_effects=False, intercept=False)

random_effects says whether the returned array contains the member effects of
the random effects. With X beta the fixed part and Z b the member effects:

    fitted_values      X beta + Z b      or, with False,  X beta
    residuals          y - X beta - Z b  or, with True,   y - X beta
    partial_residuals  the residual, plus what the named term contributes,
                       plus the intercept with intercept=True

Reference script  tests/R/generate_member_effects_refs.R
Reference files   tests/data/lme4_reference/member_effects_*.csv
Environment       envs/r_reference_0_2_0.yml (lme4 2.0-6); the version is
                  checked by tests/python/test_member_effects.py

The rules tested here:

    1. Against lme4, with the optimiser left out: a fit object holding R's own
       coefficients and member effects gives R's fitted values, their fixed
       part and R's residuals, in four configurations.
    2. A fit against R's fit directly, for the two configurations with one
       random intercept. This one depends on where each optimiser stops.
    3. On a fit of dreampy's own, each function equals the same quantity
       computed here from the design matrix, the coefficients and the member
       effects, with the member of each sample found from the metadata.
    4. Fitted values and residuals add up to the response.
    5. Partial residuals for a numeric term, for a categorical term of several
       columns and for a grouping variable. intercept=True adds the intercept,
       whatever kind of term is named.
    6. What is refused: a term the fitted model does not have, the intercept
       as the term, intercept=True without an intercept, a grouping variable
       as the term with random_effects=True, a response that does not match
       the fit or has a value that is not finite, and a fit that does not
       hold what the calculation needs.
    7. A feature with no usable fit has NaN, and the others are as they are
       without it.
    8. A model without a random effect: random_effects is accepted and changes
       nothing.
    9. Nothing is stored on the fit, and the result is not a view of it.

The batch labels are numbers stored as text, "1", "2", "9" and "10", which
sort as text; the member of each sample is found by label.

Not covered here: storing the outputs on the fit (keep); a fit with
contrasts; a response given as a data frame; prediction for new samples; weighted or standardised residuals.
"""

import dataclasses
import functools
import warnings
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy import fitting
from dreampy.de_types import FeatureFit, FitStatus, create_de_fit_from_results
from dreampy.design import build_design

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "lme4_reference"

N_GENES = 40
N_SAMPLES = 36
MARKED = 7  # the feature whose fit is interfered with

FORMULAS = {
    "one": "~ condition + x + (1|donor)",
    "two": "~ condition + x + (1|donor) + (1|batch)",
}
GROUPINGS = {"one": ["donor"], "two": ["donor", "batch"]}
CONFIGURATIONS = ["one_unweighted", "one_weighted", "two_unweighted", "two_weighted"]

# Models of this file's own, on the reference data.
FIXED_ONLY = "~ condition + x + batch"
FACTOR_AND_DONOR = "~ condition + x + batch + (1|donor)"
NO_INTERCEPT = "~ 0 + condition + x + (1|donor)"
NO_INTERCEPT_FIXED_ONLY = "~ 0 + condition + x"
WITH_A_CONSTANT = "~ condition + x + site + (1|donor)"

# R's name for each coefficient of the reference models, by dreampy's.
R_COEFFICIENT = {
    "(Intercept)": "coef_(Intercept)",
    "condition_b": "coef_conditionb",
    "x": "coef_x",
}

# R's values put on a fit object, against R.
AT_THE_SAME_POINT = 1e-10
# A function against the same quantity computed here from the same fit.
BY_HAND = 1e-10
# A fit against R's fit, where each optimiser stops where it stops.
BETWEEN_FITS = 1e-4


# -----------------------------------------------------------------------------
# The reference
# -----------------------------------------------------------------------------


def _require(path):
    if not path.exists():
        pytest.fail(
            f"Reference file {path} is missing. It is written by "
            "tests/R/generate_member_effects_refs.R."
        )
    return path


@functools.cache
def _reference():
    expression = pd.read_csv(_require(REFERENCE_DIR / "member_effects_expression.csv"), index_col=0)
    weights = pd.read_csv(_require(REFERENCE_DIR / "member_effects_weights.csv"), index_col=0)
    metadata = pd.read_csv(
        _require(REFERENCE_DIR / "member_effects_metadata.csv"),
        index_col=0,
        dtype={"donor": str, "batch": str, "condition": str},
    )
    fits = pd.read_csv(_require(REFERENCE_DIR / "member_effects_fit.csv"))
    effects = pd.read_csv(
        _require(REFERENCE_DIR / "member_effects_ranef.csv"), dtype={"member": str}
    )
    fitted = pd.read_csv(_require(REFERENCE_DIR / "member_effects_fitted.csv"))
    return {
        "expression": expression,
        "weights": weights,
        "metadata": metadata,
        "fits": fits.set_index(["configuration", "gene"]),
        "effects": effects.set_index(["configuration", "grouping", "gene", "member"])["effect"],
        "fitted": fitted.set_index(["configuration", "gene", "sample"]),
    }


def _genes():
    return np.array(_reference()["expression"].index)


def _samples():
    return np.array(_reference()["expression"].columns)


def _response():
    """Features by samples."""
    return _reference()["expression"].to_numpy()


def _metadata():
    return _reference()["metadata"]


def _metadata_with_a_constant():
    return _metadata().assign(site="only_one")


def _r_values(configuration, column):
    """One column of R's per-sample output, features by samples."""
    table = _reference()["fitted"].loc[configuration, column].unstack("sample")
    return table.loc[_genes(), _samples()].to_numpy()


def _weights_given(configuration):
    is_weighted = configuration.endswith("_weighted")
    return _reference()["weights"].to_numpy() if is_weighted else None


# -----------------------------------------------------------------------------
# Fits
# -----------------------------------------------------------------------------


def _fit_models(formula, weights=None, metadata=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting.fit_models(
            _response(),
            formula,
            _metadata() if metadata is None else metadata,
            weights=weights,
            gene_names=_genes(),
            n_jobs=1,
            show_progress=False,
        )


@functools.cache
def _reference_fit(configuration):
    """dreampy's own fit of one configuration of the reference."""
    return _fit_models(FORMULAS[configuration.split("_")[0]], _weights_given(configuration))


@functools.cache
def _fit(formula):
    """dreampy's own fit of one of this file's models, without weights."""
    metadata = _metadata_with_a_constant() if formula == WITH_A_CONSTANT else None
    return _fit_models(formula, metadata=metadata)


@functools.cache
def _fit_holding_r_estimates(configuration):
    """
    A fit object that holds R's coefficients and R's member effects.

    Nothing is fitted. What the three functions make of it can be compared
    with lme4 without either optimiser taking part.
    """
    reference = _reference()
    kind = configuration.split("_")[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = build_design(FORMULAS[kind], reference["metadata"])
    coef_names = list(design.coef_names)
    levels = {name: np.array(design.grouping_levels[name]).astype(str) for name in GROUPINGS[kind]}
    results = []
    for gene in _genes():
        row = reference["fits"].loc[(configuration, gene)]
        results.append(
            FeatureFit(
                coefficients=np.array([row[R_COEFFICIENT[name]] for name in coef_names]),
                stdev_unscaled=np.ones(len(coef_names)),
                sigma=float(row["sigma"]),
                df_resid=float(N_SAMPLES - len(coef_names)),
                converged=True,
                theta={name: float(row[f"theta_{name}"]) for name in levels},
                sigma_u={name: float(row[f"sd_{name}"]) for name in levels},
                random_effects={
                    name: np.array(
                        [
                            reference["effects"][(configuration, name, gene, member)]
                            for member in members
                        ]
                    )
                    for name, members in levels.items()
                },
            )
        )
    return create_de_fit_from_results(
        results,
        _genes(),
        _samples(),
        FORMULAS[kind],
        np.array(design.X),
        coef_names,
        method="lmm",
        reml=True,
        design=design,
    )


def _results_without_a_design(mixed):
    """A fit object built by hand, as tests and other callers build one: no design."""
    p = 2
    X = np.column_stack([np.ones(N_SAMPLES), np.arange(N_SAMPLES, dtype=float)])
    results = [
        FeatureFit(
            coefficients=np.array([1.0 + feature, 0.5]),
            stdev_unscaled=np.ones(p),
            sigma=1.0,
            df_resid=float(N_SAMPLES - p),
            converged=True,
            theta={"donor": 0.5} if mixed else None,
            sigma_u={"donor": 0.5} if mixed else None,
            random_effects={"donor": np.linspace(-1.0, 1.0, 12)} if mixed else None,
        )
        for feature in range(N_GENES)
    ]
    return create_de_fit_from_results(
        results,
        _genes(),
        _samples(),
        "~ x + (1|donor)" if mixed else "~ x",
        X,
        ["(Intercept)", "x"],
        method="lmm" if mixed else "lm",
    )


# -----------------------------------------------------------------------------
# The same quantities, computed here
# -----------------------------------------------------------------------------


def _fixed_part(fit):
    """X beta, features by samples."""
    return fit.model_coefficients @ np.asarray(fit.design_matrix).T


def _member_part(fit, grouping, metadata=None):
    """
    Z b for one grouping variable, features by samples. The member of each
    sample is found from the metadata by its label, not from the fit's index.
    """
    metadata = _metadata() if metadata is None else metadata
    levels = [str(level) for level in fit.random_effect_levels[grouping]]
    position = [levels.index(str(label)) for label in metadata[grouping]]
    return fit.random_effects[grouping][:, position]


def _all_member_parts(fit, metadata=None):
    total = np.zeros((N_GENES, N_SAMPLES))
    for grouping in fit.random_effects or {}:
        total = total + _member_part(fit, grouping, metadata)
    return total


def _full_residual(fit, metadata=None):
    """y - X beta - Z b."""
    return _response() - _fixed_part(fit) - _all_member_parts(fit, metadata)


def _columns_of(fit, term):
    return [i for i, owner in enumerate(fit.col_to_term) if owner == term]


def _term_part(fit, term):
    """What a fixed term contributes: its columns times their coefficients, summed."""
    columns = _columns_of(fit, term)
    return fit.model_coefficients[:, columns] @ np.asarray(fit.design_matrix)[:, columns].T


def _intercept(fit):
    """Features by one."""
    return fit.model_coefficients[:, [list(fit.coef_names).index("(Intercept)")]]


def _close(found, expected, tolerance=BY_HAND):
    np.testing.assert_allclose(found, expected, rtol=0, atol=tolerance)


# -----------------------------------------------------------------------------
# Stand-ins
# -----------------------------------------------------------------------------


def _interfere(monkeypatch, change):
    """fit_lmm fits the marked feature, and `change` is then applied to its result."""
    real = fitting.fit_lmm
    marked = _response()[MARKED]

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
    raise RuntimeError("stand-in")


NO_USABLE_FIT = {
    "not_converged": (_not_converged, FitStatus.FAILED),
    "too_few_residual_df": (_too_few_residual_df, FitStatus.LOW_DF),
    "error": (_raise, FitStatus.FAILED),
}


def _as_anndata(feature_names=None, sample_names=None, response=None):
    """The response as an AnnData: samples by features."""
    response = _response() if response is None else response
    return anndata.AnnData(
        X=response.T.copy(),
        obs=pd.DataFrame(index=_samples() if sample_names is None else sample_names),
        var=pd.DataFrame(index=_genes() if feature_names is None else feature_names),
    )


# -----------------------------------------------------------------------------
# The models of this file are what the tests below take them to be
# -----------------------------------------------------------------------------


def test_reference_has_fitted_values_for_every_configuration():
    table = _reference()["fitted"]
    assert len(table) == len(CONFIGURATIONS) * N_GENES * N_SAMPLES


def test_reference_residual_is_response_minus_fitted():
    """R's residuals are on the scale of the response and not weighted."""
    for configuration in CONFIGURATIONS:
        _close(
            _r_values(configuration, "residual"),
            _response() - _r_values(configuration, "fitted"),
            1e-12,
        )


def test_factor_model_has_a_term_of_several_columns():
    assert len(_columns_of(_fit(FACTOR_AND_DONOR), "batch")) == 3


def test_factor_model_has_samples_at_the_reference_level():
    fit = _fit(FACTOR_AND_DONOR)
    columns = np.asarray(fit.design_matrix)[:, _columns_of(fit, "batch")]
    at_reference = np.all(columns == 0, axis=1)
    assert 0 < at_reference.sum() < N_SAMPLES


def test_model_without_an_intercept_has_none():
    assert "(Intercept)" not in list(_fit(NO_INTERCEPT).coef_names)


def test_model_with_a_constant_has_a_message_about_it():
    fit = _fit(WITH_A_CONSTANT)
    assert "site" not in fit.col_to_term
    assert any("site" in message for message in fit.design_messages)


def test_some_member_effect_is_not_zero():
    """The comparisons with and without member effects are not of equal arrays."""
    assert np.max(np.abs(_all_member_parts(_reference_fit("two_weighted")))) > 0.1


# -----------------------------------------------------------------------------
# 1. Against lme4, with the optimiser left out
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_fitted_values_of_r_estimates_are_r_fitted_values(configuration):
    fit = _fit_holding_r_estimates(configuration)
    _close(dp.fitted_values(fit), _r_values(configuration, "fitted"), AT_THE_SAME_POINT)


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_fixed_part_of_r_estimates_is_r_fixed_part(configuration):
    fit = _fit_holding_r_estimates(configuration)
    _close(
        dp.fitted_values(fit, random_effects=False),
        _r_values(configuration, "fitted_fixed"),
        AT_THE_SAME_POINT,
    )


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_residuals_of_r_estimates_are_r_residuals(configuration):
    fit = _fit_holding_r_estimates(configuration)
    _close(
        dp.residuals(fit, _response()),
        _r_values(configuration, "residual"),
        AT_THE_SAME_POINT,
    )


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_residuals_with_member_effects_of_r_estimates_are_response_minus_r_fixed_part(
    configuration,
):
    fit = _fit_holding_r_estimates(configuration)
    _close(
        dp.residuals(fit, _response(), random_effects=True),
        _response() - _r_values(configuration, "fitted_fixed"),
        AT_THE_SAME_POINT,
    )


@pytest.mark.parametrize("grouping", ["donor", "batch"])
def test_partial_residuals_of_r_estimates_for_a_grouping_variable(grouping):
    """
    R's residual plus R's member effects of one grouping variable. With two
    random intercepts, R's fitted values less their fixed part are the member
    effects of both, so those of the other are taken off that.
    """
    configuration = "two_weighted"
    fit = _fit_holding_r_estimates(configuration)
    other = "batch" if grouping == "donor" else "donor"
    both = _r_values(configuration, "fitted") - _r_values(configuration, "fitted_fixed")
    expected = _r_values(configuration, "residual") + both - _member_part(fit, other)
    _close(dp.partial_residuals(fit, _response(), grouping), expected, AT_THE_SAME_POINT)


def test_grouping_variable_with_a_variance_ratio_of_zero_adds_nothing():
    """R has donor at exactly zero for some genes: the plain residual for those."""
    configuration = "one_unweighted"
    fit = _fit_holding_r_estimates(configuration)
    at_zero = np.asarray(fit.theta["donor"]) == 0
    assert at_zero.sum() >= 3
    found = dp.partial_residuals(fit, _response(), "donor")
    np.testing.assert_array_equal(found[at_zero], dp.residuals(fit, _response())[at_zero])


# -----------------------------------------------------------------------------
# 2. A fit against R's fit
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("configuration", ["one_unweighted", "one_weighted"])
def test_fitted_values_agree_with_r_fit_for_one_random_intercept(configuration):
    _close(
        dp.fitted_values(_reference_fit(configuration)),
        _r_values(configuration, "fitted"),
        BETWEEN_FITS,
    )


@pytest.mark.parametrize("configuration", ["one_unweighted", "one_weighted"])
def test_residuals_agree_with_r_fit_for_one_random_intercept(configuration):
    _close(
        dp.residuals(_reference_fit(configuration), _response()),
        _r_values(configuration, "residual"),
        BETWEEN_FITS,
    )


# -----------------------------------------------------------------------------
# 3. Fitted values and residuals of dreampy's own fits
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_fitted_values_are_fixed_part_plus_member_effects(configuration):
    fit = _reference_fit(configuration)
    _close(dp.fitted_values(fit), _fixed_part(fit) + _all_member_parts(fit))


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_fitted_values_include_member_effects_unless_told_otherwise(configuration):
    fit = _reference_fit(configuration)
    np.testing.assert_array_equal(dp.fitted_values(fit), dp.fitted_values(fit, random_effects=True))


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_fitted_values_without_member_effects_are_the_fixed_part(configuration):
    fit = _reference_fit(configuration)
    _close(dp.fitted_values(fit, random_effects=False), _fixed_part(fit))


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_residuals_are_response_minus_fixed_part_and_member_effects(configuration):
    fit = _reference_fit(configuration)
    _close(dp.residuals(fit, _response()), _full_residual(fit))


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_residuals_leave_member_effects_out_unless_told_otherwise(configuration):
    fit = _reference_fit(configuration)
    np.testing.assert_array_equal(
        dp.residuals(fit, _response()), dp.residuals(fit, _response(), random_effects=False)
    )


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_residuals_with_member_effects_are_response_minus_fixed_part(configuration):
    fit = _reference_fit(configuration)
    _close(dp.residuals(fit, _response(), random_effects=True), _response() - _fixed_part(fit))


def test_each_sample_gets_the_effect_of_its_own_batch():
    """Labels "1", "2", "9", "10": by label, sample by sample, for one feature."""
    fit = _reference_fit("two_unweighted")
    with_batch = dp.fitted_values(fit) - _fixed_part(fit) - _member_part(fit, "donor")
    levels = [str(level) for level in fit.random_effect_levels["batch"]]
    for sample, label in enumerate(_metadata()["batch"]):
        expected = fit.random_effects["batch"][3, levels.index(str(label))]
        assert with_batch[3, sample] == pytest.approx(expected, abs=BY_HAND)


def test_weights_are_not_applied_to_the_residuals():
    """A weighted fit's residuals are still response minus fitted values."""
    fit = _reference_fit("two_weighted")
    _close(dp.residuals(fit, _response()), _response() - dp.fitted_values(fit))


# -----------------------------------------------------------------------------
# 4. Fitted values and residuals add up to the response
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_fitted_values_plus_residuals_are_the_response(configuration):
    fit = _reference_fit(configuration)
    _close(dp.fitted_values(fit) + dp.residuals(fit, _response()), _response())


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_fixed_part_plus_residuals_with_member_effects_are_the_response(configuration):
    fit = _reference_fit(configuration)
    total = dp.fitted_values(fit, random_effects=False) + dp.residuals(
        fit, _response(), random_effects=True
    )
    _close(total, _response())


# -----------------------------------------------------------------------------
# The form of the result, and of the response
# -----------------------------------------------------------------------------


def _each_output(fit):
    return {
        "fitted_values": dp.fitted_values(fit),
        "residuals": dp.residuals(fit, _response()),
        "partial_residuals": dp.partial_residuals(fit, _response(), "x"),
    }


@pytest.mark.parametrize("output", ["fitted_values", "residuals", "partial_residuals"])
def test_one_row_for_each_feature_and_one_column_for_each_sample(output):
    assert _each_output(_reference_fit("two_weighted"))[output].shape == (N_GENES, N_SAMPLES)


@pytest.mark.parametrize("output", ["fitted_values", "residuals", "partial_residuals"])
def test_result_is_an_array_of_floats(output):
    found = _each_output(_reference_fit("two_weighted"))[output]
    assert isinstance(found, np.ndarray)
    assert found.dtype == np.float64


@pytest.mark.parametrize("output", ["fitted_values", "residuals", "partial_residuals"])
def test_no_value_is_missing_when_every_feature_is_fitted(output):
    assert np.all(np.isfinite(_each_output(_reference_fit("two_weighted"))[output]))


def test_residuals_from_an_anndata_are_those_from_an_array():
    fit = _reference_fit("two_weighted")
    np.testing.assert_array_equal(dp.residuals(fit, _as_anndata()), dp.residuals(fit, _response()))


def test_partial_residuals_from_an_anndata_are_those_from_an_array():
    fit = _reference_fit("two_weighted")
    np.testing.assert_array_equal(
        dp.partial_residuals(fit, _as_anndata(), "x"),
        dp.partial_residuals(fit, _response(), "x"),
    )


# -----------------------------------------------------------------------------
# 5. Partial residuals
# -----------------------------------------------------------------------------


def test_partial_residuals_for_a_numeric_term():
    fit = _fit(FACTOR_AND_DONOR)
    expected = _full_residual(fit) + _term_part(fit, "x")
    _close(dp.partial_residuals(fit, _response(), "x"), expected)


def test_partial_residuals_for_a_numeric_term_are_residual_plus_slope_times_value():
    """The same, written out for the one column of a numeric term."""
    fit = _fit(FACTOR_AND_DONOR)
    slope = fit.model_coefficients[:, [list(fit.coef_names).index("x")]]
    expected = _full_residual(fit) + slope * _metadata()["x"].to_numpy()[None, :]
    _close(dp.partial_residuals(fit, _response(), "x"), expected)


def test_partial_residuals_for_a_categorical_term_sum_its_columns():
    fit = _fit(FACTOR_AND_DONOR)
    expected = _full_residual(fit) + _term_part(fit, "batch")
    _close(dp.partial_residuals(fit, _response(), "batch"), expected)


def test_categorical_term_adds_nothing_at_its_reference_level():
    fit = _fit(FACTOR_AND_DONOR)
    columns = np.asarray(fit.design_matrix)[:, _columns_of(fit, "batch")]
    at_reference = np.all(columns == 0, axis=1)
    found = dp.partial_residuals(fit, _response(), "batch")
    _close(found[:, at_reference], _full_residual(fit)[:, at_reference])


def test_categorical_term_adds_something_away_from_its_reference_level():
    fit = _fit(FACTOR_AND_DONOR)
    columns = np.asarray(fit.design_matrix)[:, _columns_of(fit, "batch")]
    away = ~np.all(columns == 0, axis=1)
    difference = dp.partial_residuals(fit, _response(), "batch") - _full_residual(fit)
    assert np.max(np.abs(difference[:, away])) > 1e-3


def test_partial_residuals_for_a_term_of_one_dummy_column():
    fit = _fit(FACTOR_AND_DONOR)
    expected = _full_residual(fit) + _term_part(fit, "condition")
    _close(dp.partial_residuals(fit, _response(), "condition"), expected)


@pytest.mark.parametrize("grouping", ["donor", "batch"])
def test_partial_residuals_for_a_grouping_variable_add_its_member_effects(grouping):
    """The other grouping variable's member effects stay out."""
    fit = _reference_fit("two_weighted")
    expected = _full_residual(fit) + _member_part(fit, grouping)
    _close(dp.partial_residuals(fit, _response(), grouping), expected)


def test_partial_residuals_for_the_only_grouping_variable():
    fit = _reference_fit("one_weighted")
    expected = _response() - _fixed_part(fit)
    _close(dp.partial_residuals(fit, _response(), "donor"), expected)


@pytest.mark.parametrize("term", ["x", "condition"])
def test_partial_residuals_leave_member_effects_out_unless_told_otherwise(term):
    fit = _reference_fit("two_weighted")
    np.testing.assert_array_equal(
        dp.partial_residuals(fit, _response(), term),
        dp.partial_residuals(fit, _response(), term, random_effects=False),
    )


@pytest.mark.parametrize("term", ["x", "condition"])
def test_partial_residuals_for_a_fixed_term_with_member_effects_left_in(term):
    fit = _reference_fit("two_weighted")
    expected = _response() - _fixed_part(fit) + _term_part(fit, term)
    _close(dp.partial_residuals(fit, _response(), term, random_effects=True), expected)


# intercept=True


def test_intercept_with_a_numeric_term():
    fit = _fit(FACTOR_AND_DONOR)
    expected = _full_residual(fit) + _term_part(fit, "x") + _intercept(fit)
    _close(dp.partial_residuals(fit, _response(), "x", intercept=True), expected)


def test_intercept_with_a_categorical_term():
    fit = _fit(FACTOR_AND_DONOR)
    expected = _full_residual(fit) + _term_part(fit, "batch") + _intercept(fit)
    _close(dp.partial_residuals(fit, _response(), "batch", intercept=True), expected)


def test_intercept_alone_at_the_reference_level_of_a_categorical_term():
    fit = _fit(FACTOR_AND_DONOR)
    columns = np.asarray(fit.design_matrix)[:, _columns_of(fit, "batch")]
    at_reference = np.all(columns == 0, axis=1)
    found = dp.partial_residuals(fit, _response(), "batch", intercept=True)
    expected = _full_residual(fit) + _intercept(fit)
    _close(found[:, at_reference], expected[:, at_reference])


@pytest.mark.parametrize("grouping", ["donor", "batch"])
def test_intercept_with_a_grouping_variable(grouping):
    """The intercept is added to the member effects; the other grouping stays out."""
    fit = _reference_fit("two_weighted")
    expected = _full_residual(fit) + _member_part(fit, grouping) + _intercept(fit)
    _close(dp.partial_residuals(fit, _response(), grouping, intercept=True), expected)


@pytest.mark.parametrize(
    ("formula", "term"),
    [
        (FACTOR_AND_DONOR, "x"),
        (FACTOR_AND_DONOR, "batch"),
        (FACTOR_AND_DONOR, "donor"),
        (FIXED_ONLY, "x"),
    ],
)
def test_intercept_adds_the_intercept_to_every_sample(formula, term):
    fit = _fit(formula)
    with_it = dp.partial_residuals(fit, _response(), term, intercept=True)
    without = dp.partial_residuals(fit, _response(), term)
    _close(with_it - without, np.broadcast_to(_intercept(fit), (N_GENES, N_SAMPLES)))


def test_intercept_is_left_out_unless_asked_for():
    fit = _fit(FACTOR_AND_DONOR)
    np.testing.assert_array_equal(
        dp.partial_residuals(fit, _response(), "x"),
        dp.partial_residuals(fit, _response(), "x", intercept=False),
    )


def test_intercept_and_member_effects_together_for_a_fixed_term():
    fit = _fit(FACTOR_AND_DONOR)
    expected = _response() - _fixed_part(fit) + _term_part(fit, "x") + _intercept(fit)
    found = dp.partial_residuals(fit, _response(), "x", random_effects=True, intercept=True)
    _close(found, expected)


# A model without an intercept


def test_partial_residuals_for_a_factor_that_stands_in_for_the_intercept():
    """Without an intercept the factor has a column for every level, and all are summed."""
    fit = _fit(NO_INTERCEPT)
    assert len(_columns_of(fit, "condition")) == 2
    expected = _full_residual(fit) + _term_part(fit, "condition")
    _close(dp.partial_residuals(fit, _response(), "condition"), expected)


# -----------------------------------------------------------------------------
# 6. What is refused
# -----------------------------------------------------------------------------


def _message_for_a_missing_term(fit, term, response=None):
    with pytest.raises(ValueError) as caught:
        dp.partial_residuals(fit, _response() if response is None else response, term)
    return str(caught.value)


def test_term_that_is_not_in_the_model_is_refused():
    with pytest.raises(ValueError, match="not_a_term"):
        dp.partial_residuals(_reference_fit("two_weighted"), _response(), "not_a_term")


@pytest.mark.parametrize("present", ["condition", "x", "donor", "batch"])
def test_refusal_of_a_missing_term_lists_the_terms_of_the_model(present):
    message = _message_for_a_missing_term(_reference_fit("two_weighted"), "not_a_term")
    assert present in message


def test_term_that_cleaning_removed_is_refused():
    with pytest.raises(ValueError, match="site"):
        dp.partial_residuals(_fit(WITH_A_CONSTANT), _response(), "site")


def test_refusal_of_a_removed_term_quotes_the_messages_of_the_design():
    fit = _fit(WITH_A_CONSTANT)
    message = _message_for_a_missing_term(fit, "site")
    assert len(fit.design_messages) >= 1
    for design_message in fit.design_messages:
        assert design_message in message


def test_grouping_variable_on_a_model_without_random_effects_is_refused():
    with pytest.raises(ValueError, match="donor"):
        dp.partial_residuals(_fit(FIXED_ONLY), _response(), "donor")


def test_coefficient_name_is_not_a_term():
    """A term is named by its variable: "batch", not the name of one of its columns."""
    fit = _fit(FACTOR_AND_DONOR)
    column_name = list(fit.coef_names)[_columns_of(fit, "batch")[0]]
    assert column_name != "batch"
    with pytest.raises(ValueError, match="not in the fitted model"):
        dp.partial_residuals(fit, _response(), column_name)


def test_intercept_as_the_term_is_refused():
    with pytest.raises(ValueError, match="intercept=True"):
        dp.partial_residuals(_fit(FACTOR_AND_DONOR), _response(), "(Intercept)")


@pytest.mark.parametrize("term", ["x", "condition", "donor"])
def test_intercept_on_a_model_without_one_is_refused(term):
    """A numeric term, a categorical term and a grouping variable alike."""
    with pytest.raises(ValueError, match="no intercept"):
        dp.partial_residuals(_fit(NO_INTERCEPT), _response(), term, intercept=True)


def test_intercept_on_a_fixed_effects_model_without_one_is_refused():
    with pytest.raises(ValueError, match="no intercept"):
        dp.partial_residuals(_fit(NO_INTERCEPT_FIXED_ONLY), _response(), "x", intercept=True)


@pytest.mark.parametrize("grouping", ["donor", "batch"])
def test_grouping_variable_with_member_effects_left_in_is_refused(grouping):
    with pytest.raises(ValueError, match="random_effects=True"):
        dp.partial_residuals(
            _reference_fit("two_weighted"), _response(), grouping, random_effects=True
        )


def test_refusal_of_a_grouping_variable_points_to_residuals():
    with pytest.raises(ValueError, match=r"residuals\("):
        dp.partial_residuals(
            _reference_fit("one_weighted"), _response(), "donor", random_effects=True
        )


def test_grouping_variable_with_member_effects_left_in_is_refused_with_intercept_too():
    with pytest.raises(ValueError, match="random_effects=True"):
        dp.partial_residuals(
            _reference_fit("two_weighted"),
            _response(),
            "donor",
            random_effects=True,
            intercept=True,
        )


# The response

BAD_SHAPES = {
    "samples_by_features": lambda: _response().T,
    "one_feature_short": lambda: _response()[:-1],
    "one_sample_short": lambda: _response()[:, :-1],
    "one_feature_only": lambda: _response()[0],
}


@pytest.mark.parametrize("shape", list(BAD_SHAPES))
def test_residuals_refuse_a_response_of_another_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        dp.residuals(_reference_fit("two_weighted"), BAD_SHAPES[shape]())


@pytest.mark.parametrize("shape", list(BAD_SHAPES))
def test_partial_residuals_refuse_a_response_of_another_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        dp.partial_residuals(_reference_fit("two_weighted"), BAD_SHAPES[shape](), "x")


def _other_feature_names():
    return np.array([f"other_{i}" for i in range(N_GENES)])


def _other_sample_names():
    return np.array([f"other_{i}" for i in range(N_SAMPLES)])


OTHER_NAMES = {
    "other_features": lambda: _as_anndata(feature_names=_other_feature_names()),
    "features_in_another_order": lambda: _as_anndata(feature_names=_genes()[::-1]),
    "other_samples": lambda: _as_anndata(sample_names=_other_sample_names()),
    "samples_in_another_order": lambda: _as_anndata(sample_names=_samples()[::-1]),
}
NAMED_IN_THE_MESSAGE = {
    "other_features": "feature names",
    "features_in_another_order": "feature names",
    "other_samples": "sample names",
    "samples_in_another_order": "sample names",
}


@pytest.mark.parametrize("names", list(OTHER_NAMES))
def test_residuals_refuse_an_anndata_whose_names_are_not_those_of_the_fit(names):
    with pytest.raises(ValueError, match=NAMED_IN_THE_MESSAGE[names]):
        dp.residuals(_reference_fit("two_weighted"), OTHER_NAMES[names]())


@pytest.mark.parametrize("names", list(OTHER_NAMES))
def test_partial_residuals_refuse_an_anndata_whose_names_are_not_those_of_the_fit(names):
    with pytest.raises(ValueError, match=NAMED_IN_THE_MESSAGE[names]):
        dp.partial_residuals(_reference_fit("two_weighted"), OTHER_NAMES[names](), "x")


def _with_one_value(value):
    response = _response().copy()
    response[5, 9] = value
    return response


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_residuals_refuse_a_response_value_that_is_not_finite(value):
    with pytest.raises(ValueError, match="not finite"):
        dp.residuals(_reference_fit("two_weighted"), _with_one_value(value))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_partial_residuals_refuse_a_response_value_that_is_not_finite(value):
    with pytest.raises(ValueError, match="not finite"):
        dp.partial_residuals(_reference_fit("two_weighted"), _with_one_value(value), "x")


def test_anndata_with_a_value_that_is_not_finite_is_refused():
    with pytest.raises(ValueError, match="not finite"):
        dp.residuals(_reference_fit("two_weighted"), _as_anndata(response=_with_one_value(np.nan)))


def test_response_is_checked_before_the_term():
    """A bad response and a bad term together: the response is what is reported."""
    with pytest.raises(ValueError, match="shape"):
        dp.partial_residuals(_reference_fit("two_weighted"), _response().T, "not_a_term")


# A fit that was not built from a design


def test_fitted_values_of_a_fixed_effects_fit_without_a_design():
    fit = _results_without_a_design(mixed=False)
    _close(dp.fitted_values(fit), _fixed_part(fit))


def test_residuals_of_a_fixed_effects_fit_without_a_design():
    fit = _results_without_a_design(mixed=False)
    _close(dp.residuals(fit, _response()), _response() - _fixed_part(fit))


def test_fixed_part_of_a_mixed_fit_without_a_design():
    """The fixed part needs no member of any sample."""
    fit = _results_without_a_design(mixed=True)
    _close(dp.fitted_values(fit, random_effects=False), _fixed_part(fit))


def test_residuals_with_member_effects_of_a_mixed_fit_without_a_design():
    fit = _results_without_a_design(mixed=True)
    _close(dp.residuals(fit, _response(), random_effects=True), _response() - _fixed_part(fit))


def test_fitted_values_of_a_mixed_fit_without_a_design_are_refused():
    """The fit does not say which member each sample belongs to."""
    with pytest.raises(ValueError, match="member"):
        dp.fitted_values(_results_without_a_design(mixed=True))


def test_residuals_of_a_mixed_fit_without_a_design_are_refused():
    with pytest.raises(ValueError, match="member"):
        dp.residuals(_results_without_a_design(mixed=True), _response())


@pytest.mark.parametrize("mixed", [False, True])
def test_partial_residuals_of_a_fit_without_a_design_are_refused(mixed):
    """The fit does not say which columns belong to which term."""
    with pytest.raises(ValueError, match="design"):
        dp.partial_residuals(_results_without_a_design(mixed=mixed), _response(), "x")


def test_mixed_fit_that_holds_no_member_effects_is_refused():
    fit = dataclasses.replace(_reference_fit("one_weighted"), random_effects=None)
    with pytest.raises(ValueError, match="member"):
        dp.fitted_values(fit)


# -----------------------------------------------------------------------------
# 7. A feature with no usable fit
# -----------------------------------------------------------------------------


def _interfered_fit(monkeypatch, kind):
    change, status = NO_USABLE_FIT[kind]
    _interfere(monkeypatch, change)
    fit = _fit_models(FORMULAS["two"], _weights_given("two_weighted"))
    assert fit.fit_status[MARKED] == status
    return fit


def _outputs_of(fit):
    return {
        "fitted_values": dp.fitted_values(fit),
        "fixed_part": dp.fitted_values(fit, random_effects=False),
        "residuals": dp.residuals(fit, _response()),
        "residuals_with_member_effects": dp.residuals(fit, _response(), random_effects=True),
        "partial_residuals_fixed_term": dp.partial_residuals(fit, _response(), "x"),
        "partial_residuals_grouping": dp.partial_residuals(fit, _response(), "donor"),
        "partial_residuals_with_intercept": dp.partial_residuals(
            fit, _response(), "x", intercept=True
        ),
    }


OUTPUTS = [
    "fitted_values",
    "fixed_part",
    "residuals",
    "residuals_with_member_effects",
    "partial_residuals_fixed_term",
    "partial_residuals_grouping",
    "partial_residuals_with_intercept",
]


@pytest.mark.parametrize("kind", list(NO_USABLE_FIT))
@pytest.mark.parametrize("output", OUTPUTS)
def test_feature_with_no_usable_fit_is_missing(monkeypatch, kind, output):
    found = _outputs_of(_interfered_fit(monkeypatch, kind))[output]
    assert np.all(np.isnan(found[MARKED]))


@pytest.mark.parametrize("kind", list(NO_USABLE_FIT))
@pytest.mark.parametrize("output", OUTPUTS)
def test_other_features_are_as_they_are_without_it(monkeypatch, kind, output):
    expected = _outputs_of(_reference_fit("two_weighted"))[output]
    found = _outputs_of(_interfered_fit(monkeypatch, kind))[output]
    others = np.arange(N_GENES) != MARKED
    np.testing.assert_array_equal(found[others], expected[others])


# -----------------------------------------------------------------------------
# 8. A model without a random effect
# -----------------------------------------------------------------------------


def test_fitted_values_of_a_fixed_effects_fit():
    fit = _fit(FIXED_ONLY)
    _close(dp.fitted_values(fit), _fixed_part(fit))


def test_residuals_of_a_fixed_effects_fit():
    fit = _fit(FIXED_ONLY)
    _close(dp.residuals(fit, _response()), _response() - _fixed_part(fit))


def test_partial_residuals_of_a_fixed_effects_fit_for_a_numeric_term():
    fit = _fit(FIXED_ONLY)
    expected = _response() - _fixed_part(fit) + _term_part(fit, "x")
    _close(dp.partial_residuals(fit, _response(), "x"), expected)


def test_partial_residuals_of_a_fixed_effects_fit_for_a_categorical_term():
    fit = _fit(FIXED_ONLY)
    expected = _response() - _fixed_part(fit) + _term_part(fit, "batch")
    _close(dp.partial_residuals(fit, _response(), "batch"), expected)


@pytest.mark.parametrize("random_effects", [True, False])
def test_fitted_values_of_a_fixed_effects_fit_do_not_depend_on_random_effects(random_effects):
    fit = _fit(FIXED_ONLY)
    np.testing.assert_array_equal(
        dp.fitted_values(fit, random_effects=random_effects), dp.fitted_values(fit)
    )


@pytest.mark.parametrize("random_effects", [True, False])
def test_residuals_of_a_fixed_effects_fit_do_not_depend_on_random_effects(random_effects):
    fit = _fit(FIXED_ONLY)
    np.testing.assert_array_equal(
        dp.residuals(fit, _response(), random_effects=random_effects),
        dp.residuals(fit, _response()),
    )


@pytest.mark.parametrize("random_effects", [True, False])
def test_partial_residuals_of_a_fixed_effects_fit_do_not_depend_on_random_effects(
    random_effects,
):
    fit = _fit(FIXED_ONLY)
    np.testing.assert_array_equal(
        dp.partial_residuals(fit, _response(), "x", random_effects=random_effects),
        dp.partial_residuals(fit, _response(), "x"),
    )


def test_random_effects_on_a_fixed_effects_fit_gives_no_warning():
    fit = _fit(FIXED_ONLY)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dp.fitted_values(fit, random_effects=True)
        dp.residuals(fit, _response(), random_effects=True)
        dp.partial_residuals(fit, _response(), "x", random_effects=True)


# -----------------------------------------------------------------------------
# 9. The fit is left as it was
# -----------------------------------------------------------------------------


def test_nothing_is_stored_on_the_fit():
    fit = _fit_models(FORMULAS["one"])
    dp.fitted_values(fit)
    dp.residuals(fit, _response())
    dp.partial_residuals(fit, _response(), "x")
    assert fit.fitted_values is None
    assert fit.residuals is None


@pytest.mark.parametrize("output", ["fitted_values", "residuals", "partial_residuals"])
def test_changing_the_result_does_not_change_the_next_one(output):
    fit = _fit_models(FORMULAS["one"])
    first = _each_output(fit)[output]
    kept = first.copy()
    first[:] = 0.0
    np.testing.assert_array_equal(_each_output(fit)[output], kept)


def test_fixed_part_is_not_a_view_of_the_fit():
    fit = _fit_models(FORMULAS["one"])
    coefficients = fit.coefficients.copy()
    dp.fitted_values(fit, random_effects=False)[:] = 0.0
    np.testing.assert_array_equal(fit.coefficients, coefficients)


def test_response_is_not_changed():
    fit = _reference_fit("two_weighted")
    response = _response().copy()
    dp.residuals(fit, response)[:] = 0.0
    dp.partial_residuals(fit, response, "x", intercept=True)[:] = 0.0
    np.testing.assert_array_equal(response, _response())


@pytest.mark.parametrize("output", ["fitted_values", "residuals", "partial_residuals"])
def test_outputs_are_the_same_after_ebayes(output):
    fit = _reference_fit("two_weighted")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        moderated = dp.ebayes(fit)
    np.testing.assert_array_equal(_each_output(moderated)[output], _each_output(fit)[output])
