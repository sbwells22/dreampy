"""
The member effects of a mixed model, on a fit.

A random intercept gives every member of its grouping variable (every donor,
every batch) an effect. fit.random_effects holds them: for each grouping
variable an array with one row for each feature and one column for each
member, in the order of fit.random_effect_levels. They are what lme4 returns
from ranef().

Reference script  tests/R/generate_member_effects_refs.R
Reference files   tests/data/lme4_reference/member_effects_*.csv
Environment       envs/r_reference_0_2_0.yml (lme4 2.0-6)
Provenance        tests/data/lme4_reference/member_effects_provenance.csv,
                  checked by a test here: another version of lme4 fails it

The reference fits 40 genes on 36 samples under four configurations: one
random intercept (donor) and two (donor and batch), each with and without
precision weights, by REML.

The rules tested here:

    1. At R's own variance parameters, dreampy's calculation of the member
       effects gives R's, for each configuration and grouping variable. This
       compares the calculation with lme4 and leaves the optimiser out.
    2. fit.random_effects has one array for each grouping variable, features
       by members, and each row is the member effects of that feature's own
       fit: computed here from whole matrices, as
       T Z' inverse(V) (y - X beta), with V = Z T Z' + inverse(W), T the
       squared variance ratios and W the weights rescaled to mean 1.
    3. A fit compared with R's fit directly, for the two configurations with
       one random intercept. This one depends on where each optimiser stops.
    4. A grouping variable whose variance ratio is exactly zero has member
       effects of exactly zero. A fit flagged as at the boundary with a
       ratio that is small and not zero keeps the effects it computed.
    5. A feature with no usable fit has NaN, and the others are as they are
       without it.
    6. A model without a random effect has None.
    7. The member effects do not depend on the test degrees of freedom asked
       for.
    8. The result of one feature carries the effects the fit holds. A fit
       object built from results without any has None; arrays of the wrong
       shape, or for other grouping variables, are refused.
    9. ebayes() carries them through unchanged.

Members are matched with R's by label. The batch labels are numbers stored as
text, "1", "2", "9" and "10", which sort as text.

Not covered here: the two configurations with two random intercepts against
R's fit directly, where one gene's fit depends on the optimiser; fitted
values, residuals and partial residuals; the conditional variances of the
member effects; AnnData input.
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
from dreampy.de_types import DEFit, FitStatus, create_de_fit_from_results
from dreampy.design import build_design

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "lme4_reference"
EXPECTED_LME4 = "2.0.6"
EXPECTED_ENVIRONMENT_FILE = "envs/r_reference_0_2_0.yml"

N_GENES = 40
N_SAMPLES = 36
MARKED = 7  # the feature whose fit is interfered with

FIXED = "~ condition + x"
FORMULAS = {
    "one": "~ condition + x + (1|donor)",
    "two": "~ condition + x + (1|donor) + (1|batch)",
}
GROUPINGS = {"one": ["donor"], "two": ["donor", "batch"]}
CONFIGURATIONS = ["one_unweighted", "one_weighted", "two_unweighted", "two_weighted"]
CONFIGURATION_AND_GROUPING = [
    (configuration, grouping)
    for configuration in CONFIGURATIONS
    for grouping in GROUPINGS[configuration.split("_")[0]]
]

# The calculation at R's own variance parameters, against R.
AT_THE_SAME_POINT = 1e-10
# The fit's values against the same quantity computed here from whole matrices.
RELATIVE = 1e-8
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
    provenance = pd.read_csv(_require(REFERENCE_DIR / "member_effects_provenance.csv"), dtype=str)
    return {
        "expression": expression,
        "weights": weights,
        "metadata": metadata,
        "fits": fits.set_index(["configuration", "gene"]),
        "effects": effects.set_index(["configuration", "grouping", "gene", "member"])["effect"],
        "provenance": dict(zip(provenance["key"], provenance["value"], strict=True)),
    }


def _genes():
    return np.array(_reference()["expression"].index)


def _formula(configuration):
    return FORMULAS[configuration.split("_")[0]]


def _is_weighted(configuration):
    return configuration.endswith("_weighted")


def _weights_given(configuration):
    """The weights as the reference stores them, or None."""
    return _reference()["weights"].to_numpy() if _is_weighted(configuration) else None


def _weights_as_fitted(configuration):
    """Features by samples: the weights rescaled to mean 1 for each feature, or ones."""
    if not _is_weighted(configuration):
        return np.ones((N_GENES, N_SAMPLES))
    weights = _reference()["weights"].to_numpy()
    return weights / weights.mean(axis=1, keepdims=True)


@functools.cache
def _design(configuration):
    return build_design(_formula(configuration), _reference()["metadata"])


def _levels(configuration, grouping):
    """The members of a grouping variable, as text, in the order of its columns."""
    return np.array(_design(configuration).grouping_levels[grouping]).astype(str)


def _r_effects(configuration, grouping):
    """R's member effects, features by members, in dreampy's order of members."""
    effects = _reference()["effects"]
    return np.array(
        [
            [
                effects[(configuration, grouping, gene, member)]
                for member in _levels(configuration, grouping)
            ]
            for gene in _genes()
        ]
    )


def _r_theta(configuration, grouping):
    fits = _reference()["fits"]
    return np.array([fits.loc[(configuration, gene), f"theta_{grouping}"] for gene in _genes()])


# -----------------------------------------------------------------------------
# Fits
# -----------------------------------------------------------------------------


def _fit_models(formula, weights, ddf="Satterthwaite"):
    reference = _reference()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting.fit_models(
            reference["expression"].to_numpy(),
            formula,
            reference["metadata"],
            weights=weights,
            gene_names=_genes(),
            ddf=ddf,
            n_jobs=1,
            show_progress=False,
        )


@functools.cache
def _fit(configuration, ddf="Satterthwaite"):
    return _fit_models(_formula(configuration), _weights_given(configuration), ddf)


def _fresh_fit(configuration="two_weighted"):
    """A fit that is not shared with other tests, for those that interfere with fitting."""
    return _fit_models(_formula(configuration), _weights_given(configuration))


# -----------------------------------------------------------------------------
# The same quantity, computed here
# -----------------------------------------------------------------------------


def _indicators(labels, levels):
    return (np.asarray(labels).astype(str)[:, None] == levels[None, :]).astype(np.float64)


def _member_effects_from_whole_matrices(fit, configuration, grouping):
    """
    T Z' inverse(V) (y - X beta) for each feature, for one grouping variable,
    at the fit's own variance ratios and coefficients.
    """
    reference = _reference()
    expression = reference["expression"].to_numpy()
    weights = _weights_as_fitted(configuration)
    X = fit.design_matrix
    names = GROUPINGS[configuration.split("_")[0]]
    Z = {
        name: _indicators(reference["metadata"][name].to_numpy(), _levels(configuration, name))
        for name in names
    }
    rows = []
    for feature in range(N_GENES):
        V = np.diag(1.0 / weights[feature])
        for name in names:
            V = V + fit.theta[name][feature] ** 2 * (Z[name] @ Z[name].T)
        residual = expression[feature] - X @ fit.coefficients[feature]
        rows.append(
            fit.theta[grouping][feature] ** 2 * (Z[grouping].T @ np.linalg.solve(V, residual))
        )
    return np.array(rows)


# -----------------------------------------------------------------------------
# Stand-ins
# -----------------------------------------------------------------------------


def _interfere(monkeypatch, change):
    """fit_lmm fits the marked feature, and `change` is then applied to its result."""
    real = fitting.fit_lmm
    marked = _reference()["expression"].to_numpy()[MARKED]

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


# What the stand-in below gives the marked feature: variance ratios between
# the value under which a ratio is set to zero and the value under which a
# fit is flagged as at the boundary, and effects to go with them.
SMALL_RATIO = 5e-6
SMALL_EFFECT = 3e-7


def _small_ratio_at_the_boundary(result):
    return dataclasses.replace(
        result,
        theta=np.full_like(result.theta, SMALL_RATIO),
        sigma_u=np.full_like(result.sigma_u, SMALL_RATIO * result.sigma_e),
        b=np.full_like(result.b, SMALL_EFFECT),
        hit_lower_bound=np.ones_like(result.hit_lower_bound, dtype=bool),
    )


# -----------------------------------------------------------------------------
# The reference is the one this file was written for
# -----------------------------------------------------------------------------


def test_reference_was_made_with_the_expected_lme4():
    found = _reference()["provenance"].get("lme4_version")
    assert found == EXPECTED_LME4, (
        f"The reference was made with lme4 {found}, and this file expects {EXPECTED_LME4}. "
        "Change both in one commit and review every value that changes."
    )


def test_reference_was_made_in_the_expected_environment():
    assert _reference()["provenance"].get("environment_file") == EXPECTED_ENVIRONMENT_FILE


def test_reference_has_every_gene_and_sample():
    assert _reference()["expression"].shape == (N_GENES, N_SAMPLES)


# -----------------------------------------------------------------------------
# 1. The calculation, at R's variance parameters
# -----------------------------------------------------------------------------


def _effects_at_r_theta(configuration, grouping):
    design = _design(configuration)
    names = list(design.grouping_names)
    sizes = list(design.block_sizes)
    start = sum(sizes[: names.index(grouping)])
    stop = start + sizes[names.index(grouping)]
    expression = _reference()["expression"].to_numpy()
    weights = _weights_as_fitted(configuration)
    theta = np.column_stack([_r_theta(configuration, name) for name in names])
    rows = []
    for feature in range(N_GENES):
        solved = fitting.profile_loglik(
            theta[feature],
            expression[feature],
            np.array(design.X),
            np.array(design.Z),
            weights[feature],
            sizes,
            reml=True,
        )
        rows.append(solved.b[start:stop])
    return np.array(rows)


@pytest.mark.parametrize(("configuration", "grouping"), CONFIGURATION_AND_GROUPING)
def test_calculation_at_r_variance_parameters_gives_r_member_effects(configuration, grouping):
    np.testing.assert_allclose(
        _effects_at_r_theta(configuration, grouping),
        _r_effects(configuration, grouping),
        rtol=0,
        atol=AT_THE_SAME_POINT,
    )


# -----------------------------------------------------------------------------
# 2. The field on the fit
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_fit_has_member_effects_for_each_grouping_variable(configuration):
    fit = _fit(configuration)
    assert fit.random_effects is not None
    assert list(fit.random_effects) == GROUPINGS[configuration.split("_")[0]]


@pytest.mark.parametrize(("configuration", "grouping"), CONFIGURATION_AND_GROUPING)
def test_one_row_for_each_feature_and_one_column_for_each_member(configuration, grouping):
    fit = _fit(configuration)
    assert fit.random_effects is not None
    n_members = len(fit.random_effect_levels[grouping])
    assert fit.random_effects[grouping].shape == (N_GENES, n_members)


@pytest.mark.parametrize(("configuration", "grouping"), CONFIGURATION_AND_GROUPING)
def test_no_member_effect_is_missing_for_a_fitted_feature(configuration, grouping):
    fit = _fit(configuration)
    assert fit.random_effects is not None
    assert np.all(np.isfinite(fit.random_effects[grouping]))


@pytest.mark.parametrize(("configuration", "grouping"), CONFIGURATION_AND_GROUPING)
def test_member_effects_are_those_of_the_feature_own_fit(configuration, grouping):
    fit = _fit(configuration)
    assert fit.random_effects is not None
    expected = _member_effects_from_whole_matrices(fit, configuration, grouping)
    scale = np.max(np.abs(expected))
    np.testing.assert_allclose(
        fit.random_effects[grouping], expected, rtol=0, atol=RELATIVE * scale
    )


def test_some_member_effect_is_not_zero():
    """The comparison above is not one of zeros with zeros."""
    fit = _fit("two_weighted")
    assert fit.random_effects is not None
    assert np.max(np.abs(fit.random_effects["donor"])) > 0.1


def test_weights_change_the_member_effects():
    unweighted, weighted = _fit("one_unweighted"), _fit("one_weighted")
    assert unweighted.random_effects is not None
    assert weighted.random_effects is not None
    difference = unweighted.random_effects["donor"] - weighted.random_effects["donor"]
    assert np.max(np.abs(difference)) > 1e-3


# -----------------------------------------------------------------------------
# 3. A fit against R's fit
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("configuration", ["one_unweighted", "one_weighted"])
def test_fit_agrees_with_r_fit_for_one_random_intercept(configuration):
    fit = _fit(configuration)
    assert fit.random_effects is not None
    np.testing.assert_allclose(
        fit.random_effects["donor"],
        _r_effects(configuration, "donor"),
        rtol=0,
        atol=BETWEEN_FITS,
    )


# -----------------------------------------------------------------------------
# 4. A variance ratio of zero, and one near it
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(("configuration", "grouping"), CONFIGURATION_AND_GROUPING)
def test_some_feature_has_a_variance_ratio_of_exactly_zero(configuration, grouping):
    """The reference was simulated to have such features under every configuration."""
    assert np.sum(_fit(configuration).theta[grouping] == 0) >= 3


@pytest.mark.parametrize(("configuration", "grouping"), CONFIGURATION_AND_GROUPING)
def test_variance_ratio_of_zero_gives_member_effects_of_exactly_zero(configuration, grouping):
    fit = _fit(configuration)
    assert fit.random_effects is not None
    at_zero = fit.theta[grouping] == 0
    np.testing.assert_array_equal(
        fit.random_effects[grouping][at_zero],
        np.zeros((int(at_zero.sum()), fit.random_effects[grouping].shape[1])),
    )


@pytest.mark.parametrize(("configuration", "grouping"), CONFIGURATION_AND_GROUPING)
def test_variance_ratio_above_zero_gives_member_effects_that_are_not_all_zero(
    configuration, grouping
):
    fit = _fit(configuration)
    assert fit.random_effects is not None
    above_zero = fit.theta[grouping] > 0
    assert np.all(np.any(fit.random_effects[grouping][above_zero] != 0, axis=1))


def test_stand_in_feature_is_flagged_at_the_boundary(monkeypatch):
    _interfere(monkeypatch, _small_ratio_at_the_boundary)
    assert _fresh_fit().fit_status[MARKED] == FitStatus.BOUNDARY


@pytest.mark.parametrize("grouping", GROUPINGS["two"])
def test_small_variance_ratio_keeps_the_member_effects_it_computed(monkeypatch, grouping):
    _interfere(monkeypatch, _small_ratio_at_the_boundary)
    fit = _fresh_fit()
    assert fit.random_effects is not None
    n_members = fit.random_effects[grouping].shape[1]
    np.testing.assert_array_equal(
        fit.random_effects[grouping][MARKED], np.full(n_members, SMALL_EFFECT)
    )


# -----------------------------------------------------------------------------
# 5. A feature with no usable fit
# -----------------------------------------------------------------------------

NO_USABLE_FIT = [
    pytest.param(_not_converged, id="not_converged"),
    pytest.param(_too_few_residual_df, id="low_df"),
    pytest.param(_raise, id="error"),
]


@pytest.mark.parametrize("change", NO_USABLE_FIT)
@pytest.mark.parametrize("grouping", GROUPINGS["two"])
def test_feature_with_no_usable_fit_has_no_member_effect(monkeypatch, change, grouping):
    _interfere(monkeypatch, change)
    fit = _fresh_fit()
    assert fit.random_effects is not None
    assert np.all(np.isnan(fit.random_effects[grouping][MARKED]))


@pytest.mark.parametrize("change", NO_USABLE_FIT)
@pytest.mark.parametrize("grouping", GROUPINGS["two"])
def test_other_features_are_as_they_are_without_it(monkeypatch, change, grouping):
    clean = _fit("two_weighted").random_effects
    assert clean is not None
    _interfere(monkeypatch, change)
    fit = _fresh_fit()
    assert fit.random_effects is not None
    others = np.arange(N_GENES) != MARKED
    np.testing.assert_array_equal(fit.random_effects[grouping][others], clean[grouping][others])


# -----------------------------------------------------------------------------
# 6. No random effect
# -----------------------------------------------------------------------------


def test_model_without_a_random_effect_has_none():
    assert _fit_models(FIXED, None).random_effects is None


# -----------------------------------------------------------------------------
# 7. The test degrees of freedom asked for
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("ddf", [None, "Kenward-Roger"], ids=["none", "kenward_roger"])
@pytest.mark.parametrize("grouping", GROUPINGS["two"])
def test_member_effects_do_not_depend_on_the_degrees_of_freedom_asked_for(ddf, grouping):
    asked = _fit("two_weighted", ddf).random_effects
    satterthwaite = _fit("two_weighted").random_effects
    assert asked is not None
    assert satterthwaite is not None
    np.testing.assert_array_equal(asked[grouping], satterthwaite[grouping])


# -----------------------------------------------------------------------------
# 8. The result of one feature, and a fit object built from results
# -----------------------------------------------------------------------------

FEATURE = 3


def _fit_one_feature(configuration="two_weighted"):
    """fit_gene() on one feature, as fit_models() calls it."""
    design = _design(configuration)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting.fit_gene(
            y=_reference()["expression"].to_numpy()[FEATURE],
            X=np.array(design.X),
            Z=np.array(design.Z),
            block_sizes=list(design.block_sizes),
            weights=_reference()["weights"].to_numpy()[FEATURE],
            re_names=list(design.grouping_names),
            reml=True,
        )


def test_result_of_one_feature_names_each_grouping_variable():
    result = _fit_one_feature()
    assert result.random_effects is not None
    assert list(result.random_effects) == GROUPINGS["two"]


@pytest.mark.parametrize("grouping", GROUPINGS["two"])
def test_result_of_one_feature_carries_what_the_fit_holds(grouping):
    result = _fit_one_feature()
    fit = _fit("two_weighted")
    assert result.random_effects is not None
    assert fit.random_effects is not None
    np.testing.assert_array_equal(
        result.random_effects[grouping], fit.random_effects[grouping][FEATURE]
    )


def test_result_of_a_feature_without_a_random_effect_has_none():
    design = build_design(FIXED, _reference()["metadata"])
    result = fitting.fit_gene(
        y=_reference()["expression"].to_numpy()[FEATURE],
        X=np.array(design.X),
        Z=None,
        block_sizes=None,
        reml=True,
    )
    assert result.random_effects is None


def _results(configuration="two_weighted", n=4):
    design = _design(configuration)
    expression = _reference()["expression"].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = [
            fitting.fit_gene(
                y=expression[feature],
                X=np.array(design.X),
                Z=np.array(design.Z),
                block_sizes=list(design.block_sizes),
                re_names=list(design.grouping_names),
                reml=True,
            )
            for feature in range(n)
        ]
    return design, results


def _fit_from(design, results):
    return create_de_fit_from_results(
        gene_results=results,
        gene_names=_genes()[: len(results)],
        sample_names=np.array(design.sample_names),
        formula=_formula("two_weighted"),
        design_matrix=np.array(design.X),
        coef_names=list(design.coef_names),
        method="lmm",
        reml=True,
    )


def test_fit_built_from_results_without_member_effects_has_none():
    design, results = _results()
    stripped = [dataclasses.replace(result, random_effects=None) for result in results]
    assert _fit_from(design, stripped).random_effects is None


@pytest.mark.parametrize("grouping", GROUPINGS["two"])
def test_result_without_member_effects_among_others_is_nan(grouping):
    design, results = _results()
    results[1] = dataclasses.replace(results[1], random_effects=None)
    fit = _fit_from(design, results)
    assert fit.random_effects is not None
    assert np.all(np.isnan(fit.random_effects[grouping][1]))


@pytest.mark.parametrize("grouping", GROUPINGS["two"])
def test_result_with_member_effects_among_others_keeps_them(grouping):
    design, results = _results()
    kept = results[2].random_effects
    assert kept is not None
    results[1] = dataclasses.replace(results[1], random_effects=None)
    fit = _fit_from(design, results)
    assert fit.random_effects is not None
    np.testing.assert_array_equal(fit.random_effects[grouping][2], kept[grouping])


def _replaced(fit, **fields):
    """A fit object with some fields replaced, built so that its checks run."""
    return DEFit(**{**{f.name: getattr(fit, f.name) for f in dataclasses.fields(fit)}, **fields})


def test_fit_object_accepts_its_own_member_effects():
    fit = _fit("two_weighted")
    assert _replaced(fit, random_effects=fit.random_effects).random_effects is not None


def test_member_effects_with_the_wrong_number_of_features_are_refused():
    fit = _fit("two_weighted")
    assert fit.random_effects is not None
    wrong = {name: values[:-1] for name, values in fit.random_effects.items()}
    with pytest.raises(ValueError, match="random_effects"):
        _replaced(fit, random_effects=wrong)


def test_member_effects_with_the_wrong_number_of_members_are_refused():
    fit = _fit("two_weighted")
    assert fit.random_effects is not None
    wrong = {name: values[:, :-1] for name, values in fit.random_effects.items()}
    with pytest.raises(ValueError, match="random_effects"):
        _replaced(fit, random_effects=wrong)


def test_member_effects_for_another_grouping_variable_are_refused():
    fit = _fit("two_weighted")
    assert fit.random_effects is not None
    wrong = {"donor": fit.random_effects["donor"], "hospital": fit.random_effects["batch"]}
    with pytest.raises(ValueError, match="random_effects"):
        _replaced(fit, random_effects=wrong)


# -----------------------------------------------------------------------------
# 9. ebayes()
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("grouping", GROUPINGS["two"])
def test_ebayes_carries_the_member_effects_through(grouping):
    fit = _fit("two_weighted")
    assert fit.random_effects is not None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        moderated = dp.ebayes(fit)
    assert moderated.random_effects is not None
    np.testing.assert_array_equal(moderated.random_effects[grouping], fit.random_effects[grouping])
