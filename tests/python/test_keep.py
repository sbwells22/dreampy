"""
keep: the optional outputs of fit_models and estimate_weights.

fit_models(..., keep=[...]) stores on the fit what is named, and nothing
otherwise:

    "residuals"            fit.residuals, features by samples
    "fitted_values"        fit.fitted_values, features by samples
    "diagnostics_path"     in each feature's entry of fit.diagnostics: the
                           variance ratios the optimiser visited, and the
                           criterion at each
    "diagnostics_surface"  in each feature's entry of fit.diagnostics: the
                           criterion on a grid of the variance ratio

estimate_weights(..., keep=[...]) takes the two diagnostics names, in place
of its arguments diagnostics_surface and diagnostics_path, and stores them
where it did: in "gene_diagnostics".

The rules tested here:

    1. Nothing is kept unless it is named, and what is named is kept.
    2. The stored residuals and fitted values are the arrays that
       dp.residuals(fit, response) and dp.fitted_values(fit) give for the
       same fit, to the last bit. A feature with no usable fit has NaN.
    3. The path is kept for a model with one random effect or with two; the
       surface for a model with exactly one.
    4. keep changes nothing else: the estimates, the statistics and the
       basic diagnostics of a fit are the same with it and without, and so
       are the weights.
    5. keep is given as a list, a tuple, a set or one name; a name given
       twice counts once; None and an empty list keep nothing.
    6. What is refused, before anything is fitted: a name that is not known;
       "random_effect_variances", which is not available yet; a keep that is
       not names; a diagnostics name for a model without a random effect; the
       surface for a model with two random effects; in estimate_weights,
       "residuals" and "fitted_values"; and the two arguments that
       estimate_weights no longer has.
    7. ebayes() carries the stored arrays through unchanged. A fit object
       refuses stored arrays of the wrong shape.

The data are those of the lme4 reference for member effects, used here as
40 features on 36 samples and not compared with R.

Not covered here: keep on fit_genes_parallel, whose results already hold
what was asked; partial residuals, which are not stored; a fit with
contrasts.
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
from dreampy.de_types import FitStatus

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "lme4_reference"

N_GENES = 40
N_SAMPLES = 36
MARKED = 7  # the feature whose fit is interfered with

ONE = "~ condition + x + (1|donor)"
TWO = "~ condition + x + (1|donor) + (1|batch)"
FIXED_ONLY = "~ condition + x"
# A random effect that cleaning removes: its grouping variable has one member.
RANDOM_EFFECT_REMOVED = "~ condition + x + (1|site)"

OF_FIT_MODELS = ["residuals", "fitted_values", "diagnostics_path", "diagnostics_surface"]
DIAGNOSTICS = ["diagnostics_path", "diagnostics_surface"]
STORED_ARRAYS = ["residuals", "fitted_values"]

# The fields of a feature's diagnostics that each name fills.
PATH_FIELDS = ["theta_path", "deviance_path"]
SURFACE_FIELDS = ["surface_thetas", "surface_deviances", "surface_grid_min"]
# Those that are always there, and that keep must not change. time_elapsed is
# left out: it is a clock reading.
BASIC_FIELDS = [
    "theta_init_used",
    "theta_optimal",
    "convergence_reason",
    "n_feval",
    "hit_lower_bound",
    "n_runs",
    "exit_flags",
    "restarted",
]


# -----------------------------------------------------------------------------
# The data
# -----------------------------------------------------------------------------


def _require(path):
    if not path.exists():
        pytest.fail(
            f"Reference file {path} is missing. It is written by "
            "tests/R/generate_member_effects_refs.R."
        )
    return path


@functools.cache
def _data():
    expression = pd.read_csv(_require(REFERENCE_DIR / "member_effects_expression.csv"), index_col=0)
    metadata = pd.read_csv(
        _require(REFERENCE_DIR / "member_effects_metadata.csv"),
        index_col=0,
        dtype={"donor": str, "batch": str, "condition": str},
    )
    metadata = metadata.assign(lib_size=1e6, site="only_one")
    return expression, metadata


def _response():
    """Features by samples."""
    return _data()[0].to_numpy()


def _metadata():
    return _data()[1]


def _genes():
    return np.array(_data()[0].index)


def _anndata():
    """Samples by features, as the pipeline passes it."""
    return anndata.AnnData(
        X=_response().T.copy(),
        obs=_metadata().copy(),
        var=pd.DataFrame(index=_genes()),
    )


# -----------------------------------------------------------------------------
# Fits and weights
# -----------------------------------------------------------------------------

NOT_GIVEN = object()


def _fit_models(formula, keep=NOT_GIVEN, response=None):
    arguments = {} if keep is NOT_GIVEN else {"keep": keep}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dp.fit_models(
            _response() if response is None else response,
            formula,
            None if response is not None else _metadata(),
            gene_names=None if response is not None else _genes(),
            n_jobs=1,
            show_progress=False,
            **arguments,
        )


@functools.cache
def _fit(formula, keep=NOT_GIVEN):
    """A fit shared between tests. keep is given as a tuple, or left out."""
    return _fit_models(formula, keep)


def _weights_from_arrays(formula, **arguments):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weights, info = dp.estimate_weights(
            _response(),
            formula,
            _metadata(),
            _metadata()["lib_size"].to_numpy(),
            span=0.5,
            n_jobs=1,
            quiet=True,
            **arguments,
        )
    return weights, info["gene_diagnostics"]


def _weights_from_anndata(formula, **arguments):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pb = dp.estimate_weights(_anndata(), formula, span=0.5, n_jobs=1, quiet=True, **arguments)
    return np.asarray(pb.layers["weights"]).T, pb.uns["voom_info"]["gene_diagnostics"]


MODES = [
    pytest.param(_weights_from_arrays, id="arrays"),
    pytest.param(_weights_from_anndata, id="anndata"),
]


@functools.cache
def _weights(mode, formula, keep=NOT_GIVEN):
    """Weights and diagnostics shared between tests. keep as a tuple, or left out."""
    arguments = {} if keep is NOT_GIVEN else {"keep": keep}
    return mode(formula, **arguments)


def _entries(fit):
    """The diagnostics of every feature of a mixed-model fit, in the order of the features."""
    assert fit.diagnostics is not None
    return [fit.diagnostics[gene] for gene in fit.gene_names]


def _same(a, b):
    """Equal, with None equal to None and arrays compared whole, NaN included."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    return a == b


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


def _refuse_to_fit(monkeypatch):
    """Any fit after this fails the test: what is refused is refused before fitting."""

    def stand_in(*args, **kwargs):
        pytest.fail("a feature was fitted before keep was refused")

    monkeypatch.setattr(fitting, "fit_genes_parallel", stand_in)


# -----------------------------------------------------------------------------
# The models of this file are what the tests below take them to be
# -----------------------------------------------------------------------------


def test_data_have_every_feature_and_sample():
    assert _response().shape == (N_GENES, N_SAMPLES)


def test_model_whose_random_effect_is_removed_is_fitted_without_it():
    fit = _fit(RANDOM_EFFECT_REMOVED)
    assert fit.method == "lm"
    assert any("site" in message for message in fit.design_messages)


# -----------------------------------------------------------------------------
# 1. Nothing is kept unless it is named
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("formula", [ONE, TWO, FIXED_ONLY])
@pytest.mark.parametrize("field", STORED_ARRAYS)
def test_no_array_is_stored_by_default(formula, field):
    assert getattr(_fit(formula), field) is None


@pytest.mark.parametrize("formula", [ONE, TWO])
@pytest.mark.parametrize("field", PATH_FIELDS + SURFACE_FIELDS)
def test_no_path_and_no_surface_by_default(formula, field):
    assert all(getattr(entry, field) is None for entry in _entries(_fit(formula)))


@pytest.mark.parametrize("keep", [None, [], ()])
@pytest.mark.parametrize("field", STORED_ARRAYS)
def test_none_and_an_empty_keep_store_no_array(keep, field):
    assert getattr(_fit_models(ONE, keep), field) is None


@pytest.mark.parametrize("keep", [None, [], ()])
@pytest.mark.parametrize("field", PATH_FIELDS + SURFACE_FIELDS)
def test_none_and_an_empty_keep_store_no_path_and_no_surface(keep, field):
    assert all(getattr(entry, field) is None for entry in _entries(_fit_models(ONE, keep)))


def test_residuals_alone_do_not_store_fitted_values():
    fit = _fit(ONE, ("residuals",))
    assert fit.residuals is not None
    assert fit.fitted_values is None


def test_fitted_values_alone_do_not_store_residuals():
    fit = _fit(ONE, ("fitted_values",))
    assert fit.fitted_values is not None
    assert fit.residuals is None


@pytest.mark.parametrize("field", PATH_FIELDS + SURFACE_FIELDS)
def test_an_array_name_keeps_no_path_and_no_surface(field):
    fit = _fit(ONE, ("residuals",))
    assert all(getattr(entry, field) is None for entry in _entries(fit))


@pytest.mark.parametrize("field", SURFACE_FIELDS)
def test_path_alone_keeps_no_surface(field):
    fit = _fit(ONE, ("diagnostics_path",))
    assert all(getattr(entry, field) is None for entry in _entries(fit))


@pytest.mark.parametrize("field", PATH_FIELDS)
def test_surface_alone_keeps_no_path(field):
    fit = _fit(ONE, ("diagnostics_surface",))
    assert all(getattr(entry, field) is None for entry in _entries(fit))


@pytest.mark.parametrize("field", STORED_ARRAYS)
@pytest.mark.parametrize("name", DIAGNOSTICS)
def test_a_diagnostics_name_stores_no_array(field, name):
    assert getattr(_fit(ONE, (name,)), field) is None


# -----------------------------------------------------------------------------
# 2. The stored residuals and fitted values
# -----------------------------------------------------------------------------

ARRAY_FORMULAS = [ONE, TWO, FIXED_ONLY]


@pytest.mark.parametrize("formula", ARRAY_FORMULAS)
def test_stored_fitted_values_are_those_computed_on_request(formula):
    fit = _fit(formula, tuple(STORED_ARRAYS))
    np.testing.assert_array_equal(fit.fitted_values, dp.fitted_values(fit))


@pytest.mark.parametrize("formula", ARRAY_FORMULAS)
def test_stored_residuals_are_those_computed_on_request(formula):
    fit = _fit(formula, tuple(STORED_ARRAYS))
    np.testing.assert_array_equal(fit.residuals, dp.residuals(fit, _response()))


@pytest.mark.parametrize("formula", ARRAY_FORMULAS)
@pytest.mark.parametrize("field", STORED_ARRAYS)
def test_stored_array_has_a_row_for_each_feature_and_a_column_for_each_sample(formula, field):
    stored = getattr(_fit(formula, tuple(STORED_ARRAYS)), field)
    assert isinstance(stored, np.ndarray)
    assert stored.shape == (N_GENES, N_SAMPLES)
    assert stored.dtype == np.float64


@pytest.mark.parametrize("formula", ARRAY_FORMULAS)
@pytest.mark.parametrize("field", STORED_ARRAYS)
def test_stored_array_has_no_missing_value_when_every_feature_is_fitted(formula, field):
    assert np.all(np.isfinite(getattr(_fit(formula, tuple(STORED_ARRAYS)), field)))


@pytest.mark.parametrize("formula", ARRAY_FORMULAS)
def test_stored_fitted_values_and_residuals_add_up_to_the_response(formula):
    fit = _fit(formula, tuple(STORED_ARRAYS))
    np.testing.assert_allclose(fit.fitted_values + fit.residuals, _response(), rtol=0, atol=1e-10)


def test_stored_fitted_values_include_the_member_effects():
    """They differ from the fixed part alone, which is the other thing they could be."""
    fit = _fit(TWO, tuple(STORED_ARRAYS))
    fixed_part = dp.fitted_values(fit, random_effects=False)
    assert np.max(np.abs(fit.fitted_values - fixed_part)) > 0.1


def test_stored_arrays_are_the_same_whichever_is_asked_for_alone():
    both = _fit(ONE, tuple(STORED_ARRAYS))
    np.testing.assert_array_equal(_fit(ONE, ("residuals",)).residuals, both.residuals)
    np.testing.assert_array_equal(_fit(ONE, ("fitted_values",)).fitted_values, both.fitted_values)


def test_stored_arrays_from_an_anndata_are_those_from_arrays():
    from_arrays = _fit(ONE, tuple(STORED_ARRAYS))
    from_anndata = _fit_models(ONE, STORED_ARRAYS, response=_anndata())
    np.testing.assert_array_equal(from_anndata.residuals, from_arrays.residuals)
    np.testing.assert_array_equal(from_anndata.fitted_values, from_arrays.fitted_values)


def test_stored_residuals_do_not_share_memory_with_the_response():
    response = _response().copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = dp.fit_models(
            response, ONE, _metadata(), n_jobs=1, show_progress=False, keep=["residuals"]
        )
    assert not np.shares_memory(fit.residuals, response)
    np.testing.assert_array_equal(response, _response())


def _interfered_fit(monkeypatch, kind, keep):
    change, status = NO_USABLE_FIT[kind]
    _interfere(monkeypatch, change)
    fit = _fit_models(TWO, keep)
    assert fit.fit_status[MARKED] == status
    return fit


@pytest.mark.parametrize("kind", list(NO_USABLE_FIT))
@pytest.mark.parametrize("field", STORED_ARRAYS)
def test_feature_with_no_usable_fit_is_missing_in_a_stored_array(monkeypatch, kind, field):
    stored = getattr(_interfered_fit(monkeypatch, kind, STORED_ARRAYS), field)
    assert np.all(np.isnan(stored[MARKED]))


@pytest.mark.parametrize("kind", list(NO_USABLE_FIT))
@pytest.mark.parametrize("field", STORED_ARRAYS)
def test_other_features_are_stored_as_they_are_without_it(monkeypatch, kind, field):
    expected = getattr(_fit(TWO, tuple(STORED_ARRAYS)), field)
    stored = getattr(_interfered_fit(monkeypatch, kind, STORED_ARRAYS), field)
    others = np.arange(N_GENES) != MARKED
    np.testing.assert_array_equal(stored[others], expected[others])


# -----------------------------------------------------------------------------
# 3. The path and the surface
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(("formula", "n_random"), [(ONE, 1), (TWO, 2)])
def test_path_has_a_column_for_each_random_effect(formula, n_random):
    for entry in _entries(_fit(formula, ("diagnostics_path",))):
        assert entry.theta_path is not None
        assert entry.theta_path.ndim == 2
        assert entry.theta_path.shape[1] == n_random


@pytest.mark.parametrize("formula", [ONE, TWO])
def test_path_has_a_criterion_value_for_each_point(formula):
    for entry in _entries(_fit(formula, ("diagnostics_path",))):
        assert entry.deviance_path is not None
        assert entry.deviance_path.shape == (entry.theta_path.shape[0],)


@pytest.mark.parametrize("formula", [ONE, TWO])
def test_path_has_more_than_one_point(formula):
    for entry in _entries(_fit(formula, ("diagnostics_path",))):
        assert entry.theta_path.shape[0] >= 2


@pytest.mark.parametrize("formula", [ONE, TWO])
def test_path_is_of_finite_values(formula):
    for entry in _entries(_fit(formula, ("diagnostics_path",))):
        assert np.all(np.isfinite(entry.theta_path))
        assert np.all(np.isfinite(entry.deviance_path))


def test_surface_is_the_criterion_on_a_grid_of_one_hundred_points():
    for entry in _entries(_fit(ONE, ("diagnostics_surface",))):
        assert entry.surface_thetas is not None
        assert entry.surface_thetas.shape == (100,)
        assert entry.surface_deviances.shape == (100,)


def test_surface_grid_runs_from_zero_to_five():
    for entry in _entries(_fit(ONE, ("diagnostics_surface",))):
        assert entry.surface_thetas[0] == 0.0
        assert entry.surface_thetas[-1] == 5.0
        assert np.all(np.diff(entry.surface_thetas) > 0)


def test_surface_is_of_finite_values():
    for entry in _entries(_fit(ONE, ("diagnostics_surface",))):
        assert np.all(np.isfinite(entry.surface_deviances))


def test_surface_minimum_is_a_point_of_the_grid():
    for entry in _entries(_fit(ONE, ("diagnostics_surface",))):
        lowest = entry.surface_thetas[np.argmin(entry.surface_deviances)]
        assert float(np.ravel(entry.surface_grid_min)[0]) == lowest


@pytest.mark.parametrize("field", PATH_FIELDS + SURFACE_FIELDS)
def test_path_and_surface_can_be_kept_together(field):
    fit = _fit(ONE, tuple(DIAGNOSTICS))
    assert all(getattr(entry, field) is not None for entry in _entries(fit))


@pytest.mark.parametrize("field", PATH_FIELDS)
def test_path_is_the_same_with_and_without_the_surface(field):
    alone = _entries(_fit(ONE, ("diagnostics_path",)))
    together = _entries(_fit(ONE, tuple(DIAGNOSTICS)))
    for one, other in zip(alone, together, strict=True):
        np.testing.assert_array_equal(getattr(one, field), getattr(other, field))


@pytest.mark.parametrize("kind", ["not_converged", "too_few_residual_df"])
def test_feature_whose_fit_ran_keeps_its_path_when_it_is_not_reported(monkeypatch, kind):
    """The record of the optimiser's run is kept for a fit that ran; its statistics are not."""
    fit = _interfered_fit(monkeypatch, kind, ["diagnostics_path"])
    entry = fit.diagnostics[fit.gene_names[MARKED]]
    assert entry.theta_path is not None


# -----------------------------------------------------------------------------
# 4. keep changes nothing else
# -----------------------------------------------------------------------------

EVERYTHING = {ONE: tuple(OF_FIT_MODELS), TWO: ("residuals", "fitted_values", "diagnostics_path")}
PER_FEATURE = ["coefficients", "stdev_unscaled", "sigma", "df_resid_test", "cov_unscaled"]


@pytest.mark.parametrize("formula", [ONE, TWO])
@pytest.mark.parametrize("field", PER_FEATURE)
def test_estimates_are_the_same_with_keep(formula, field):
    np.testing.assert_array_equal(
        getattr(_fit(formula, EVERYTHING[formula]), field), getattr(_fit(formula), field)
    )


@pytest.mark.parametrize("formula", [ONE, TWO])
def test_statuses_are_the_same_with_keep(formula):
    np.testing.assert_array_equal(
        _fit(formula, EVERYTHING[formula]).fit_status, _fit(formula).fit_status
    )


@pytest.mark.parametrize("formula", [ONE, TWO])
def test_member_effects_are_the_same_with_keep(formula):
    kept, plain = _fit(formula, EVERYTHING[formula]), _fit(formula)
    for grouping in plain.random_effects:
        np.testing.assert_array_equal(kept.random_effects[grouping], plain.random_effects[grouping])


@pytest.mark.parametrize("formula", [ONE, TWO])
@pytest.mark.parametrize("field", BASIC_FIELDS)
def test_basic_diagnostics_are_the_same_with_keep(formula, field):
    kept, plain = _entries(_fit(formula, EVERYTHING[formula])), _entries(_fit(formula))
    for one, other in zip(kept, plain, strict=True):
        assert _same(getattr(one, field), getattr(other, field))


@pytest.mark.parametrize("field", PER_FEATURE[:4])
def test_estimates_of_a_fixed_effects_fit_are_the_same_with_keep(field):
    np.testing.assert_array_equal(
        getattr(_fit(FIXED_ONLY, tuple(STORED_ARRAYS)), field), getattr(_fit(FIXED_ONLY), field)
    )


# -----------------------------------------------------------------------------
# 5. How keep is given
# -----------------------------------------------------------------------------

WAYS = {
    "list": lambda: ["residuals", "fitted_values"],
    "tuple": lambda: ("residuals", "fitted_values"),
    "set": lambda: {"residuals", "fitted_values"},
    "other_order": lambda: ["fitted_values", "residuals"],
    "a_name_twice": lambda: ["residuals", "fitted_values", "residuals"],
}


@pytest.mark.parametrize("way", list(WAYS))
@pytest.mark.parametrize("field", STORED_ARRAYS)
def test_keep_is_a_set_of_names_however_it_is_given(way, field):
    expected = getattr(_fit(ONE, tuple(STORED_ARRAYS)), field)
    np.testing.assert_array_equal(getattr(_fit_models(ONE, WAYS[way]()), field), expected)


def test_one_name_can_be_given_as_text():
    fit = _fit_models(ONE, "residuals")
    np.testing.assert_array_equal(fit.residuals, _fit(ONE, ("residuals",)).residuals)
    assert fit.fitted_values is None


def test_one_diagnostics_name_can_be_given_as_text():
    fit = _fit_models(ONE, "diagnostics_path")
    assert all(entry.theta_path is not None for entry in _entries(fit))


def test_keep_given_is_not_changed():
    given = ["residuals", "fitted_values", "residuals"]
    _fit_models(ONE, given)
    assert given == ["residuals", "fitted_values", "residuals"]


# -----------------------------------------------------------------------------
# 6. What fit_models refuses
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["not_a_name", "Residuals", " residuals", "residual", "diagnostics", ""]
)
def test_name_that_is_not_known_is_refused(monkeypatch, name):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match="keep"):
        _fit_models(ONE, [name])


@pytest.mark.parametrize("valid", OF_FIT_MODELS)
def test_refusal_of_an_unknown_name_lists_the_names_keep_takes(monkeypatch, valid):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError) as caught:
        _fit_models(ONE, ["not_a_name"])
    assert "not_a_name" in str(caught.value)
    assert repr(valid) in str(caught.value)


def test_unknown_name_among_known_ones_is_refused(monkeypatch):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match="not_a_name"):
        _fit_models(ONE, ["residuals", "not_a_name"])


def test_unknown_name_given_as_text_is_refused_whole(monkeypatch):
    """One name as text is one name, not its letters."""
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match="'not_a_name'"):
        _fit_models(ONE, "not_a_name")


def test_random_effect_variances_are_not_available_yet(monkeypatch):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(NotImplementedError, match="random_effect_variances"):
        _fit_models(ONE, ["random_effect_variances"])


def test_random_effect_variances_are_refused_among_other_names(monkeypatch):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(NotImplementedError, match="random_effect_variances"):
        _fit_models(ONE, ["residuals", "random_effect_variances"])


@pytest.mark.parametrize("keep", [True, 3, 2.5, [3], ["residuals", None], [["residuals"]]])
def test_keep_that_is_not_names_is_refused(monkeypatch, keep):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(TypeError, match="names"):
        _fit_models(ONE, keep)


@pytest.mark.parametrize("name", DIAGNOSTICS)
def test_diagnostics_name_for_a_model_without_a_random_effect_is_refused(monkeypatch, name):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match="no random effect"):
        _fit_models(FIXED_ONLY, [name])


@pytest.mark.parametrize("name", DIAGNOSTICS)
def test_refusal_for_a_model_without_a_random_effect_names_what_was_asked(monkeypatch, name):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match=name):
        _fit_models(FIXED_ONLY, [name])


@pytest.mark.parametrize("name", DIAGNOSTICS)
def test_diagnostics_name_is_refused_when_cleaning_removed_the_random_effect(monkeypatch, name):
    """The model that is fitted decides, not the formula as written."""
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match="no random effect"):
        _fit_models(RANDOM_EFFECT_REMOVED, [name])


def test_refusal_after_cleaning_quotes_the_messages_of_the_design(monkeypatch):
    messages = _fit(RANDOM_EFFECT_REMOVED).design_messages
    assert len(messages) >= 1
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError) as caught:
        _fit_models(RANDOM_EFFECT_REMOVED, ["diagnostics_path"])
    for message in messages:
        assert message in str(caught.value)


def test_surface_for_two_random_effects_is_refused(monkeypatch):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match="diagnostics_surface"):
        _fit_models(TWO, ["diagnostics_surface"])


def test_refusal_of_the_surface_points_to_the_path(monkeypatch):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match="diagnostics_path"):
        _fit_models(TWO, ["diagnostics_surface"])


def test_surface_for_two_random_effects_is_refused_beside_the_path(monkeypatch):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match="2 random effects"):
        _fit_models(TWO, ["diagnostics_path", "diagnostics_surface"])


@pytest.mark.parametrize("field", STORED_ARRAYS)
def test_arrays_are_stored_for_a_model_without_a_random_effect(field):
    """Only the diagnostics need a random effect."""
    assert getattr(_fit(FIXED_ONLY, tuple(STORED_ARRAYS)), field) is not None


def test_fit_from_a_design_takes_keep():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = dp.build_design(ONE, _metadata())
        fit = dp.fit_models(
            _response(),
            design,
            gene_names=_genes(),
            n_jobs=1,
            show_progress=False,
            keep=["residuals"],
        )
    np.testing.assert_array_equal(fit.residuals, _fit(ONE, ("residuals",)).residuals)


def test_surface_from_a_design_of_two_random_effects_is_refused(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = dp.build_design(TWO, _metadata())
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match="diagnostics_surface"):
        dp.fit_models(_response(), design, show_progress=False, keep=["diagnostics_surface"])


# -----------------------------------------------------------------------------
# estimate_weights
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("formula", [ONE, TWO])
@pytest.mark.parametrize("field", PATH_FIELDS + SURFACE_FIELDS)
def test_weights_keep_no_path_and_no_surface_by_default(mode, formula, field):
    _weights_found, entries = _weights(mode, formula)
    assert all(getattr(entry, field) is None for entry in entries)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("formula", "n_random"), [(ONE, 1), (TWO, 2)])
def test_weights_keep_the_path(mode, formula, n_random):
    _weights_found, entries = _weights(mode, formula, ("diagnostics_path",))
    assert len(entries) == N_GENES
    for entry in entries:
        assert entry.theta_path is not None
        assert entry.theta_path.shape[1] == n_random
        assert entry.deviance_path.shape == (entry.theta_path.shape[0],)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("field", SURFACE_FIELDS)
def test_weights_keep_no_surface_with_the_path(mode, field):
    _weights_found, entries = _weights(mode, ONE, ("diagnostics_path",))
    assert all(getattr(entry, field) is None for entry in entries)


@pytest.mark.parametrize("mode", MODES)
def test_weights_keep_the_surface(mode):
    _weights_found, entries = _weights(mode, ONE, ("diagnostics_surface",))
    for entry in entries:
        assert entry.surface_thetas is not None
        assert entry.surface_thetas.shape == (100,)
        assert entry.surface_deviances.shape == (100,)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("field", PATH_FIELDS)
def test_weights_keep_no_path_with_the_surface(mode, field):
    _weights_found, entries = _weights(mode, ONE, ("diagnostics_surface",))
    assert all(getattr(entry, field) is None for entry in entries)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("field", PATH_FIELDS + SURFACE_FIELDS)
def test_weights_keep_the_path_and_the_surface_together(mode, field):
    _weights_found, entries = _weights(mode, ONE, tuple(DIAGNOSTICS))
    assert all(getattr(entry, field) is not None for entry in entries)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("formula", "keep"), [(ONE, tuple(DIAGNOSTICS)), (TWO, ("diagnostics_path",))]
)
def test_weights_are_the_same_with_keep(mode, formula, keep):
    kept, _entries_kept = _weights(mode, formula, keep)
    plain, _entries_plain = _weights(mode, formula)
    np.testing.assert_array_equal(kept, plain)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("field", BASIC_FIELDS)
def test_basic_diagnostics_of_the_weights_are_the_same_with_keep(mode, field):
    _weights_kept, kept = _weights(mode, ONE, tuple(DIAGNOSTICS))
    _weights_plain, plain = _weights(mode, ONE)
    for one, other in zip(kept, plain, strict=True):
        assert _same(getattr(one, field), getattr(other, field))


@pytest.mark.parametrize("mode", MODES)
def test_weights_take_one_name_as_text(mode):
    _weights_found, entries = mode(ONE, keep="diagnostics_path")
    assert all(entry.theta_path is not None for entry in entries)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("keep", [None, []])
def test_weights_keep_nothing_for_none_and_an_empty_keep(mode, keep):
    _weights_found, entries = mode(ONE, keep=keep)
    assert all(entry.theta_path is None for entry in entries)
    assert all(entry.surface_thetas is None for entry in entries)


@pytest.mark.parametrize("mode", MODES)
def test_path_of_the_weights_fit_is_the_path_of_the_same_fit_by_fit_models(mode):
    """
    The first fit of estimate_weights is an unweighted fit of the same model,
    so its path is that of fit_models without weights.
    """
    _weights_found, entries = _weights(mode, ONE, ("diagnostics_path",))
    for one, other in zip(entries, _entries(_fit(ONE, ("diagnostics_path",))), strict=True):
        np.testing.assert_array_equal(one.theta_path, other.theta_path)


# What estimate_weights refuses


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("argument", ["diagnostics_surface", "diagnostics_path"])
@pytest.mark.parametrize("value", [True, False])
def test_weights_no_longer_take_the_two_arguments(mode, argument, value):
    with pytest.raises(TypeError, match=argument):
        mode(ONE, **{argument: value})


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", STORED_ARRAYS)
def test_weights_refuse_the_names_of_the_stored_arrays(monkeypatch, mode, name):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match="fit_models"):
        mode(ONE, keep=[name])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("valid", DIAGNOSTICS)
def test_weights_refusal_of_a_stored_array_lists_the_names_keep_takes(monkeypatch, mode, valid):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError) as caught:
        mode(ONE, keep=["residuals"])
    assert "'residuals'" in str(caught.value)
    assert repr(valid) in str(caught.value)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", ["not_a_name", "random_effect_variances"])
def test_weights_refuse_a_name_they_do_not_know(monkeypatch, mode, name):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match=name):
        mode(ONE, keep=[name])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("valid", DIAGNOSTICS)
def test_weights_refusal_of_an_unknown_name_lists_the_names_keep_takes(monkeypatch, mode, valid):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError) as caught:
        mode(ONE, keep=["not_a_name"])
    assert repr(valid) in str(caught.value)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("stored", STORED_ARRAYS)
def test_weights_refusal_of_an_unknown_name_does_not_offer_the_stored_arrays(
    monkeypatch, mode, stored
):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError) as caught:
        mode(ONE, keep=["not_a_name"])
    assert repr(stored) not in str(caught.value)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("keep", [True, 3, [3]])
def test_weights_refuse_a_keep_that_is_not_names(monkeypatch, mode, keep):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(TypeError, match="names"):
        mode(ONE, keep=keep)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", DIAGNOSTICS)
@pytest.mark.parametrize("formula", [FIXED_ONLY, RANDOM_EFFECT_REMOVED])
def test_weights_refuse_a_diagnostics_name_without_a_random_effect(
    monkeypatch, mode, name, formula
):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match="no random effect"):
        mode(formula, keep=[name])


@pytest.mark.parametrize("mode", MODES)
def test_weights_refuse_the_surface_for_two_random_effects(monkeypatch, mode):
    _refuse_to_fit(monkeypatch)
    with pytest.raises(ValueError, match="2 random effects"):
        mode(TWO, keep=["diagnostics_surface"])


def test_an_anndata_is_not_changed_when_keep_is_refused():
    pb = _anndata()
    with pytest.raises(ValueError):
        dp.estimate_weights(pb, ONE, quiet=True, keep=["not_a_name"])
    assert "weights" not in pb.layers
    assert "voom_info" not in pb.uns


# -----------------------------------------------------------------------------
# 7. The stored arrays afterwards
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("field", STORED_ARRAYS)
def test_stored_arrays_are_the_same_after_ebayes(field):
    fit = _fit(TWO, tuple(STORED_ARRAYS))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        moderated = dp.ebayes(fit)
    np.testing.assert_array_equal(getattr(moderated, field), getattr(fit, field))


def test_path_is_still_there_after_ebayes():
    fit = _fit(ONE, ("diagnostics_path",))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        moderated = dp.ebayes(fit)
    assert all(entry.theta_path is not None for entry in _entries(moderated))


WRONG_SHAPES = {
    "samples_by_features": (N_SAMPLES, N_GENES),
    "one_feature_short": (N_GENES - 1, N_SAMPLES),
    "one_sample_short": (N_GENES, N_SAMPLES - 1),
    "one_feature_only": (N_SAMPLES,),
}


@pytest.mark.parametrize("field", STORED_ARRAYS)
@pytest.mark.parametrize("shape", list(WRONG_SHAPES))
def test_fit_object_refuses_a_stored_array_of_the_wrong_shape(field, shape):
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(_fit(ONE), **{field: np.zeros(WRONG_SHAPES[shape])})


@pytest.mark.parametrize("field", STORED_ARRAYS)
def test_fit_object_takes_a_stored_array_of_the_right_shape(field):
    fit = dataclasses.replace(_fit(ONE), **{field: np.zeros((N_GENES, N_SAMPLES))})
    assert getattr(fit, field).shape == (N_GENES, N_SAMPLES)
