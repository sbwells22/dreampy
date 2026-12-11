"""
The Satterthwaite fall-back of the Kenward-Roger path is computed only for a
feature that needs it.

With Kenward-Roger as the method, a feature the adjustment is applied to gets
its standard errors and degrees of freedom from the adjustment. A feature it
is not applied to falls back to Satterthwaite, and says so in
ddf_method_used. The Satterthwaite calculation used to be made for every
feature and thrown away where the adjustment succeeded; it costs many times
what the adjustment costs at the sample sizes where Kenward-Roger is the
default.

A feature falls back when the adjustment reports that it failed, when it
raises, when the Kenward-Roger module is not available, and for every feature
of a fit by maximum likelihood, for which the adjustment is not defined.

The rules tested here:

    1. Under Kenward-Roger, fit_lmm is not asked for the Satterthwaite
       degrees of freedom, and the Satterthwaite calculation is not made for
       a feature the adjustment is applied to.
    2. It is made once for a feature that falls back, in each of the four
       cases, and for no other feature.
    3. A feature that falls back has what the same feature has in a fit by
       Satterthwaite, to the last bit: degrees of freedom, standard
       deviations, covariance matrix, and the four counts of the calculation
       in its diagnostics.
    4. A feature the adjustment is applied to has None for those four
       counts: the calculation they describe was not made. The rest of its
       diagnostics are those of the fit.
    5. A fall-back calculation that raises gives NaN degrees of freedom and
       a warning, and leaves the rest of the feature.
    6. A fit that did not converge gets neither the adjustment nor the
       calculation.
    7. With Satterthwaite as the method, and with no method, nothing changes:
       fit_lmm is asked as before.
    8. A value of satterthwaite_eps passed through fit_gene reaches the
       fall-back.

The fitting functions are wrapped, not replaced, unless a rule needs a
failure: each wrapper records and then calls the real function. The wrappers
exist in this process only, so every fit here uses one job.

Not covered here: that a feature the adjustment is applied to has the numbers
it had before this change, which needs the code before it and was checked by
comparing old with new; the time saved; contrasts, which Kenward-Roger does
not take yet.
"""

import dataclasses
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy import fitting
from dreampy.de_types import FitStatus

SEED = 11
N_FEATURES = 6
MARKED = 2  # the feature that is interfered with
N_DONORS = 8  # two samples each: 16 samples, where "adaptive" is Kenward-Roger
MIXED = "~ condition + (1|donor)"
TWO_EFFECTS = "~ condition + (1|donor) + (1|batch)"
COUNTS = ["hessian_negative", "hessian_near_zero", "df_not_computed", "df_at_lower_limit"]
SAME_AS_SATTERTHWAITE = ["df_resid_test", "stdev_unscaled", "cov_unscaled", "coefficients", "sigma"]

needs_kenward_roger = pytest.mark.skipif(
    not fitting.KENWARD_ROGER_AVAILABLE, reason="the Kenward-Roger module is not available"
)


# =============================================================================
# The data
# =============================================================================


def _metadata():
    n_samples = 2 * N_DONORS
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], N_DONORS),
            "donor": np.repeat([f"d{i:02d}" for i in range(N_DONORS)], 2),
            "batch": np.tile(["x", "x", "y", "y", "z", "z", "x", "y"], 2),
        },
        index=[f"s{i:02d}" for i in range(n_samples)],
    )


def _names():
    return np.array([f"f{i:02d}" for i in range(N_FEATURES)])


def _expression():
    """Features by samples, with a donor effect in every feature."""
    rng = np.random.default_rng(SEED)
    donor = np.repeat(rng.normal(0.0, 0.6, size=(N_FEATURES, N_DONORS)), 2, axis=1)
    noise = rng.normal(0.0, 0.3, size=(N_FEATURES, 2 * N_DONORS))
    return rng.uniform(3.0, 9.0, size=(N_FEATURES, 1)) + donor + noise


def _weights():
    return np.random.default_rng(SEED + 1).uniform(0.5, 2.5, size=(N_FEATURES, 2 * N_DONORS))


def _fit(ddf="Kenward-Roger", formula=MIXED, weighted=False, reml=True):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dp.fit_models(
            _expression(),
            formula,
            _metadata(),
            weights=_weights() if weighted else None,
            gene_names=_names(),
            ddf=ddf,
            reml=reml,
            n_jobs=1,
            show_progress=False,
        )


def _fit_and_warnings(**settings):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = dp.fit_models(
            _expression(),
            MIXED,
            _metadata(),
            gene_names=_names(),
            n_jobs=1,
            show_progress=False,
            **settings,
        )
    return fit, [str(w.message) for w in caught]


def _counts(fit, feature):
    record = fit.diagnostics[_names()[feature]]
    return [getattr(record, name) for name in COUNTS]


# =============================================================================
# Recorders and stand-ins
# =============================================================================


@pytest.fixture
def satterthwaite_asked(monkeypatch):
    """For each call of fit_lmm, whether it was told to compute Satterthwaite."""
    asked = []
    real = fitting.fit_lmm
    default = inspect.signature(real).parameters["compute_satterthwaite"].default

    def recording(*args, **kwargs):
        asked.append(kwargs.get("compute_satterthwaite", default))
        return real(*args, **kwargs)

    monkeypatch.setattr(fitting, "fit_lmm", recording)
    return asked


@pytest.fixture
def calculations(monkeypatch):
    """The response of each feature the Satterthwaite calculation is made for."""
    made = []
    real = fitting._satterthwaite_df_and_hessian_counts

    def recording(*args, **kwargs):
        made.append(np.array(kwargs["y"], dtype=float))
        return real(*args, **kwargs)

    monkeypatch.setattr(fitting, "_satterthwaite_df_and_hessian_counts", recording)
    return made


def _features_of(calculations):
    """Which features the recorded calculations were for, in the order made."""
    expression = _expression()
    return [int(np.argmin(np.abs(expression - y).sum(axis=1))) for y in calculations]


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


def _module_not_available(monkeypatch):
    monkeypatch.setattr(fitting, "KENWARD_ROGER_AVAILABLE", False)


def _calculation_raises(monkeypatch):
    def stand_in(*args, **kwargs):
        raise RuntimeError("no calculation")

    monkeypatch.setattr(fitting, "_satterthwaite_df_and_hessian_counts", stand_in)


def _not_converging(monkeypatch, feature):
    real = fitting.fit_lmm
    marked = _expression()[feature]

    def stand_in(*args, **kwargs):
        result = real(*args, **kwargs)
        if np.allclose(np.asarray(kwargs["y"], dtype=float), marked):
            result = dataclasses.replace(result, converged=False)
        return result

    monkeypatch.setattr(fitting, "fit_lmm", stand_in)


# The three ways one feature can fall back, and the label each leaves
ONE_FEATURE = {
    "reported as failed": (_adjustment_fails_for, "Satterthwaite (KR fallback: stand-in)"),
    "raises": (_adjustment_raises_for, "Satterthwaite (KR error: stand-in)"),
}


# =============================================================================
# 1. No Satterthwaite calculation where the adjustment is applied
# =============================================================================


@needs_kenward_roger
@pytest.mark.parametrize("ddf", ["Kenward-Roger", "adaptive"])
def test_the_adjustment_is_applied_to_every_feature_here(ddf):
    fit = _fit(ddf)
    assert list(fit.ddf_method_used) == ["Kenward-Roger"] * N_FEATURES
    assert np.all(np.isfinite(fit.df_resid_test))


@pytest.mark.parametrize("ddf", ["Kenward-Roger", "adaptive"])
def test_fit_lmm_is_not_asked_for_satterthwaite_under_kenward_roger(ddf, satterthwaite_asked):
    _fit(ddf)
    assert satterthwaite_asked == [False] * N_FEATURES


@needs_kenward_roger
@pytest.mark.parametrize("ddf", ["Kenward-Roger", "adaptive"])
@pytest.mark.parametrize("formula", [MIXED, TWO_EFFECTS], ids=["one effect", "two effects"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_no_satterthwaite_calculation_where_the_adjustment_is_applied(
    weighted, formula, ddf, calculations
):
    fit = _fit(ddf, formula=formula, weighted=weighted)
    assert list(fit.ddf_method_used) == ["Kenward-Roger"] * N_FEATURES
    assert calculations == []


# =============================================================================
# 2. One calculation for a feature that falls back, and for no other
# =============================================================================


@needs_kenward_roger
@pytest.mark.parametrize("case", list(ONE_FEATURE))
def test_the_marked_feature_falls_back_and_says_why(monkeypatch, case):
    interfere, label = ONE_FEATURE[case]
    interfere(monkeypatch, MARKED)
    used = list(_fit().ddf_method_used)
    assert used[MARKED] == label
    del used[MARKED]
    assert used == ["Kenward-Roger"] * (N_FEATURES - 1)


@needs_kenward_roger
@pytest.mark.parametrize("case", list(ONE_FEATURE))
def test_the_calculation_is_made_once_and_for_the_feature_that_falls_back(
    monkeypatch, case, calculations
):
    ONE_FEATURE[case][0](monkeypatch, MARKED)
    _fit()
    assert _features_of(calculations) == [MARKED]


def test_without_the_module_every_feature_falls_back(monkeypatch):
    _module_not_available(monkeypatch)
    assert list(_fit().ddf_method_used) == ["Satterthwaite (KR unavailable)"] * N_FEATURES


def test_without_the_module_the_calculation_is_made_once_for_each_feature(
    monkeypatch, calculations
):
    _module_not_available(monkeypatch)
    _fit()
    assert _features_of(calculations) == list(range(N_FEATURES))


@needs_kenward_roger
def test_by_maximum_likelihood_every_feature_falls_back():
    used = list(_fit(reml=False).ddf_method_used)
    assert all(label.startswith("Satterthwaite (KR fallback:") for label in used)
    assert all("REML" in label for label in used)


@needs_kenward_roger
def test_by_maximum_likelihood_the_calculation_is_made_once_for_each_feature(calculations):
    _fit(reml=False)
    assert _features_of(calculations) == list(range(N_FEATURES))


# =============================================================================
# 3. A feature that falls back has what Satterthwaite gives it
# =============================================================================


@needs_kenward_roger
@pytest.mark.parametrize("field", SAME_AS_SATTERTHWAITE)
@pytest.mark.parametrize("case", list(ONE_FEATURE))
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_a_feature_that_falls_back_has_the_satterthwaite_values(monkeypatch, weighted, case, field):
    direct = getattr(_fit("Satterthwaite", weighted=weighted), field)[MARKED]
    ONE_FEATURE[case][0](monkeypatch, MARKED)
    fallen = getattr(_fit(weighted=weighted), field)[MARKED]
    assert np.all(np.isfinite(direct))
    np.testing.assert_array_equal(fallen, direct)


@needs_kenward_roger
@pytest.mark.parametrize("case", list(ONE_FEATURE))
def test_a_feature_that_falls_back_has_the_satterthwaite_counts(monkeypatch, case):
    direct = _counts(_fit("Satterthwaite"), MARKED)
    ONE_FEATURE[case][0](monkeypatch, MARKED)
    assert direct == [0, 0, 0, 0]
    assert _counts(_fit(), MARKED) == direct


@pytest.mark.parametrize("field", SAME_AS_SATTERTHWAITE)
@pytest.mark.parametrize("formula", [MIXED, TWO_EFFECTS], ids=["one effect", "two effects"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_without_the_module_the_fit_is_the_satterthwaite_fit(monkeypatch, weighted, formula, field):
    direct = getattr(_fit("Satterthwaite", formula=formula, weighted=weighted), field)
    _module_not_available(monkeypatch)
    fallen = getattr(_fit(formula=formula, weighted=weighted), field)
    np.testing.assert_array_equal(fallen, direct)


def test_without_the_module_every_feature_has_the_satterthwaite_counts(monkeypatch):
    direct = _fit("Satterthwaite")
    _module_not_available(monkeypatch)
    fallen = _fit()
    for feature in range(N_FEATURES):
        assert _counts(fallen, feature) == _counts(direct, feature)
        assert None not in _counts(fallen, feature)


@needs_kenward_roger
@pytest.mark.parametrize("field", SAME_AS_SATTERTHWAITE)
def test_by_maximum_likelihood_the_fit_is_the_satterthwaite_fit(field):
    direct = getattr(_fit("Satterthwaite", reml=False), field)
    np.testing.assert_array_equal(getattr(_fit(reml=False), field), direct)


@needs_kenward_roger
def test_the_other_features_are_not_changed_by_one_that_falls_back(monkeypatch):
    clean = _fit()
    _adjustment_fails_for(monkeypatch, MARKED)
    fit = _fit()
    others = np.arange(N_FEATURES) != MARKED
    for field in ("df_resid_test", "stdev_unscaled", "cov_unscaled"):
        np.testing.assert_array_equal(getattr(fit, field)[others], getattr(clean, field)[others])


@needs_kenward_roger
def test_a_fall_back_is_not_the_adjusted_fit(monkeypatch):
    # so that the comparisons above could tell the two apart
    adjusted = _fit(weighted=True)
    _adjustment_fails_for(monkeypatch, MARKED)
    fallen = _fit(weighted=True)
    assert not np.array_equal(fallen.df_resid_test[MARKED], adjusted.df_resid_test[MARKED])


# =============================================================================
# 4. The counts of a feature the adjustment is applied to
# =============================================================================


@needs_kenward_roger
@pytest.mark.parametrize("name", COUNTS)
@pytest.mark.parametrize("ddf", ["Kenward-Roger", "adaptive"])
def test_a_feature_the_adjustment_is_applied_to_has_no_count(ddf, name):
    fit = _fit(ddf)
    assert [getattr(fit.diagnostics[gene], name) for gene in _names()] == [None] * N_FEATURES


@needs_kenward_roger
@pytest.mark.parametrize("name", ["theta_optimal", "n_feval", "exit_flags", "convergence_reason"])
def test_the_rest_of_the_diagnostics_are_those_of_the_fit(name):
    adjusted, direct = _fit(), _fit("Satterthwaite")
    for gene in _names():
        ours = getattr(adjusted.diagnostics[gene], name)
        theirs = getattr(direct.diagnostics[gene], name)
        np.testing.assert_array_equal(np.asarray(ours), np.asarray(theirs))


@needs_kenward_roger
def test_a_feature_that_falls_back_keeps_the_rest_of_its_diagnostics(monkeypatch):
    direct = _fit("Satterthwaite").diagnostics[_names()[MARKED]]
    _adjustment_fails_for(monkeypatch, MARKED)
    fallen = _fit().diagnostics[_names()[MARKED]]
    np.testing.assert_array_equal(fallen.theta_optimal, direct.theta_optimal)
    assert fallen.n_feval == direct.n_feval
    assert fallen.exit_flags == direct.exit_flags


@needs_kenward_roger
def test_only_the_feature_that_falls_back_has_counts(monkeypatch):
    _adjustment_fails_for(monkeypatch, MARKED)
    fit = _fit()
    for feature in range(N_FEATURES):
        expected = [0, 0, 0, 0] if feature == MARKED else [None] * 4
        assert _counts(fit, feature) == expected


# =============================================================================
# 5. A fall-back calculation that raises
# =============================================================================


def test_a_fall_back_that_raises_gives_nan_degrees_of_freedom(monkeypatch):
    _module_not_available(monkeypatch)
    _calculation_raises(monkeypatch)
    fit = _fit()
    assert fit.df_resid_test.shape == (N_FEATURES, 2)
    assert np.all(np.isnan(fit.df_resid_test))


def test_a_fall_back_that_raises_warns_with_the_reason(monkeypatch):
    _module_not_available(monkeypatch)
    _calculation_raises(monkeypatch)
    texts = _fit_and_warnings(ddf="Kenward-Roger")[1]
    assert any("Satterthwaite" in text and "no calculation" in text for text in texts)


@pytest.mark.parametrize("field", ["coefficients", "stdev_unscaled", "sigma", "cov_unscaled"])
def test_a_fall_back_that_raises_leaves_the_rest_of_the_feature(monkeypatch, field):
    direct = getattr(_fit("Satterthwaite"), field)
    _module_not_available(monkeypatch)
    _calculation_raises(monkeypatch)
    fit = _fit()
    assert np.all(np.asarray(fit.fit_status) != FitStatus.FAILED)
    np.testing.assert_array_equal(getattr(fit, field), direct)


def test_a_fall_back_that_raises_has_no_counts(monkeypatch):
    _module_not_available(monkeypatch)
    _calculation_raises(monkeypatch)
    assert _counts(_fit(), MARKED) == [None] * 4


def test_fit_models_counts_the_features_whose_fall_back_raised(monkeypatch):
    _module_not_available(monkeypatch)
    _calculation_raises(monkeypatch)
    texts = _fit_and_warnings(ddf="Kenward-Roger")[1]
    assert any(f"{N_FEATURES} of {N_FEATURES} features have" in text for text in texts)


@needs_kenward_roger
def test_a_failing_calculation_does_not_touch_a_feature_the_adjustment_is_applied_to(monkeypatch):
    clean = _fit()
    _calculation_raises(monkeypatch)
    fit, texts = _fit_and_warnings(ddf="Kenward-Roger")
    np.testing.assert_array_equal(fit.df_resid_test, clean.df_resid_test)
    assert not any("Satterthwaite" in text for text in texts)


# =============================================================================
# 6. A fit that did not converge
# =============================================================================


def test_a_fit_that_did_not_converge_gets_no_calculation(monkeypatch, calculations):
    _module_not_available(monkeypatch)
    _not_converging(monkeypatch, MARKED)
    fit = _fit()
    assert fit.fit_status[MARKED] == FitStatus.FAILED
    assert MARKED not in _features_of(calculations)
    assert len(calculations) == N_FEATURES - 1


@needs_kenward_roger
def test_a_fit_that_did_not_converge_gets_no_adjustment(monkeypatch):
    calls = []
    real = fitting.compute_kr_adjustment

    def recording(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(fitting, "compute_kr_adjustment", recording)
    _not_converging(monkeypatch, MARKED)
    fit = _fit()
    assert fit.ddf_method_used[MARKED] is None
    assert len(calls) == N_FEATURES - 1


# =============================================================================
# 7. Satterthwaite as the method, and no method
# =============================================================================


def test_fit_lmm_is_still_asked_for_satterthwaite_where_it_is_the_method(satterthwaite_asked):
    _fit("Satterthwaite")
    assert satterthwaite_asked == [True] * N_FEATURES


def test_fit_lmm_is_still_asked_for_nothing_without_a_method(satterthwaite_asked):
    _fit(None)
    assert satterthwaite_asked == [False] * N_FEATURES


def test_one_calculation_for_each_feature_where_satterthwaite_is_the_method(calculations):
    _fit("Satterthwaite")
    assert _features_of(calculations) == list(range(N_FEATURES))


@pytest.mark.parametrize("name", COUNTS)
def test_a_satterthwaite_feature_still_has_its_counts(name):
    fit = _fit("Satterthwaite")
    assert [getattr(fit.diagnostics[gene], name) for gene in _names()] == [0] * N_FEATURES


# =============================================================================
# 8. satterthwaite_eps reaches the fall-back
# =============================================================================


def _design():
    design = dp.build_design(MIXED, _metadata())
    return np.array(design.X), np.array(design.Z), list(design.block_sizes)


def _eps_received(monkeypatch, **settings):
    received = []
    real = fitting._satterthwaite_df_and_hessian_counts

    def recording(*args, **kwargs):
        received.append(kwargs.get("eps"))
        return real(*args, **kwargs)

    monkeypatch.setattr(fitting, "_satterthwaite_df_and_hessian_counts", recording)
    _module_not_available(monkeypatch)
    X, Z, block_sizes = _design()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitting.fit_gene(
            _expression()[0], X, Z, block_sizes, reml=True, ddf="Kenward-Roger", **settings
        )
    return received


def test_the_fall_back_uses_the_default_step_of_fit_lmm(monkeypatch):
    default = inspect.signature(fitting.fit_lmm).parameters["satterthwaite_eps"].default
    assert _eps_received(monkeypatch) == [default]


def test_the_fall_back_uses_a_step_passed_through_fit_gene(monkeypatch):
    assert _eps_received(monkeypatch, satterthwaite_eps=3e-4) == [3e-4]


def test_fit_gene_falls_back_to_the_values_of_a_satterthwaite_fit(monkeypatch):
    X, Z, block_sizes = _design()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        direct = fitting.fit_gene(
            _expression()[0], X, Z, block_sizes, reml=True, ddf="Satterthwaite"
        )
        _module_not_available(monkeypatch)
        fallen = fitting.fit_gene(
            _expression()[0], X, Z, block_sizes, reml=True, ddf="Kenward-Roger"
        )
    assert fallen.ddf_method == "Satterthwaite (KR unavailable)"
    np.testing.assert_array_equal(fallen.df_test, direct.df_test)
    np.testing.assert_array_equal(fallen.stdev_unscaled, direct.stdev_unscaled)
