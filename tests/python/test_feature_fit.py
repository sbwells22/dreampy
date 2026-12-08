"""
The result of fitting one feature.

fit_gene() and fit_genes_parallel() return a FeatureFit for each feature: a
typed result with named fields, in place of a dictionary whose keys were a
convention. A feature need not be a gene.

The fields:

    coefficients       the fixed-effect coefficients, one per design column
    stdev_unscaled     their standard errors divided by sigma
    sigma              the residual standard deviation
    df_resid           the residual degrees of freedom
    converged          whether the fit converged
    message            the optimiser's message; None for a fixed-effects fit
    ave_expr           the mean of the response

    theta, sigma_u     per grouping variable; None for a fixed-effects fit
    hit_boundary       per grouping variable, whether its theta is at zero
    at_boundary        whether any is

    df_test            degrees of freedom for testing each coefficient, and
    ddf_method         the method that produced them; None when not computed
    fitted_values      one per sample
    diagnostics        the record of the optimiser's run; None for a
                       fixed-effects fit
    error              the text of an error the fitter raised; None otherwise
    low_df             set by fit_models() for a fit it sets aside

    cov_unscaled, random_effects, residuals, random_effect_variances
                       reserved; filled by later work

The rules tested here:

    1. Both functions return FeatureFit, and it is not read by key.
    2. A fixed-effects fit holds the least-squares answer, worked out here
       without dreampy.
    3. A mixed-model fit holds its variance parameters by grouping variable,
       and its test degrees of freedom when they were asked for.
    4. fit_gene() does not decide that a fit failed. A fit that did not
       converge comes back with converged False, with what the fitter
       produced and with the record of the optimiser's run. Only a fit that
       raised an error comes back without numbers, and it carries the error.
    5. The fit object decides, in one place. A fit that did not converge is
       FAILED with the message "Fit did not converge", every statistic NaN,
       and its optimiser record kept. The other features are untouched.
    6. A result in the old dictionary form is converted by
       FeatureFit.from_dict(), the one place that knows the old keys, and a
       fit object assembled from dictionaries equals one assembled from the
       converted results in every field.
    7. estimate_weights() reports NaN variance parameters for a feature
       whose first fit did not converge, and gives it no weights.

A fit is made not to converge by a stand-in for fit_lmm that runs the real
fit and then reports it as not converged, for one marked feature. A fit is
made to raise in the same way.

Not covered here: Kenward-Roger; the values of a mixed-model fit, which the
reference tests compare with R; worker processes, which another file covers.
"""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy import de_types, fitting
from dreampy.de_types import FitStatus, create_de_fit_from_results

SEED = 11
N_DONORS = 12
N_SAMPLES = 2 * N_DONORS
N_FEATURES = 8
MARKED = 3  # the feature whose fit is interfered with

MIXED = "~ condition + (1|donor)"
FIXED = "~ condition"
KINDS = [FIXED, MIXED]
KIND_IDS = ["fixed", "mixed"]

RTOL = 1e-10
ERROR_TEXT = "singular matrix"

RESERVED = ["cov_unscaled", "random_effects", "residuals", "random_effect_variances"]


# -----------------------------------------------------------------------------
# The data
# -----------------------------------------------------------------------------


def _metadata():
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], N_DONORS),
            "donor": np.repeat([f"d{i:02d}" for i in range(N_DONORS)], 2),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )


def _names():
    return np.array([f"f{i:02d}" for i in range(N_FEATURES)])


def _expression():
    """Features by samples, with a donor effect in every feature."""
    rng = np.random.default_rng(SEED)
    donor = np.repeat(rng.normal(0.0, 0.6, size=(N_FEATURES, N_DONORS)), 2, axis=1)
    noise = rng.normal(0.0, 0.3, size=(N_FEATURES, N_SAMPLES))
    return rng.uniform(3.0, 9.0, size=(N_FEATURES, 1)) + donor + noise


def _design(formula):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dp.build_design(formula, _metadata())


def _fit_gene(formula, feature=0, ddf="Satterthwaite"):
    design = _design(formula)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting.fit_gene(
            y=_expression()[feature],
            X=np.asarray(design.X, dtype=float),
            Z=None if design.Z is None else np.asarray(design.Z, dtype=float),
            block_sizes=None if design.block_sizes is None else list(design.block_sizes),
            re_names=None if design.grouping_names is None else list(design.grouping_names),
            reml=True,
            ddf=ddf,
        )


def _fit_genes(formula, ddf="Satterthwaite"):
    design = _design(formula)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting.fit_genes_parallel(
            Y=_expression(),
            X=np.asarray(design.X, dtype=float),
            Z=None if design.Z is None else np.asarray(design.Z, dtype=float),
            block_sizes=None if design.block_sizes is None else list(design.block_sizes),
            re_names=None if design.grouping_names is None else list(design.grouping_names),
            reml=True,
            n_jobs=1,
            verbose=False,
            ddf=ddf,
        )


def _fit_models():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting.fit_models(
            _expression(),
            MIXED,
            _metadata(),
            gene_names=_names(),
            ddf="Satterthwaite",
            n_jobs=1,
            show_progress=False,
        )


def _least_squares():
    """The fixed-effects fit of feature 0, worked out with numpy alone."""
    X = np.column_stack([np.ones(N_SAMPLES), np.tile([0.0, 1.0], N_DONORS)])
    y = _expression()[0]
    coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ coefficients
    df = N_SAMPLES - X.shape[1]
    return {
        "coefficients": coefficients,
        "stdev_unscaled": np.sqrt(np.diag(np.linalg.inv(X.T @ X))),
        "sigma": np.sqrt(residual @ residual / df),
        "df_resid": float(df),
        "ave_expr": y.mean(),
        "fitted_values": X @ coefficients,
    }


# -----------------------------------------------------------------------------
# Stand-ins for fit_lmm
# -----------------------------------------------------------------------------


def _is_marked(y):
    return np.allclose(np.asarray(y, dtype=float), _expression()[MARKED])


@pytest.fixture
def not_converging(monkeypatch):
    """fit_lmm fits the marked feature and then reports it as not converged."""
    real = fitting.fit_lmm

    def stand_in(*args, **kwargs):
        result = real(*args, **kwargs)
        if _is_marked(kwargs["y"]):
            result = dataclasses.replace(result, converged=False)
        return result

    monkeypatch.setattr(fitting, "fit_lmm", stand_in)


@pytest.fixture
def raising(monkeypatch):
    """fit_lmm raises for the marked feature."""
    real = fitting.fit_lmm

    def stand_in(*args, **kwargs):
        if _is_marked(kwargs["y"]):
            raise np.linalg.LinAlgError(ERROR_TEXT)
        return real(*args, **kwargs)

    monkeypatch.setattr(fitting, "fit_lmm", stand_in)


# -----------------------------------------------------------------------------
# 1. Both functions return FeatureFit, and it is not read by key
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("formula", KINDS, ids=KIND_IDS)
def test_fit_gene_returns_a_feature_fit(formula):
    assert isinstance(_fit_gene(formula), de_types.FeatureFit)


@pytest.mark.parametrize("formula", KINDS, ids=KIND_IDS)
def test_fit_genes_parallel_returns_one_feature_fit_per_feature(formula):
    results = _fit_genes(formula)
    assert len(results) == N_FEATURES
    assert all(isinstance(result, de_types.FeatureFit) for result in results)


@pytest.mark.parametrize("formula", KINDS, ids=KIND_IDS)
def test_fit_genes_parallel_gives_what_fit_gene_gives(formula):
    one = _fit_gene(formula, feature=MARKED)
    many = _fit_genes(formula)
    np.testing.assert_array_equal(many[MARKED].coefficients, one.coefficients)


@pytest.mark.parametrize("formula", KINDS, ids=KIND_IDS)
def test_result_is_not_read_by_key(formula):
    result = _fit_gene(formula)
    assert isinstance(result, de_types.FeatureFit)
    with pytest.raises(TypeError):
        result["sigma"]


def test_feature_fit_is_exported():
    assert dp.FeatureFit is de_types.FeatureFit


@pytest.mark.parametrize("name", RESERVED)
def test_reserved_field_exists(name):
    assert name in {field.name for field in dataclasses.fields(de_types.FeatureFit)}


# -----------------------------------------------------------------------------
# 2. A fixed-effects fit holds the least-squares answer
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["coefficients", "stdev_unscaled", "sigma", "df_resid", "ave_expr", "fitted_values"],
)
def test_fixed_effects_fit_holds_the_least_squares_answer(name):
    result = _fit_gene(FIXED)
    np.testing.assert_allclose(getattr(result, name), _least_squares()[name], rtol=RTOL)


def test_fixed_effects_fit_converged():
    assert _fit_gene(FIXED).converged is True


@pytest.mark.parametrize(
    "name",
    [
        "message",
        "theta",
        "sigma_u",
        "hit_boundary",
        "df_test",
        "ddf_method",
        "diagnostics",
        "error",
    ],
)
def test_fixed_effects_fit_has_no_mixed_model_field(name):
    assert getattr(_fit_gene(FIXED), name) is None


def test_fixed_effects_fit_is_not_at_the_boundary():
    assert _fit_gene(FIXED).at_boundary is False


def test_fixed_effects_fit_is_not_set_aside():
    assert _fit_gene(FIXED).low_df is False


# -----------------------------------------------------------------------------
# 3. A mixed-model fit
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["coefficients", "stdev_unscaled", "df_test"])
def test_mixed_fit_has_one_value_per_coefficient(name):
    values = getattr(_fit_gene(MIXED), name)
    assert values.shape == (2,)
    assert np.isfinite(values).all()


@pytest.mark.parametrize("name", ["sigma", "df_resid", "ave_expr"])
def test_mixed_fit_has_a_finite_number(name):
    value = getattr(_fit_gene(MIXED), name)
    assert np.ndim(value) == 0
    assert np.isfinite(value)


def test_mixed_fit_has_one_fitted_value_per_sample():
    assert _fit_gene(MIXED).fitted_values.shape == (N_SAMPLES,)


def test_mixed_fit_converged():
    assert _fit_gene(MIXED).converged is True


@pytest.mark.parametrize("name", ["theta", "sigma_u", "hit_boundary"])
def test_mixed_fit_names_its_variance_parameters_by_grouping_variable(name):
    assert list(getattr(_fit_gene(MIXED), name)) == ["donor"]


def test_mixed_fit_sigma_u_is_theta_times_sigma():
    result = _fit_gene(MIXED)
    np.testing.assert_allclose(result.sigma_u["donor"], result.theta["donor"] * result.sigma)


def test_mixed_fit_with_a_donor_effect_is_not_at_the_boundary():
    result = _fit_gene(MIXED)
    assert result.theta["donor"] > 0
    assert result.hit_boundary["donor"] is False
    assert result.at_boundary is False


def test_mixed_fit_names_its_method_for_the_degrees_of_freedom():
    assert _fit_gene(MIXED).ddf_method == "Satterthwaite"


@pytest.mark.parametrize("name", ["df_test", "ddf_method"])
def test_mixed_fit_without_test_degrees_of_freedom(name):
    assert getattr(_fit_gene(MIXED, ddf=None), name) is None


def test_mixed_fit_keeps_the_record_of_the_optimiser():
    assert _fit_gene(MIXED).diagnostics.n_runs >= 1


def test_mixed_fit_has_no_error():
    assert _fit_gene(MIXED).error is None


# -----------------------------------------------------------------------------
# 4. fit_gene() does not decide that a fit failed
# -----------------------------------------------------------------------------


def test_fit_that_did_not_converge_says_so(not_converging):
    assert _fit_gene(MIXED, feature=MARKED).converged is False


def test_fit_that_did_not_converge_has_no_error(not_converging):
    assert _fit_gene(MIXED, feature=MARKED).error is None


@pytest.mark.parametrize("name", ["coefficients", "stdev_unscaled", "sigma", "df_resid"])
def test_fit_that_did_not_converge_keeps_what_the_fitter_produced(not_converging, name):
    result = _fit_gene(MIXED, feature=MARKED)
    assert isinstance(result, de_types.FeatureFit)
    assert np.isfinite(getattr(result, name)).all()


def test_fit_that_did_not_converge_keeps_the_record_of_the_optimiser(not_converging):
    assert _fit_gene(MIXED, feature=MARKED).diagnostics.n_runs >= 1


def test_fit_that_raised_carries_the_error(raising):
    assert ERROR_TEXT in _fit_gene(MIXED, feature=MARKED).error


def test_fit_that_raised_did_not_converge(raising):
    assert _fit_gene(MIXED, feature=MARKED).converged is False


@pytest.mark.parametrize("name", ["coefficients", "stdev_unscaled", "sigma", "df_resid"])
def test_fit_that_raised_has_no_numbers(raising, name):
    result = _fit_gene(MIXED, feature=MARKED)
    assert isinstance(result, de_types.FeatureFit)
    assert np.isnan(getattr(result, name)).all()


def test_fit_that_raised_keeps_the_mean_of_the_response(raising):
    result = _fit_gene(MIXED, feature=MARKED)
    np.testing.assert_allclose(result.ave_expr, _expression()[MARKED].mean(), rtol=RTOL)


# -----------------------------------------------------------------------------
# 5. The fit object decides
# -----------------------------------------------------------------------------


def test_fit_object_marks_a_fit_that_did_not_converge_as_failed(not_converging):
    assert _fit_models().fit_status[MARKED] == FitStatus.FAILED


def test_fit_object_says_the_fit_did_not_converge(not_converging):
    assert _fit_models().fit_messages[_names()[MARKED]] == "Fit did not converge"


@pytest.mark.parametrize(
    "name", ["coefficients", "stdev_unscaled", "sigma", "df_resid_eb", "df_resid_test"]
)
def test_fit_object_has_no_statistic_for_a_fit_that_did_not_converge(not_converging, name):
    fit = _fit_models()
    assert fit.fit_status[MARKED] == FitStatus.FAILED
    assert np.isnan(getattr(fit, name)[MARKED]).all()


@pytest.mark.parametrize("name", ["theta", "sigma_u"])
def test_fit_object_has_no_variance_parameter_for_a_fit_that_did_not_converge(not_converging, name):
    fit = _fit_models()
    assert fit.fit_status[MARKED] == FitStatus.FAILED
    assert np.isnan(getattr(fit, name)["donor"][MARKED])


def test_fit_object_keeps_the_record_of_a_fit_that_did_not_converge(not_converging):
    fit = _fit_models()
    assert fit.diagnostics[_names()[MARKED]].n_runs >= 1


def test_fit_object_carries_the_error_of_a_fit_that_raised(raising):
    assert ERROR_TEXT in _fit_models().fit_messages[_names()[MARKED]]


@pytest.mark.parametrize("name", ["coefficients", "stdev_unscaled", "sigma", "df_resid_test"])
def test_other_features_are_untouched_by_a_fit_that_did_not_converge(monkeypatch, name):
    clean = getattr(_fit_models(), name)

    real = fitting.fit_lmm

    def stand_in(*args, **kwargs):
        result = real(*args, **kwargs)
        if _is_marked(kwargs["y"]):
            result = dataclasses.replace(result, converged=False)
        return result

    monkeypatch.setattr(fitting, "fit_lmm", stand_in)
    fit = _fit_models()

    assert fit.fit_status[MARKED] == FitStatus.FAILED
    others = np.arange(N_FEATURES) != MARKED
    np.testing.assert_array_equal(getattr(fit, name)[others], clean[others])


# -----------------------------------------------------------------------------
# 6. The old dictionary form
# -----------------------------------------------------------------------------


def _dictionary(index, **overrides):
    """A per-feature result in the dictionary form of 0.1.2, every key present."""
    rng = np.random.default_rng([SEED, index])
    sigma = float(rng.uniform(0.4, 1.6))
    result = {
        "sigma": sigma,
        "Amean": 5.0 + 0.25 * index,
        "fitted_values": rng.normal(5.0, 1.0, size=N_SAMPLES),
        "converged": True,
        "sigma_u": {"donor": 0.4},
        "theta": {"donor": 0.4 / sigma},
        "beta": rng.normal(0.0, 1.0, size=2),
        "u": rng.normal(0.0, 1.0, size=N_DONORS),
        "hit_lower_bound": False,
        "hit_lower_bound_per_re": {"donor": False},
        "restart_edge_triggered": False,
        "diagnostics": None,
        "re_names": ["donor"],
        "n_groups": [N_DONORS],
        "stdev_unscaled": rng.uniform(0.2, 0.5, size=2),
        "df_resid": float(rng.uniform(8.0, 12.0)),
        "df_satterthwaite": rng.uniform(6.0, 10.0, size=2),
        "ddf_method": "Satterthwaite",
    }
    result.update(overrides)
    return result


def _dictionaries():
    """Ordinary results, and one of each kind the fit object treats differently."""
    results = [_dictionary(i) for i in range(4)]
    results.append(
        _dictionary(
            4,
            hit_lower_bound=True,
            hit_lower_bound_per_re={"donor": True},
            sigma_u={"donor": 0.0},
            theta={"donor": 0.0},
        )
    )
    results.append(_dictionary(5, converged=False))
    results.append(_dictionary(6, sigma=0.0))
    results.append(
        {
            "sigma": np.nan,
            "Amean": 4.5,
            "converged": False,
            "hit_lower_bound": False,
            "beta": np.full(2, np.nan),
            "stdev_unscaled": np.full(2, np.nan),
            "df_resid": np.nan,
            "df_satterthwaite": None,
            "ddf_method": None,
            "sigma_u": {},
            "theta": {},
            "error": ERROR_TEXT,
        }
    )
    results.append(_dictionary(8, low_df=True, error="Too few residual degrees of freedom"))
    # A dictionary with keys missing, as a caller's own stand-in may build it.
    sparse = _dictionary(9)
    del sparse["sigma_u"], sparse["theta"], sparse["df_satterthwaite"], sparse["u"]
    del sparse["hit_lower_bound_per_re"], sparse["fitted_values"], sparse["diagnostics"]
    results.append(sparse)
    return results


def _assemble(results):
    names = np.array([f"f{i:02d}" for i in range(len(results))])
    design = np.column_stack([np.ones(N_SAMPLES), np.tile([0.0, 1.0], N_DONORS)])
    return create_de_fit_from_results(
        results,
        names,
        np.array(_metadata().index),
        MIXED,
        design,
        ["(Intercept)", "conditionb"],
        method="lmm",
        reml=True,
    )


CONVERTED = [
    ("coefficients", "beta"),
    ("stdev_unscaled", "stdev_unscaled"),
    ("sigma", "sigma"),
    ("df_resid", "df_resid"),
    ("ave_expr", "Amean"),
    ("df_test", "df_satterthwaite"),
    ("fitted_values", "fitted_values"),
]


@pytest.mark.parametrize(("field", "key"), CONVERTED, ids=[field for field, _ in CONVERTED])
def test_converter_carries_a_number_under_its_new_name(field, key):
    source = _dictionary(0)
    result = de_types.FeatureFit.from_dict(source)
    np.testing.assert_array_equal(getattr(result, field), source[key])


@pytest.mark.parametrize(
    ("field", "key"),
    [
        ("converged", "converged"),
        ("theta", "theta"),
        ("sigma_u", "sigma_u"),
        ("hit_boundary", "hit_lower_bound_per_re"),
        ("at_boundary", "hit_lower_bound"),
        ("ddf_method", "ddf_method"),
    ],
    ids=["converged", "theta", "sigma_u", "hit_boundary", "at_boundary", "ddf_method"],
)
def test_converter_carries_a_value_under_its_new_name(field, key):
    source = _dictionary(0)
    assert getattr(de_types.FeatureFit.from_dict(source), field) == source[key]


def test_converter_carries_the_error():
    result = de_types.FeatureFit.from_dict(_dictionaries()[7])
    assert result.error == ERROR_TEXT


def test_converter_carries_the_mark_of_a_fit_set_aside():
    assert de_types.FeatureFit.from_dict(_dictionaries()[8]).low_df is True


def test_converter_accepts_a_dictionary_with_keys_missing():
    result = de_types.FeatureFit.from_dict(_dictionaries()[9])
    assert isinstance(result, de_types.FeatureFit)


def test_converter_returns_a_feature_fit_unchanged():
    result = de_types.FeatureFit.from_dict(_dictionary(0))
    assert de_types.FeatureFit.from_dict(result) is result


ASSEMBLED_ARRAYS = [
    "coefficients",
    "stdev_unscaled",
    "sigma",
    "df_resid_eb",
    "df_resid_test",
    "ave_expr",
    "fit_status",
]


@pytest.mark.parametrize("name", ASSEMBLED_ARRAYS)
def test_fit_object_is_the_same_from_dictionaries_and_from_typed_results(name):
    from_dictionaries = _assemble(_dictionaries())
    from_typed = _assemble([de_types.FeatureFit.from_dict(r) for r in _dictionaries()])
    np.testing.assert_array_equal(getattr(from_typed, name), getattr(from_dictionaries, name))


@pytest.mark.parametrize("name", ["theta", "sigma_u"])
def test_variance_parameters_are_the_same_from_dictionaries_and_from_typed_results(name):
    from_dictionaries = getattr(_assemble(_dictionaries()), name)
    from_typed = getattr(
        _assemble([de_types.FeatureFit.from_dict(r) for r in _dictionaries()]), name
    )
    assert list(from_typed) == list(from_dictionaries)
    np.testing.assert_array_equal(from_typed["donor"], from_dictionaries["donor"])


@pytest.mark.parametrize("name", ["fit_messages", "ddf_method", "method", "reml"])
def test_fit_object_says_the_same_from_dictionaries_and_from_typed_results(name):
    from_dictionaries = _assemble(_dictionaries())
    from_typed = _assemble([de_types.FeatureFit.from_dict(r) for r in _dictionaries()])
    assert getattr(from_typed, name) == getattr(from_dictionaries, name)


def test_fit_object_takes_dictionaries_and_typed_results_together():
    results = _dictionaries()
    mixed = [de_types.FeatureFit.from_dict(r) if i % 2 else r for i, r in enumerate(results)]
    np.testing.assert_array_equal(_assemble(mixed).sigma, _assemble(results).sigma)


# -----------------------------------------------------------------------------
# 7. estimate_weights()
# -----------------------------------------------------------------------------


def _estimate_weights():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dp.estimate_weights(
            _expression(), MIXED, _metadata(), np.full(N_SAMPLES, 1e6), span=0.8, quiet=True
        )


@pytest.mark.parametrize("name", ["theta", "sigma_u"])
def test_estimate_weights_reports_no_variance_parameter_for_a_fit_that_did_not_converge(
    not_converging, name
):
    _weights, info = _estimate_weights()
    assert not info["converged"][MARKED]
    assert np.isnan(info[name]["donor"][MARKED])


def test_estimate_weights_gives_no_weights_to_a_fit_that_did_not_converge(not_converging):
    weights, info = _estimate_weights()
    assert info["no_weights"][MARKED]
    assert np.isnan(weights[MARKED]).all()


def test_estimate_weights_gives_weights_to_the_other_features(not_converging):
    weights, info = _estimate_weights()
    others = np.arange(N_FEATURES) != MARKED
    assert not info["no_weights"][others].any()
    assert np.isfinite(weights[others]).all()
