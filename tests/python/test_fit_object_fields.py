"""
The fields of the fit object, and the mark on a doubtful Hessian.

A fit object describes one assay. Its arrays have one column per tested
quantity. test_names names those columns; without contrasts they are the
model's coefficients, so test_names equals coef_names.

The rules tested here:

    1. test_names names the columns. model_coefficients is the model's own
       coefficient block: a view of the coefficients, not a copy, and it
       cannot be assigned.
    2. The fit carries what its design knows: the term of each column, the
       messages about a rewritten design, the member of each grouping
       variable that each sample belongs to, and the labels of the members.
       A fixed-effects fit has no grouping fields.
    3. ddf_method is the method asked for, resolved once for the assay.
       ddf_method_used says, feature by feature, what produced the test
       degrees of freedom: the method, or Satterthwaite with the reason
       Kenward-Roger was not used. A feature with no fit has None. Both are
       None when no test degrees of freedom were asked for, and for a
       fixed-effects fit.
    4. df_satterthwaite is no longer stored. It is read from df_resid_test,
       gives the dictionary it gave before, and cannot be assigned.
    5. test_space and design_warnings are gone. FitStatus has no SINGULAR and
       no NO_VARIANCE, and the other members keep their numbers. DEControl is
       no longer exported from dreampy, and DEResult is gone.
    6. A fit object whose names do not match its arrays is refused.
    7. Fields that later work fills exist now.
    8. ebayes() carries every field through.
    9. The record of a mixed-model fit counts the eigenvalues of the Hessian
       behind its Satterthwaite degrees of freedom that are below -1e-8 and
       those within 1e-8 of zero. The two counts are the directions left out
       of the inverse. Both are None when that Hessian was not computed.

The Kenward-Roger fallback is produced by a stand-in for the adjustment that
runs the real one and then reports it as failed, for one marked feature. The
counts of a doubtful Hessian are produced by a stand-in for the function that
counts, because no fitted model here has such a Hessian; that function is
tested on matrices made by hand.

Not covered here: AnnData input; contrasts, with which test_names is longer
than coef_names; the values of the fields that later work fills.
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
N_FEATURES = 6
MARKED = 2  # the feature whose fit is interfered with

MIXED = "~ condition + (1|donor)"
FIXED = "~ condition"
REWRITTEN = "~ condition + const + (1|donor)"
COEF_NAMES = ["(Intercept)", "condition_b"]

# lmerTest's limit on an eigenvalue of the Hessian, written here and not read
# from dreampy.
LIMIT = 1e-8

DESIGN_FIELDS = ["col_to_term", "design_messages", "grouping_index", "random_effect_levels"]
RESERVED = [
    "cov_unscaled",
    "random_effects",
    "residuals",
    "fitted_values",
    "random_effect_variances",
]


# -----------------------------------------------------------------------------
# The data
# -----------------------------------------------------------------------------


def _metadata(n_donors=12):
    """Two samples per donor. 12 donors is 24 samples; 8 donors is 16."""
    n_samples = 2 * n_donors
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], n_donors),
            "donor": np.repeat([f"d{i:02d}" for i in range(n_donors)], 2),
            "const": 1.0,
        },
        index=[f"s{i:02d}" for i in range(n_samples)],
    )


def _names():
    return np.array([f"f{i:02d}" for i in range(N_FEATURES)])


def _expression(n_donors=12):
    """Features by samples, with a donor effect in every feature."""
    rng = np.random.default_rng(SEED)
    donor = np.repeat(rng.normal(0.0, 0.6, size=(N_FEATURES, n_donors)), 2, axis=1)
    noise = rng.normal(0.0, 0.3, size=(N_FEATURES, 2 * n_donors))
    return rng.uniform(3.0, 9.0, size=(N_FEATURES, 1)) + donor + noise


def _fit(formula=MIXED, ddf="Satterthwaite", n_donors=12):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitting.fit_models(
            _expression(n_donors),
            formula,
            _metadata(n_donors),
            gene_names=_names(),
            ddf=ddf,
            n_jobs=1,
            show_progress=False,
        )


def _field_names(cls):
    return {field.name for field in dataclasses.fields(cls)}


# -----------------------------------------------------------------------------
# Stand-ins
# -----------------------------------------------------------------------------


def _fail_kenward_roger_for(monkeypatch, feature):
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


@pytest.fixture
def not_converging(monkeypatch):
    """fit_lmm fits the marked feature and then reports it as not converged."""
    real = fitting.fit_lmm
    marked = _expression()[MARKED]

    def stand_in(*args, **kwargs):
        result = real(*args, **kwargs)
        if np.allclose(np.asarray(kwargs["y"], dtype=float), marked):
            result = dataclasses.replace(result, converged=False)
        return result

    monkeypatch.setattr(fitting, "fit_lmm", stand_in)


# -----------------------------------------------------------------------------
# 1. test_names and model_coefficients
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("formula", [FIXED, MIXED], ids=["fixed", "mixed"])
def test_test_names_are_the_coefficient_names_without_contrasts(formula):
    fit = _fit(formula)
    assert list(fit.test_names) == COEF_NAMES
    assert list(fit.coef_names) == COEF_NAMES


def test_number_of_tests_is_the_number_of_test_names():
    fit = _fit()
    assert fit.n_test == len(fit.test_names)


def test_model_coefficients_are_the_coefficients_without_contrasts():
    fit = _fit()
    np.testing.assert_array_equal(fit.model_coefficients, fit.coefficients)


def test_model_coefficients_are_a_view_and_not_a_copy():
    fit = _fit()
    assert np.shares_memory(fit.model_coefficients, fit.coefficients)


def test_model_coefficients_cannot_be_assigned():
    fit = _fit()
    with pytest.raises(AttributeError):
        fit.model_coefficients = np.zeros_like(fit.coefficients)


# -----------------------------------------------------------------------------
# 2. What the design knows
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("formula", [FIXED, MIXED], ids=["fixed", "mixed"])
def test_each_column_has_its_term(formula):
    """The intercept belongs to no term."""
    assert list(_fit(formula).col_to_term) == [None, "condition"]


def test_design_without_a_rewrite_has_no_message():
    assert list(_fit(MIXED).design_messages) == []


def test_rewritten_design_keeps_its_messages():
    fit = _fit(REWRITTEN)
    assert len(fit.design_messages) == 1
    assert "const" in fit.design_messages[0]


def test_design_messages_are_those_of_the_design():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = dp.build_design(REWRITTEN, _metadata())
    assert list(_fit(REWRITTEN).design_messages) == list(design.messages)


@pytest.mark.parametrize("name", ["grouping_index", "random_effect_levels"])
def test_mixed_fit_names_its_grouping_variables(name):
    assert list(getattr(_fit(MIXED), name)) == ["donor"]


def test_member_labels_are_the_donors():
    levels = _fit(MIXED).random_effect_levels["donor"]
    assert sorted(levels) == sorted(set(_metadata()["donor"]))


def test_each_sample_has_its_member():
    fit = _fit(MIXED)
    index = fit.grouping_index["donor"]
    levels = np.asarray(fit.random_effect_levels["donor"])
    assert index.shape == (len(_metadata()),)
    np.testing.assert_array_equal(levels[index], _metadata()["donor"].to_numpy())


@pytest.mark.parametrize("name", ["grouping_index", "random_effect_levels"])
def test_fixed_effects_fit_has_no_grouping_field(name):
    assert getattr(_fit(FIXED), name) is None


@pytest.mark.parametrize("name", DESIGN_FIELDS)
def test_fit_from_a_design_carries_the_same_as_a_fit_from_its_formula(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = dp.build_design(REWRITTEN, _metadata())
        from_design = fitting.fit_models(
            _expression(), design, gene_names=_names(), n_jobs=1, show_progress=False
        )
    from_formula = _fit(REWRITTEN)
    given, expected = getattr(from_design, name), getattr(from_formula, name)
    if isinstance(expected, dict):
        assert list(given) == list(expected)
        np.testing.assert_array_equal(given["donor"], expected["donor"])
    else:
        assert list(given) == list(expected)


# -----------------------------------------------------------------------------
# 3. The method for the test degrees of freedom
# -----------------------------------------------------------------------------


def test_method_is_the_one_asked_for():
    assert _fit(ddf="Satterthwaite").ddf_method == "Satterthwaite"


def test_adaptive_resolves_to_satterthwaite_with_twenty_samples_or_more():
    assert _fit(ddf="adaptive", n_donors=12).ddf_method == "Satterthwaite"


def test_adaptive_resolves_to_kenward_roger_below_twenty_samples():
    assert _fit(ddf="adaptive", n_donors=8).ddf_method == "Kenward-Roger"


def test_method_used_has_one_entry_per_feature():
    assert np.asarray(_fit().ddf_method_used).shape == (N_FEATURES,)


@pytest.mark.parametrize(
    ("ddf", "n_donors", "expected"),
    [
        ("Satterthwaite", 12, "Satterthwaite"),
        ("Kenward-Roger", 8, "Kenward-Roger"),
        ("adaptive", 8, "Kenward-Roger"),
    ],
    ids=["satterthwaite", "kenward_roger", "adaptive"],
)
def test_method_used_is_the_method_when_nothing_fell_back(ddf, n_donors, expected):
    fit = _fit(ddf=ddf, n_donors=n_donors)
    assert np.all(np.asarray(fit.fit_status) != FitStatus.FAILED)
    assert list(fit.ddf_method_used) == [expected] * N_FEATURES


def test_feature_that_fell_back_says_so_with_the_reason(monkeypatch):
    _fail_kenward_roger_for(monkeypatch, MARKED)
    used = _fit(ddf="Kenward-Roger", n_donors=8).ddf_method_used[MARKED]
    assert used.startswith("Satterthwaite")
    assert "stand-in" in used


def test_other_features_do_not_take_the_fallback_of_one(monkeypatch):
    _fail_kenward_roger_for(monkeypatch, MARKED)
    used = list(_fit(ddf="Kenward-Roger", n_donors=8).ddf_method_used)
    del used[MARKED]
    assert used == ["Kenward-Roger"] * (N_FEATURES - 1)


def test_method_does_not_follow_the_first_feature(monkeypatch):
    """The first feature falls back; the fit still says what was asked for."""
    _fail_kenward_roger_for(monkeypatch, 0)
    assert _fit(ddf="Kenward-Roger", n_donors=8).ddf_method == "Kenward-Roger"


def test_feature_with_no_fit_has_no_method_used(not_converging):
    fit = _fit()
    assert fit.fit_status[MARKED] == FitStatus.FAILED
    assert fit.ddf_method_used[MARKED] is None


def test_method_is_kept_when_a_feature_has_no_fit(not_converging):
    assert _fit().ddf_method == "Satterthwaite"


@pytest.mark.parametrize("name", ["ddf_method", "ddf_method_used"])
def test_no_method_when_no_test_degrees_of_freedom_were_asked_for(name):
    fit = _fit(ddf=None)
    assert name in _field_names(de_types.DEFit)
    assert getattr(fit, name) is None


@pytest.mark.parametrize("name", ["ddf_method", "ddf_method_used"])
def test_fixed_effects_fit_has_no_method(name):
    fit = _fit(FIXED)
    assert name in _field_names(de_types.DEFit)
    assert getattr(fit, name) is None


# -----------------------------------------------------------------------------
# 4. df_satterthwaite is read from df_resid_test
# -----------------------------------------------------------------------------


def test_df_satterthwaite_is_not_stored():
    assert "df_satterthwaite" not in _field_names(de_types.DEFit)


def test_df_satterthwaite_is_keyed_by_test_name():
    assert list(_fit().df_satterthwaite) == COEF_NAMES


@pytest.mark.parametrize("column", [0, 1], ids=COEF_NAMES)
def test_df_satterthwaite_is_the_column_of_df_resid_test(column):
    fit = _fit()
    np.testing.assert_array_equal(
        fit.df_satterthwaite[COEF_NAMES[column]], fit.df_resid_test[:, column]
    )


def test_df_satterthwaite_cannot_be_assigned():
    fit = _fit()
    assert "df_satterthwaite" not in _field_names(de_types.DEFit)
    with pytest.raises(AttributeError):
        fit.df_satterthwaite = {}


def test_df_satterthwaite_is_none_without_test_degrees_of_freedom():
    fit = _fit(ddf=None)
    assert "df_satterthwaite" not in _field_names(de_types.DEFit)
    assert fit.df_satterthwaite is None


def test_df_satterthwaite_is_none_for_a_fixed_effects_fit():
    fit = _fit(FIXED)
    assert "df_satterthwaite" not in _field_names(de_types.DEFit)
    assert fit.df_satterthwaite is None


# -----------------------------------------------------------------------------
# 5. What is gone, and what is exported
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["test_space", "design_warnings"])
def test_field_is_gone(name):
    assert name not in _field_names(de_types.DEFit)
    assert not hasattr(_fit(), name)


def test_summary_does_not_speak_of_a_test_space():
    assert "Test space" not in _fit().summary()


@pytest.mark.parametrize("name", ["SINGULAR", "NO_VARIANCE"])
def test_status_that_nothing_assigned_is_gone(name):
    assert name not in FitStatus.__members__


@pytest.mark.parametrize(
    ("name", "number"), [("SUCCESS", 0), ("FAILED", 1), ("BOUNDARY", 2), ("LOW_DF", 4)]
)
def test_status_keeps_its_number(name, number):
    assert "SINGULAR" not in FitStatus.__members__
    assert int(FitStatus[name]) == number


def test_control_class_is_not_exported():
    assert "DEControl" not in dp.__all__
    assert not hasattr(dp, "DEControl")


def test_control_class_still_exists_in_its_module():
    assert "DEControl" not in dp.__all__
    assert hasattr(de_types, "DEControl")


def test_multi_assay_container_is_gone():
    assert "DEResult" not in dp.__all__
    assert not hasattr(dp, "DEResult")
    assert not hasattr(de_types, "DEResult")


# -----------------------------------------------------------------------------
# 6. Names that do not match the arrays are refused
# -----------------------------------------------------------------------------


def _typed_results(n_coef=2):
    rng = np.random.default_rng(SEED)
    return [
        de_types.FeatureFit(
            coefficients=rng.normal(size=n_coef),
            stdev_unscaled=rng.uniform(0.2, 0.5, size=n_coef),
            sigma=1.0,
            df_resid=20.0,
            converged=True,
            ave_expr=5.0,
        )
        for _ in range(3)
    ]


def _assemble(results, coef_names, **more):
    design = np.column_stack([np.ones(24), np.tile([0.0, 1.0], 12)])
    return create_de_fit_from_results(
        results,
        np.array([f"f{i:02d}" for i in range(len(results))]),
        np.array(_metadata().index),
        FIXED,
        design,
        coef_names,
        method="lm",
        reml=True,
        **more,
    )


def test_matching_names_are_accepted():
    assert list(_assemble(_typed_results(), COEF_NAMES).test_names) == COEF_NAMES


def test_more_coefficient_names_than_design_columns_are_refused():
    with pytest.raises(ValueError, match="coef_names"):
        _assemble(_typed_results(3), [*COEF_NAMES, "extra"])


def test_test_names_of_the_wrong_length_are_refused():
    fit = _assemble(_typed_results(), COEF_NAMES)
    with pytest.raises(ValueError, match="test_names"):
        dataclasses.replace(fit, test_names=["(Intercept)"])


def test_test_names_that_do_not_end_with_the_coefficient_names_are_refused():
    fit = _assemble(_typed_results(), COEF_NAMES)
    with pytest.raises(ValueError, match="test_names"):
        dataclasses.replace(fit, test_names=["(Intercept)", "something_else"])


@pytest.mark.parametrize("name", ["col_to_term", "grouping_index", "random_effect_levels"])
def test_fit_object_built_without_a_design_has_no_design_field(name):
    fit = _assemble(_typed_results(), COEF_NAMES)
    assert name in _field_names(de_types.DEFit)
    assert getattr(fit, name) is None


def test_fit_object_built_without_a_design_has_no_message():
    assert list(_assemble(_typed_results(), COEF_NAMES).design_messages) == []


# -----------------------------------------------------------------------------
# 7. Fields that later work fills
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", RESERVED)
def test_reserved_field_exists(name):
    assert name in _field_names(de_types.DEFit)


# -----------------------------------------------------------------------------
# 8. ebayes() carries every field through
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["test_names", "col_to_term", "design_messages", "ddf_method"])
def test_ebayes_keeps_a_list_or_a_text(name):
    fit = _fit(REWRITTEN)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        after = dp.ebayes(fit)
    assert getattr(after, name) == getattr(fit, name)


@pytest.mark.parametrize("name", ["grouping_index", "random_effect_levels"])
def test_ebayes_keeps_a_grouping_field(name):
    fit = _fit()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        after = dp.ebayes(fit)
    np.testing.assert_array_equal(getattr(after, name)["donor"], getattr(fit, name)["donor"])


def test_ebayes_keeps_the_method_used():
    fit = _fit()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        after = dp.ebayes(fit)
    assert list(after.ddf_method_used) == list(fit.ddf_method_used)


def test_ebayes_keeps_the_model_coefficients_a_view():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        after = dp.ebayes(_fit())
    assert np.shares_memory(after.model_coefficients, after.coefficients)


# -----------------------------------------------------------------------------
# 9. The mark on a doubtful Hessian
# -----------------------------------------------------------------------------


def _rotation(size):
    rng = np.random.default_rng(SEED)
    q, _ = np.linalg.qr(rng.normal(size=(size, size)))
    return q


@pytest.mark.parametrize(
    ("eigenvalues", "expected"),
    [
        ([4.0, 2.0, 0.5], (0, 0)),
        ([4.0, -2.0, 0.5], (1, 0)),
        ([4.0, -2.0, -0.5], (2, 0)),
        ([4.0, 0.0], (0, 1)),
        ([4.0, LIMIT / 10.0], (0, 1)),
        ([4.0, -LIMIT / 10.0], (0, 1)),
        ([4.0, 2.0 * LIMIT], (0, 0)),
        ([4.0, -2.0 * LIMIT], (1, 0)),
        ([-3.0, 0.0, 5.0], (1, 1)),
        ([0.0, 0.0], (0, 2)),
    ],
    ids=[
        "positive_definite",
        "one_negative",
        "two_negative",
        "zero",
        "tiny_positive",
        "tiny_negative",
        "just_above_the_limit",
        "just_below_minus_the_limit",
        "one_of_each",
        "all_zero",
    ],
)
def test_count_of_doubtful_eigenvalues(eigenvalues, expected):
    assert tuple(fitting._count_doubtful_eigenvalues(np.diag(eigenvalues))) == expected


def test_count_is_of_eigenvalues_and_not_of_diagonal_entries():
    q = _rotation(3)
    hessian = q @ np.diag([3.0, -1.0, 0.0]) @ q.T
    assert tuple(fitting._count_doubtful_eigenvalues(hessian)) == (1, 1)


def test_counts_are_the_directions_left_out_of_the_inverse():
    q = _rotation(4)
    hessian = q @ np.diag([3.0, -1.0, 0.0, 2.0]) @ q.T
    negative, near_zero = fitting._count_doubtful_eigenvalues(hessian)
    kept = np.linalg.matrix_rank(fitting._inverse_of_positive_part(hessian))
    assert negative + near_zero == 4 - kept


@pytest.mark.parametrize("value", [np.nan, np.inf], ids=["nan", "inf"])
def test_count_refuses_a_value_that_is_not_finite(value):
    hessian = np.diag([4.0, 2.0])
    hessian[0, 1] = hessian[1, 0] = value
    with pytest.raises(ValueError, match="not finite"):
        fitting._count_doubtful_eigenvalues(hessian)


@pytest.mark.parametrize("name", ["hessian_negative", "hessian_near_zero"])
def test_ordinary_fit_has_no_doubtful_eigenvalue(name):
    fit = _fit()
    assert [getattr(fit.diagnostics[gene], name) for gene in _names()] == [0] * N_FEATURES


@pytest.mark.parametrize(("name", "expected"), [("hessian_negative", 1), ("hessian_near_zero", 2)])
def test_counts_reach_the_record_of_the_fit(monkeypatch, name, expected):
    monkeypatch.setattr(fitting, "_count_doubtful_eigenvalues", lambda hessian: (1, 2))
    fit = _fit()
    assert [getattr(fit.diagnostics[gene], name) for gene in _names()] == [expected] * N_FEATURES


@pytest.mark.parametrize("name", ["hessian_negative", "hessian_near_zero"])
def test_no_count_when_the_hessian_was_not_computed(name):
    fit = _fit(ddf=None)
    record = fit.diagnostics[_names()[0]]
    assert name in _field_names(type(record))
    assert getattr(record, name) is None


@pytest.mark.parametrize("name", ["hessian_negative", "hessian_near_zero"])
def test_feature_fitted_with_kenward_roger_has_no_counts(name):
    # The Satterthwaite calculation is not made for a feature the
    # Kenward-Roger adjustment is applied to, so its Hessian was not computed.
    fit = _fit(ddf="Kenward-Roger", n_donors=8)
    assert [getattr(fit.diagnostics[gene], name) for gene in _names()] == [None] * N_FEATURES


def test_counting_does_not_change_the_degrees_of_freedom(monkeypatch):
    clean = _fit().df_resid_test
    monkeypatch.setattr(fitting, "_count_doubtful_eigenvalues", lambda hessian: (1, 2))
    np.testing.assert_array_equal(_fit().df_resid_test, clean)
