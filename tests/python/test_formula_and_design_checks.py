"""
Checks on a formula and its design, before anything is fitted.

Every check does one of three things.

    Stop      The model as written cannot be estimated, or is incoherent.
              A ValueError names the term and the reason.
    Rewrite   A term or a column is removed, and only where the smaller model
              is the same model for everything that is reported. A message
              says what was removed and why. With on_redundant="raise" the
              same message is raised as an error.
    Warn      The model can be estimated but is weak. It is fitted as written
              and a message says so.

No check removes a term because one column of it happens to equal one column
of another term. dreampy 0.1.2 did that, and fitted a different model from the
one written in three ways tested here:

    - a random effect was removed when one level of its grouping variable
      coincided with one level of another grouping variable, or of a fixed
      factor;
    - a whole fixed factor was removed when one of its columns equalled a
      column of another fixed term, and which factor depended on the order;
    - a covariate on a large scale caused the intercept to be removed.

It also ignored a metadata column called "Intercept", and removed a term whose
values were not finite, without stopping.

The tests go through build_model_matrices, so they need no fit. For most
checks there is a design that must trigger it and a design that must not.

lme4 stops on some of these designs and fits the others; variancePartition
and dreamlet add checks on the fixed-effect columns only. None of the three
compares a grouping variable with anything. The checks on grouping variables
are dreampy's own.
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

from dreampy.design import build_model_matrices

N_SAMPLES = 24


# =============================================================================
# Designs
# =============================================================================


@pytest.fixture
def metadata():
    """
    24 samples.

    donor    12 donors, two samples each
    cohort   4 cohorts of three donors each, so donors are nested in cohorts
    arm      arm A is cohorts c1 to c3, arm B is cohort c4 alone
    grp      group a is cohorts c1 and c2, group b is cohorts c3 and c4
    sex      alternates, so it varies within every donor
    site     3 sites, crossed with everything else
    age      numeric, different for every sample
    batchnum integers 1 to 4, crossed with cohort
    """
    rng = np.random.default_rng(11)
    cohort = np.repeat(["c1", "c2", "c3", "c4"], 6)
    return pd.DataFrame(
        {
            "donor": np.repeat([f"d{i:02d}" for i in range(12)], 2),
            "cohort": cohort,
            "arm": np.where(cohort == "c4", "B", "A"),
            "grp": np.repeat(["a", "b"], 12),
            "sex": np.tile(["F", "M"], 12),
            "site": np.tile(["s1", "s2", "s3"], 8),
            "age": rng.normal(50.0, 10.0, N_SAMPLES),
            "batchnum": np.tile([1, 2, 3, 4], 6),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )


@pytest.fixture
def coinciding_level():
    """
    12 donors of two samples each, in three cohorts: k1 holds six donors, k2
    holds five, and k3 holds donor d11 and nobody else. So one level of donor
    and one level of kohort mark the same two samples.
    """
    donors = [f"d{i:02d}" for i in range(12)]
    kohort_of = dict.fromkeys(donors[:6], "k1") | dict.fromkeys(donors[6:11], "k2")
    kohort_of[donors[11]] = "k3"
    donor = np.repeat(donors, 2)
    return pd.DataFrame(
        {
            "donor": donor,
            "kohort": [kohort_of[d] for d in donor],
            "sex": np.tile(["F", "M"], 12),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )


def _draws(block, loc=0.0, scale=1.0):
    """
    Numbers from the seed-11 stream that the fixture's age column does not use.

    The fixture takes the first 24 draws for age. Block 1 is the next 24, block
    2 the 24 after that. A column built from the first block would be an exact
    linear function of age.
    """
    rng = np.random.default_rng(11)
    rng.normal(size=N_SAMPLES * block)
    return loc + scale * rng.normal(size=N_SAMPLES)


def _build(formula, metadata, **settings):
    """Run build_model_matrices quietly and return its seven results."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_model_matrices(formula, metadata, verbose=False, **settings)


def _columns(formula, metadata, **settings):
    return _build(formula, metadata, **settings)[1]


def _random_effects(formula, metadata, **settings):
    return _build(formula, metadata, **settings)[4]


def _messages(formula, metadata, **settings):
    return _build(formula, metadata, **settings)[6]


def _mentions(messages, *fragments):
    """True if one message contains every fragment."""
    return any(all(fragment in message for fragment in fragments) for message in messages)


def _error(formula, metadata, **settings):
    """Require a ValueError and return its text."""
    with pytest.raises(ValueError) as error:
        _build(formula, metadata, **settings)
    return str(error.value)


def _scaled_rank(X):
    """Rank of X after scaling every column to unit length."""
    return np.linalg.matrix_rank(X / np.linalg.norm(X, axis=0))


def _same_column_space(A, B):
    rank_a, rank_b = _scaled_rank(A), _scaled_rank(B)
    return rank_a == rank_b == _scaled_rank(np.hstack([A, B]))


# =============================================================================
# 1. The setting
# =============================================================================


def test_default_is_to_rewrite_with_a_message(metadata):
    metadata["const"] = 1.0
    by_default = _build("~ const + age", metadata)
    by_name = _build("~ const + age", metadata, on_redundant="drop")
    assert by_default[1] == by_name[1] == ["(Intercept)", "age"]
    assert by_default[6] == by_name[6] != []


def test_unknown_setting_raises_and_names_the_valid_values(metadata):
    message = _error("~ age", metadata, on_redundant="warn")
    assert "'drop'" in message and "'raise'" in message, message


@pytest.mark.parametrize("on_redundant", ["drop", "raise"])
def test_a_design_with_nothing_redundant_is_the_same_under_either_setting(metadata, on_redundant):
    X, columns, Z, blocks, random, _formula, messages = _build(
        "~ sex + age + (1|donor) + (1|cohort)", metadata, on_redundant=on_redundant
    )
    assert columns == ["(Intercept)", "sex_M", "age"]
    assert random == ["donor", "cohort"] and blocks == [12, 4]
    assert X.shape == (N_SAMPLES, 3) and Z.shape == (N_SAMPLES, 16)
    assert messages == []


# =============================================================================
# 2. Stops: the formula itself
# =============================================================================


@pytest.mark.parametrize("formula", ["", "   ", "~", "~   "])
def test_empty_formula_raises(metadata, formula):
    assert "empty" in _error(formula, metadata)


def test_formula_without_a_tilde_raises(metadata):
    assert "~" in _error("age + sex", metadata)


def test_left_hand_side_is_ignored(metadata):
    assert _columns("expression ~ sex + age", metadata) == _columns("~ sex + age", metadata)


@pytest.mark.parametrize("formula", ["~ 0", "~ -1", "~ 0 + (1|donor)"])
def test_no_fixed_effect_column_raises(metadata, formula):
    assert "fixed-effect column" in _error(formula, metadata)


def test_intercept_alone_beside_a_random_effect_is_fitted(metadata):
    """Anchor: one fixed column is enough."""
    assert _columns("~ (1|donor)", metadata) == ["(Intercept)"]
    assert _columns("~ 0 + age + (1|donor)", metadata) == ["age"]


@pytest.mark.parametrize(
    ("formula", "same_as"),
    [
        ("~ age + age", "~ age"),
        ("~ sex + age + sex", "~ sex + age"),
        ("~ age + (1|donor) + (1|donor)", "~ age + (1|donor)"),
    ],
)
def test_a_term_written_twice_is_one_term(metadata, formula, same_as):
    twice = _build(formula, metadata)
    once = _build(same_as, metadata)
    assert twice[1] == once[1]
    assert twice[4] == once[4]
    np.testing.assert_array_equal(twice[0], once[0])
    assert twice[6] == []


# =============================================================================
# 3. Stops: the metadata
# =============================================================================


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf])
def test_non_finite_value_in_a_numeric_variable_raises(metadata, bad_value):
    metadata.loc[metadata.index[3], "age"] = bad_value
    message = _error("~ sex + age", metadata)
    assert "'age'" in message and "not finite" in message, message


def test_non_finite_value_in_an_unused_column_is_ignored(metadata):
    metadata["unused"] = np.inf
    assert _columns("~ sex + age", metadata) == ["(Intercept)", "sex_M", "age"]


@pytest.mark.parametrize("formula", ["~ mixed + age", "~ age + (1|mixed)"])
def test_values_of_mixed_type_raise(metadata, formula):
    metadata["mixed"] = [1, "one"] * 12
    message = _error(formula, metadata)
    assert "'mixed'" in message and "mixed" in message.replace("'mixed'", ""), message


def test_a_date_column_raises(metadata):
    metadata["when"] = pd.date_range("2026-01-01", periods=N_SAMPLES)
    message = _error("~ when", metadata)
    assert "'when'" in message and "date" in message, message


def test_duplicate_column_names_raise(metadata):
    doubled = pd.concat([metadata, metadata[["age"]]], axis=1)
    message = _error("~ age", doubled)
    assert "'age'" in message and "more than once" in message, message


def test_column_names_that_are_not_text_raise(metadata):
    renamed = metadata.rename(columns={"age": 7})
    message = _error("~ sex", renamed)
    assert "column names" in message and "text" in message, message


@pytest.mark.parametrize(
    ("values", "expected_columns"),
    [
        pytest.param(np.tile([1, 2, 3, 4], 6), ["(Intercept)", "x"], id="integers"),
        pytest.param(np.tile([True, False], 12), ["(Intercept)", "x"], id="booleans"),
        pytest.param(
            pd.Categorical(np.tile([1, 2, 3], 8)),
            ["(Intercept)", "x_2", "x_3"],
            id="categorical_of_integers",
        ),
    ],
)
def test_column_types_that_are_usable_as_fixed_terms(metadata, values, expected_columns):
    """Anchor. Integers and booleans are numeric slopes; a categorical is a factor."""
    metadata["x"] = values
    assert _columns("~ x", metadata) == expected_columns


def test_numeric_labels_are_usable_as_a_grouping_variable(metadata):
    """Anchor."""
    assert _random_effects("~ age + (1|batchnum)", metadata) == ["batchnum"]


# =============================================================================
# 4. Names: the intercept, quoting, collisions
# =============================================================================


@pytest.mark.parametrize("name", ["Intercept", "intercept", "INTERCEPT"])
def test_a_column_called_intercept_is_used_as_a_column(metadata, name):
    metadata[name] = _draws(1)
    X, columns, *_ = _build(f"~ {name} + age", metadata)
    assert columns == ["(Intercept)", name, "age"]
    np.testing.assert_array_equal(X[:, 1], metadata[name].to_numpy())


def test_the_word_intercept_is_not_a_keyword(metadata):
    assert "'intercept' is not a column in the metadata" in _error("~ intercept + age", metadata)


@pytest.mark.parametrize("control", ["1 + ", ""])
def test_one_and_nothing_both_mean_an_intercept(metadata, control):
    """Anchor."""
    assert _columns(f"~ {control}age", metadata) == ["(Intercept)", "age"]


def test_backticks_quote_a_column_name(metadata):
    metadata["a+b"] = _draws(1)
    metadata["cell (type)"] = np.tile(["t", "b", "nk"], 8)
    assert _columns("~ `a+b` + age", metadata) == ["(Intercept)", "a+b", "age"]
    assert _columns("~ `cell (type)`", metadata) == [
        "(Intercept)",
        "cell (type)_nk",
        "cell (type)_t",
    ]


def test_backticks_quote_a_grouping_variable(metadata):
    metadata["donor id"] = metadata["donor"]
    assert _random_effects("~ age + (1|`donor id`)", metadata) == ["donor id"]


def test_backticks_are_optional_for_a_name_that_matches_a_column(metadata):
    metadata["cell type"] = np.tile(["t", "b", "nk"], 8)
    assert _columns("~ cell type + age", metadata) == _columns("~ `cell type` + age", metadata)


def test_a_quoted_name_that_is_not_a_column_raises(metadata):
    assert "'a+b' is not a column in the metadata" in _error("~ `a+b`", metadata)


def test_two_coefficients_with_the_same_name_raise(metadata):
    metadata["x"] = np.tile(["1", "2", "3"], 8)
    metadata["x_1"] = _draws(1)
    message = _error("~ 0 + x + x_1", metadata)
    assert "'x_1'" in message and "same name" in message, message


def test_no_collision_when_the_level_is_the_reference(metadata):
    """Anchor: with an intercept, level 1 of x has no column."""
    metadata["x"] = np.tile(["1", "2", "3"], 8)
    metadata["x_1"] = _draws(1)
    assert _columns("~ x + x_1", metadata) == ["(Intercept)", "x_2", "x_3", "x_1"]


# =============================================================================
# 5. Stop: one variable as a fixed term and as a grouping variable
# =============================================================================


@pytest.mark.parametrize("on_redundant", ["drop", "raise"])
@pytest.mark.parametrize("formula", ["~ cohort + (1|cohort)", "~ sex + (1|sex)"])
def test_one_variable_as_fixed_and_as_grouping_raises(metadata, formula, on_redundant):
    variable = formula.split("|")[1].rstrip(")")
    message = _error(formula, metadata, on_redundant=on_redundant)
    assert f"'{variable}'" in message and "both" in message, message


# =============================================================================
# 6. Rewrites: constant terms
# =============================================================================


@pytest.mark.parametrize("value", [1.0, "k"], ids=["numeric", "text"])
def test_constant_fixed_variable_is_removed_with_a_message(metadata, value):
    metadata["const"] = value
    _X, columns, _Z, _b, _r, formula_clean, messages = _build("~ const + age", metadata)
    assert columns == ["(Intercept)", "age"]
    assert "const" not in formula_clean
    assert _mentions(messages, "'const'")


def test_numerically_constant_column_is_removed_as_constant(metadata):
    metadata["nearly"] = 1.0 + np.arange(N_SAMPLES) * 1e-14
    _X, columns, *_rest, messages = _build("~ nearly + age", metadata)
    assert columns == ["(Intercept)", "age"]
    assert _mentions(messages, "'nearly'")
    assert not any("r=" in message for message in messages), messages


def test_a_constant_column_without_an_intercept_is_kept(metadata):
    """It is an intercept under another name, not a redundant term."""
    metadata["const"] = 1.0
    X, columns, *_rest, messages = _build("~ 0 + const + age", metadata)
    assert columns == ["const", "age"]
    assert messages == []
    np.testing.assert_array_equal(X[:, 0], np.ones(N_SAMPLES))


def test_grouping_variable_with_one_level_is_removed_with_a_message(metadata):
    metadata["plate"] = "p1"
    _X, _c, _Z, blocks, random, formula_clean, messages = _build(
        "~ age + (1|plate) + (1|donor)", metadata
    )
    assert random == ["donor"] and blocks == [12]
    assert "plate" not in formula_clean
    assert _mentions(messages, "Dropped random effect (1|plate)")


# =============================================================================
# 7. Rewrites: a random effect inside the space of the fixed effects
# =============================================================================


def test_grouping_variable_made_of_whole_levels_of_a_fixed_factor_is_removed(metadata):
    """
    Donors are nested in cohorts. With donor as a fixed factor, the donor
    columns already hold everything a cohort effect could explain.
    0.1.2 kept the cohort effect, whose variance cannot be identified.
    """
    _X, columns, Z, _b, random, formula_clean, messages = _build("~ donor + (1|cohort)", metadata)
    assert Z is None and random is None
    assert len(columns) == 12
    assert "cohort" not in formula_clean
    assert _mentions(messages, "(1|cohort)", "collinear with fixed effect 'donor'")


def test_the_same_without_an_intercept(metadata):
    _X, columns, Z, *_rest, messages = _build("~ 0 + donor + (1|cohort)", metadata)
    assert Z is None and len(columns) == 12
    assert _mentions(messages, "(1|cohort)")


def test_grouping_variable_absorbed_by_two_fixed_terms_together_is_removed(metadata):
    """Neither fixed term alone marks the three stages; the two together do."""
    stage = np.repeat(["early", "mid", "late"], 8)
    metadata["stage"] = stage
    metadata["is_early"] = np.where(stage == "early", "yes", "no")
    metadata["is_late"] = np.where(stage == "late", "yes", "no")

    assert _random_effects("~ is_early + (1|stage)", metadata) == ["stage"]
    assert _random_effects("~ is_late + (1|stage)", metadata) == ["stage"]

    _X, _c, Z, _b, random, _f, messages = _build("~ is_early + is_late + (1|stage)", metadata)
    assert Z is None and random is None
    assert _mentions(messages, "Dropped random effect (1|stage)")


def test_grouping_variable_nested_in_a_fixed_factor_is_kept(metadata):
    """Anchor: cohorts are nested in groups, and their variance is identifiable."""
    assert _random_effects("~ grp + (1|cohort)", metadata) == ["cohort"]
    assert _messages("~ grp + (1|cohort)", metadata) == []


def test_other_random_effects_survive_the_removal_of_one(metadata):
    _X, _c, _Z, blocks, random, _f, messages = _build("~ cohort + (1|donor) + (1|grp)", metadata)
    assert random == ["donor"] and blocks == [12]
    assert _mentions(messages, "(1|grp)", "collinear with fixed effect 'cohort'")


# =============================================================================
# 8. Rewrites: two grouping variables with the same groups
# =============================================================================


@pytest.mark.parametrize(
    ("formula", "kept", "dropped"),
    [
        ("~ age + (1|donor) + (1|subject)", "donor", "subject"),
        ("~ age + (1|subject) + (1|donor)", "subject", "donor"),
    ],
)
def test_the_later_of_two_identical_groupings_is_removed(metadata, formula, kept, dropped):
    metadata["subject"] = metadata["donor"].str.replace("d", "subj")
    _X, _c, _Z, blocks, random, _f, messages = _build(formula, metadata)
    assert random == [kept] and blocks == [12]
    assert _mentions(messages, f"Dropped random effect (1|{dropped})", f"(1|{kept})")


# =============================================================================
# 9. Not a rewrite: one level coincides with one level
# =============================================================================


@pytest.mark.parametrize(
    "formula",
    [
        "~ sex + (1|donor) + (1|kohort)",
        "~ sex + (1|kohort) + (1|donor)",
    ],
)
def test_both_random_effects_are_kept_when_one_level_of_each_coincides(coinciding_level, formula):
    """
    Cohort k3 is donor d11 and nobody else. The other levels separate the two
    variances, and lme4 fits this model. 0.1.2 removed whichever random effect
    was written second, with a message that named an indicator column.
    """
    _X, _c, Z, blocks, random, formula_clean, messages = _build(formula, coinciding_level)
    assert sorted(random) == ["donor", "kohort"]
    assert sorted(blocks) == [3, 12]
    assert Z.shape == (N_SAMPLES, 15)
    assert "(1|donor)" in formula_clean.replace(" ", "")
    assert "(1|kohort)" in formula_clean.replace(" ", "")
    assert messages == []


def test_random_effect_is_kept_when_one_level_coincides_with_a_level_of_a_fixed_factor(metadata):
    """Arm B is cohort c4 alone. 0.1.2 fitted this as a fixed-effects model."""
    _X, columns, Z, blocks, random, _f, messages = _build("~ arm + (1|cohort)", metadata)
    assert columns == ["(Intercept)", "arm_B"]
    assert random == ["cohort"] and blocks == [4]
    assert Z.shape == (N_SAMPLES, 4)
    assert messages == []


def test_two_random_effects_are_kept_when_one_is_made_of_levels_of_the_other(metadata):
    """Arm B is cohort c4 alone, both as grouping variables."""
    random = _random_effects("~ sex + (1|cohort) + (1|arm)", metadata)
    assert random == ["cohort", "arm"]
    assert _messages("~ sex + (1|cohort) + (1|arm)", metadata) == []


# =============================================================================
# 10. Rewrites: redundant fixed-effect columns
# =============================================================================


@pytest.mark.parametrize(
    ("formula", "expected_columns", "dropped"),
    [
        ("~ age + age_scaled", ["(Intercept)", "age"], "age_scaled"),
        ("~ age_scaled + age", ["(Intercept)", "age_scaled"], "age"),
    ],
)
def test_the_later_of_two_exactly_collinear_columns_is_removed(
    metadata, formula, expected_columns, dropped
):
    metadata["age_scaled"] = -2.0 * metadata["age"] + 3.0
    _X, columns, _Z, _b, _r, formula_clean, messages = _build(formula, metadata)
    assert columns == expected_columns
    assert dropped not in [term.strip() for term in formula_clean.lstrip("~ ").split("+")]
    assert _mentions(messages, f"'{dropped}'")


@pytest.mark.parametrize(
    ("formula", "expected_columns", "dropped"),
    [
        ("~ arm + cohort", ["(Intercept)", "arm_B", "cohort_c2", "cohort_c3"], "cohort_c4"),
        ("~ cohort + arm", ["(Intercept)", "cohort_c2", "cohort_c3", "cohort_c4"], "arm_B"),
    ],
)
def test_only_the_redundant_column_of_a_factor_is_removed(
    metadata, formula, expected_columns, dropped
):
    """
    Arm B is cohort c4, so one column is redundant and one only. 0.1.2
    removed the whole of whichever factor was written second.
    """
    X, columns, *_rest, messages = _build(formula, metadata)
    assert columns == expected_columns
    assert _scaled_rank(X) == 4
    assert _mentions(messages, f"'{dropped}'")


def test_the_model_does_not_depend_on_the_order_of_two_overlapping_factors(metadata):
    X_one = _build("~ arm + cohort", metadata)[0]
    X_two = _build("~ cohort + arm", metadata)[0]
    assert _same_column_space(X_one, X_two)


def test_a_factor_that_repeats_another_under_other_labels_loses_every_column(metadata):
    metadata["cohort_copy"] = metadata["cohort"].str.upper()
    _X, columns, _Z, _b, _r, formula_clean, messages = _build("~ cohort + cohort_copy", metadata)
    assert columns == ["(Intercept)", "cohort_c2", "cohort_c3", "cohort_c4"]
    assert "cohort_copy" not in formula_clean
    assert _mentions(messages, "cohort_copy")


@pytest.mark.parametrize(
    ("formula", "dropped"),
    [
        ("~ age + batchnum + total", "total"),
        ("~ total + age + batchnum", "batchnum"),
        ("~ batchnum + total + age", "age"),
    ],
)
def test_a_dependence_among_three_columns_removes_the_last_of_them(metadata, formula, dropped):
    """No two of the three are collinear; the three together are. 0.1.2 removed
    whichever the pivoting picked and left the cleaned formula unchanged."""
    metadata["total"] = metadata["age"] + metadata["batchnum"]
    X, columns, _Z, _b, _r, formula_clean, messages = _build(formula, metadata)
    assert dropped not in columns and len(columns) == 3
    assert _scaled_rank(X) == 3
    assert dropped not in [term.strip() for term in formula_clean.lstrip("~ ").split("+")]
    assert _mentions(messages, f"'{dropped}'")


# =============================================================================
# 11. Not redundant: scale
# =============================================================================


@pytest.mark.parametrize("scale", [1e-12, 1e6, 1e9, 1e12, 1e15])
def test_the_scale_of_a_covariate_removes_nothing(metadata, scale):
    """At 1e9 and above, 0.1.2 removed the intercept as rank deficient."""
    metadata["big"] = _draws(1, loc=5.0) * scale
    X, columns, *_rest, messages = _build("~ sex + big", metadata)
    assert columns == ["(Intercept)", "sex_M", "big"]
    assert X.shape == (N_SAMPLES, 3)
    assert messages == []


def test_the_scale_of_a_covariate_removes_nothing_beside_a_random_effect(metadata):
    metadata["big"] = _draws(1, loc=5.0) * 1e13
    _X, columns, _Z, _b, random, _f, messages = _build("~ sex + big + (1|donor)", metadata)
    assert columns == ["(Intercept)", "sex_M", "big"]
    assert random == ["donor"]
    assert messages == []


# =============================================================================
# 12. Warn: nearly collinear columns
# =============================================================================


def test_nearly_collinear_columns_are_both_kept_with_a_message(metadata):
    """Correlation above 0.999 but not 1. 0.1.2 removed the later term."""
    metadata["age_again"] = metadata["age"] + _draws(1, scale=0.05)
    assert 0.999 < np.corrcoef(metadata["age"], metadata["age_again"])[0, 1] < 1.0

    X, columns, *_rest, messages = _build("~ age + age_again", metadata)
    assert columns == ["(Intercept)", "age", "age_again"]
    assert _scaled_rank(X) == 3
    assert _mentions(messages, "'age'", "'age_again'")


def test_nearly_collinear_columns_do_not_raise_under_raise(metadata):
    """Nothing is removed, so there is nothing to refuse."""
    metadata["age_again"] = metadata["age"] + _draws(1, scale=0.05)
    columns = _columns("~ age + age_again", metadata, on_redundant="raise")
    assert columns == ["(Intercept)", "age", "age_again"]


def test_correlated_columns_below_the_threshold_give_no_message(metadata):
    """Anchor: a correlation near 0.9 is an ordinary design."""
    metadata["related"] = metadata["age"] + _draws(1, scale=5.0)
    assert np.corrcoef(metadata["age"], metadata["related"])[0, 1] < 0.99
    assert _messages("~ age + related", metadata) == []


# =============================================================================
# 13. on_redundant="raise" turns every rewrite into an error
# =============================================================================


def _add_columns_for_rewrites(metadata):
    metadata["const"] = 1.0
    metadata["plate"] = "p1"
    metadata["subject"] = metadata["donor"].str.replace("d", "subj")
    metadata["age_scaled"] = -2.0 * metadata["age"] + 3.0
    metadata["total"] = metadata["age"] + metadata["batchnum"]
    metadata["offset"] = 1e8 + _draws(1)
    metadata["zero"] = 0.0
    metadata["only"] = "k"
    return metadata


REWRITES = [
    pytest.param("~ const + age", id="constant_fixed_variable"),
    pytest.param("~ age + (1|plate) + (1|donor)", id="grouping_variable_with_one_level"),
    pytest.param("~ donor + (1|cohort)", id="random_effect_inside_the_fixed_effects"),
    pytest.param("~ age + (1|donor) + (1|subject)", id="identical_groupings"),
    pytest.param("~ age + age_scaled", id="exactly_collinear_columns"),
    pytest.param("~ arm + cohort", id="one_redundant_column_of_a_factor"),
    pytest.param("~ age + batchnum + total", id="dependence_among_three_columns"),
    pytest.param("~ offset + age", id="covariate_constant_for_its_size"),
    pytest.param("~ 0 + zero + age", id="column_of_zeros"),
    pytest.param("~ 0 + sex + only", id="reference_coded_factor_with_one_level"),
]


@pytest.mark.parametrize("formula", REWRITES)
def test_every_rewrite_raises_under_raise_with_the_message_it_would_have_stored(metadata, formula):
    metadata = _add_columns_for_rewrites(metadata)
    stored = _messages(formula, metadata, on_redundant="drop")
    assert stored, "the design was expected to be rewritten"
    raised = _error(formula, metadata, on_redundant="raise")
    assert all(message in raised for message in stored), (stored, raised)


@pytest.mark.parametrize("formula", REWRITES)
def test_what_is_returned_after_a_rewrite_describes_one_matrix(metadata, formula):
    """Columns, names and the cleaned formula agree, and the matrix is of full rank."""
    metadata = _add_columns_for_rewrites(metadata)
    X, columns, Z, blocks, random, formula_clean, _notes = _build(formula, metadata)
    assert X.shape == (N_SAMPLES, len(columns))
    assert _scaled_rank(X) == len(columns)
    assert len(set(columns)) == len(columns)
    if Z is None:
        assert blocks is None and random is None
        assert "|" not in formula_clean
    else:
        assert Z.shape == (N_SAMPLES, sum(blocks)) and len(random) == len(blocks)

    # Building again from the cleaned formula gives the same matrix.
    X_again, columns_again, *_ = _build(formula_clean, metadata)
    assert columns_again == columns
    np.testing.assert_array_equal(X_again, X)


def test_a_rewrite_is_followed_by_the_check_of_samples_against_columns():
    """Three samples; the copy is removed, and three columns for three samples still stops."""
    rng = np.random.default_rng(11)
    small = pd.DataFrame({"x1": rng.normal(size=3), "x2": rng.normal(size=3)})
    small["x1_copy"] = small["x1"]
    message = _error("~ x1 + x2 + x1_copy", small)
    assert re.search(r"\b3 fixed-effect columns\b", message), message
    assert "x1_copy" in message, message


# =============================================================================
# 14. The intercept controls, and columns named like them
# =============================================================================


def test_unquoted_intercept_controls_are_never_read_as_columns(metadata):
    """Anchor: 0, 1 and -1 control the intercept even when a column has that name."""
    metadata["1"] = _draws(1)
    metadata["0"] = _draws(2)
    assert _columns("~ 1 + age", metadata) == ["(Intercept)", "age"]
    assert _columns("~ 0 + age", metadata) == ["age"]
    assert _columns("~ -1 + age", metadata) == ["age"]


@pytest.mark.parametrize("name", ["1", "0", "-1"])
def test_a_column_named_like_an_intercept_control_is_used_when_quoted(metadata, name):
    """0.1.2 had no way to use such a column, and skipped "1" without a message."""
    metadata[name] = _draws(1)
    X, columns, *_ = _build(f"~ `{name}` + age", metadata)
    assert columns == ["(Intercept)", name, "age"]
    np.testing.assert_array_equal(X[:, 1], metadata[name].to_numpy())


@pytest.mark.parametrize("formula", ["~ 0 + 1 + age", "~ 1 + 0 + age", "~ 1 + age - 1"])
def test_removing_the_intercept_wins_over_asking_for_it(metadata, formula):
    """Anchor: the order of the two controls does not matter."""
    assert _columns(formula, metadata) == ["age"]


# =============================================================================
# 15. The tolerance of the rank check
# =============================================================================


@pytest.mark.parametrize("argument", ["constant_tol", "corr_tol", "qr_tol"])
def test_the_tolerances_are_not_arguments(metadata, argument):
    """The thresholds are fixed. 0.1.2 took three, on scales that no longer apply."""
    with pytest.raises(TypeError, match=argument):
        _build("~ age", metadata, **{argument: 1e-3})


def test_a_covariate_that_barely_varies_for_its_size_is_removed_as_constant(metadata):
    """
    A column is redundant when what is left of it, after the columns before
    it, is below 1e-7 of its own length: the tolerance lme4 uses. Here the
    covariate varies by about 1e-8 of its size. 0.1.2 kept it and removed the
    intercept.
    """
    metadata["offset"] = 1e8 + _draws(1)
    _X, columns, _Z, _b, _r, formula_clean, messages = _build("~ offset + age", metadata)
    assert columns == ["(Intercept)", "age"]
    assert "offset" not in formula_clean
    assert _mentions(messages, "'offset'")


def test_a_covariate_that_varies_enough_for_its_size_is_kept(metadata):
    """About 1e-6 of its size: above the tolerance, so nothing is removed."""
    metadata["offset"] = 1e6 + _draws(1)
    X, columns, *_rest, messages = _build("~ offset + age", metadata)
    assert columns == ["(Intercept)", "offset", "age"]
    assert _scaled_rank(X) == 3
    assert messages == []


# =============================================================================
# 16. Columns of zeros, and a factor with one level in a no-intercept formula
# =============================================================================


@pytest.mark.parametrize(
    ("formula", "expected_columns"),
    [
        ("~ zero + age", ["(Intercept)", "age"]),
        ("~ 0 + zero + age", ["age"]),
        ("~ 0 + age + zero", ["age"]),
    ],
)
def test_a_column_of_zeros_is_removed_with_a_message(metadata, formula, expected_columns):
    """Anchor. A column of zeros adds nothing, with or without an intercept."""
    metadata["zero"] = 0.0
    _X, columns, _Z, _b, _r, formula_clean, messages = _build(formula, metadata)
    assert columns == expected_columns
    assert "zero" not in formula_clean
    assert _mentions(messages, "'zero'")


def test_a_column_of_zeros_alone_leaves_no_fixed_effect_column(metadata):
    metadata["zero"] = 0.0
    message = _error("~ 0 + zero", metadata)
    assert "fixed-effect column" in message and "'zero'" in message, message


def test_a_factor_with_one_level_is_kept_when_it_carries_every_level(metadata):
    """
    In a no-intercept formula the first factor has a column for every level.
    With one level that is a column of ones: an intercept under another name,
    as a constant numeric column is. 0.1.2 removed it.
    """
    metadata["only"] = "k"
    X, columns, *_rest, messages = _build("~ 0 + only + age", metadata)
    assert columns == ["only_k", "age"]
    assert messages == []
    np.testing.assert_array_equal(X[:, 0], np.ones(N_SAMPLES))


def test_a_factor_with_one_level_is_removed_when_it_is_reference_coded(metadata):
    """Anchor. Its one level is the reference, so it has no column to keep."""
    metadata["only"] = "k"
    for formula, expected_columns in [
        ("~ only + age", ["(Intercept)", "age"]),
        ("~ 0 + sex + only", ["sex_F", "sex_M"]),
    ]:
        _X, columns, _Z, _b, _r, formula_clean, messages = _build(formula, metadata)
        assert columns == expected_columns
        assert "only" not in formula_clean
        assert _mentions(messages, "'only'")
