"""
The design object: dreampy.design.build_design and what it returns.

A formula does not change between estimating weights, building contrasts and
fitting. dreampy 0.1.2 nevertheless parsed, checked and cleaned it on every
call, returned seven loose values, and threw away two things later steps need:
which term each column belongs to, and the order of the members of each
grouping variable.

build_design does that work once and returns one object that cannot be
changed. build_model_matrices stays as a wrapper that returns the seven values
it always did, and validate_formula runs the same checks and raises the same
errors.

The checks themselves are tested in test_formula_and_design_checks.py. What is
tested here is what the object holds, that it agrees with the wrapper, how
messages are issued as warnings, and that validate_formula and build_design
never disagree.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy.design import Design, DesignWarning, build_design, build_model_matrices
from dreampy.formula import Formula, validate_formula

N_SAMPLES = 24


@pytest.fixture
def metadata():
    """
    24 samples.

    donor    12 donors, two samples each
    cohort   4 cohorts of three donors each, so donors are nested in cohorts
    arm      arm A is cohorts c1 to c3, arm B is cohort c4 alone
    sex      alternates, so it varies within every donor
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
            "sex": np.tile(["F", "M"], 12),
            "age": rng.normal(50.0, 10.0, N_SAMPLES),
            "batchnum": np.tile([1, 2, 3, 4], 6),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )


def _quietly(function, *args, **settings):
    """Call a function with its warnings discarded."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **settings)


def _design(formula, metadata, **settings):
    return _quietly(build_design, formula, metadata, **settings)


def _design_warnings(function, *args, **settings):
    """Call a function and return its result and the text of each DesignWarning it issued."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function(*args, **settings)
    return result, [str(w.message) for w in caught if issubclass(w.category, DesignWarning)]


def _error_text(function, *args, **settings):
    """Require a ValueError and return its text."""
    with pytest.raises(ValueError) as error:
        _quietly(function, *args, **settings)
    return str(error.value)


# =============================================================================
# 1. What a design holds: the fixed part
# =============================================================================


def test_build_design_returns_a_design(metadata):
    design = _design("~ sex + age", metadata)
    assert isinstance(design, Design)
    assert design.on_redundant == "drop"
    assert _design("~ sex + age", metadata, on_redundant="raise").on_redundant == "raise"


def test_the_fixed_part(metadata):
    design = _design("~ sex + age + cohort", metadata)
    assert design.coef_names == (
        "(Intercept)",
        "sex_M",
        "age",
        "cohort_c2",
        "cohort_c3",
        "cohort_c4",
    )
    assert design.term_of_column == (None, "sex", "age", "cohort", "cohort", "cohort")
    assert design.has_intercept is True
    assert design.X.shape == (N_SAMPLES, 6)
    assert design.X.dtype == np.float64
    np.testing.assert_array_equal(design.X[:, 0], np.ones(N_SAMPLES))
    np.testing.assert_array_equal(design.X[:, 2], metadata["age"].to_numpy())


def test_the_fixed_part_without_an_intercept(metadata):
    """The first factor carries a column for every level."""
    design = _design("~ 0 + cohort + sex", metadata)
    assert design.coef_names == ("cohort_c1", "cohort_c2", "cohort_c3", "cohort_c4", "sex_M")
    assert design.term_of_column == ("cohort", "cohort", "cohort", "cohort", "sex")
    assert design.has_intercept is False


def test_the_formula_as_given_and_as_cleaned(metadata):
    metadata["const"] = 1.0
    design = _design("expression ~ const + age - 1 + ( 1 | donor )", metadata)

    assert isinstance(design.formula_given, Formula)
    assert design.formula_given.original == "expression ~ const + age - 1 + ( 1 | donor )"
    assert design.formula_given.to_string() == "~ 0 + const + age + (1|donor)"

    assert isinstance(design.formula, Formula)
    assert design.formula.to_string() == "~ 0 + const + age + (1|donor)"
    assert design.formula.resolved is True


def test_the_cleaned_formula_leaves_out_what_was_removed(metadata):
    metadata["const"] = 1.0
    metadata["plate"] = "p1"
    design = _design("~ const + age + (1|plate) + (1|donor)", metadata)
    assert design.formula_given.to_string() == "~ const + age + (1|plate) + (1|donor)"
    assert design.formula.to_string() == "~ age + (1|donor)"


def test_a_factor_that_loses_one_column_stays_in_the_cleaned_formula(metadata):
    """Arm B is cohort c4, so cohort_c4 is redundant; the cohort term is still in the model."""
    design = _design("~ arm + cohort", metadata)
    assert design.coef_names == ("(Intercept)", "arm_B", "cohort_c2", "cohort_c3")
    assert design.term_of_column == (None, "arm", "cohort", "cohort")
    assert design.formula.to_string() == "~ arm + cohort"


def test_the_samples(metadata):
    design = _design("~ sex + age", metadata)
    assert design.n_samples == N_SAMPLES
    assert list(design.sample_names) == list(metadata.index)


# =============================================================================
# 2. What a design holds: the random part
# =============================================================================


def test_the_random_part(metadata):
    design = _design("~ age + (1|donor) + (1|cohort)", metadata)
    assert design.is_mixed is True
    assert design.grouping_names == ("donor", "cohort")
    assert design.block_sizes == (12, 4)
    assert design.Z.shape == (N_SAMPLES, 16)
    assert design.Z.dtype == np.float64
    assert set(design.grouping_levels) == set(design.grouping_index) == {"donor", "cohort"}


def test_member_labels_are_in_column_order_and_the_index_points_into_them(metadata):
    design = _design("~ age + (1|donor) + (1|cohort)", metadata)

    for name in design.grouping_names:
        levels = np.asarray(design.grouping_levels[name])
        index = np.asarray(design.grouping_index[name])
        assert list(levels) == sorted(set(metadata[name]))
        assert index.shape == (N_SAMPLES,)
        assert np.issubdtype(index.dtype, np.integer)
        assert list(levels[index]) == list(metadata[name])


def test_Z_is_the_indicator_matrix_of_the_index(metadata):
    """One block of columns per grouping variable, in the order of the formula."""
    design = _design("~ age + (1|donor) + (1|cohort)", metadata)

    expected = np.zeros((N_SAMPLES, 16))
    offset = 0
    for name, size in zip(design.grouping_names, design.block_sizes):
        expected[np.arange(N_SAMPLES), offset + np.asarray(design.grouping_index[name])] = 1.0
        offset += size

    np.testing.assert_array_equal(design.Z, expected)
    np.testing.assert_array_equal(design.Z.sum(axis=1), np.full(N_SAMPLES, 2.0))


def test_member_labels_keep_their_type(metadata):
    """Numeric labels stay numbers; they are not turned into text."""
    design = _design("~ age + (1|batchnum)", metadata)
    levels = np.asarray(design.grouping_levels["batchnum"])
    assert list(levels) == [1, 2, 3, 4]
    assert np.issubdtype(levels.dtype, np.integer)


def test_member_order_does_not_depend_on_the_order_of_the_samples(metadata):
    shuffled = metadata.iloc[np.random.default_rng(11).permutation(N_SAMPLES)]
    design = _design("~ age + (1|donor)", shuffled)
    levels = np.asarray(design.grouping_levels["donor"])
    assert list(levels) == sorted(set(metadata["donor"]))
    assert list(levels[np.asarray(design.grouping_index["donor"])]) == list(shuffled["donor"])


def test_a_fixed_effects_design_has_no_random_part(metadata):
    design = _design("~ sex + age", metadata)
    assert design.is_mixed is False
    assert design.Z is None
    assert design.block_sizes is None
    assert design.grouping_names is None
    assert design.grouping_levels is None
    assert design.grouping_index is None


def test_a_design_that_loses_every_random_effect_is_a_fixed_effects_design(metadata):
    """Donors are nested in cohorts, so the fixed donor columns absorb the cohort effect."""
    design = _design("~ donor + (1|cohort)", metadata)
    assert design.is_mixed is False
    assert design.Z is None and design.grouping_names is None
    assert design.formula.to_string() == "~ donor"
    assert any("fixed-effects" in message for message in design.messages), design.messages


# =============================================================================
# 3. Messages, and what was removed
# =============================================================================


def test_a_design_with_nothing_redundant_has_no_messages(metadata):
    design = _design("~ sex + age + (1|donor)", metadata)
    assert design.messages == ()
    assert dict(design.dropped) == {}


def test_what_was_removed_is_listed_with_its_message(metadata):
    """A removed column, a removed fixed variable and a removed grouping variable."""
    metadata["const"] = "k"
    metadata["plate"] = "p1"
    design = _design("~ const + arm + cohort + (1|plate) + (1|donor)", metadata)

    assert set(design.dropped) == {"const", "cohort_c4", "plate"}
    for name, message in design.dropped.items():
        assert message in design.messages
        assert name in message
    assert "Dropped random effect (1|plate)" in design.dropped["plate"]
    assert len(design.messages) == 3


def test_a_removed_numeric_variable_is_listed_under_its_name(metadata):
    metadata["age_scaled"] = -2.0 * metadata["age"] + 3.0
    design = _design("~ age + age_scaled", metadata)
    assert set(design.dropped) == {"age_scaled"}


def test_a_message_of_the_warn_kind_removes_nothing(metadata):
    rng = np.random.default_rng(11)
    rng.normal(size=N_SAMPLES)
    metadata["age_again"] = metadata["age"] + 0.05 * rng.normal(size=N_SAMPLES)

    design = _design("~ age + age_again", metadata)
    assert design.coef_names == ("(Intercept)", "age", "age_again")
    assert len(design.messages) == 1
    assert dict(design.dropped) == {}


# =============================================================================
# 4. A design does not change
# =============================================================================


@pytest.mark.parametrize(
    "attribute",
    [
        "X",
        "Z",
        "coef_names",
        "term_of_column",
        "formula",
        "formula_given",
        "messages",
        "dropped",
        "grouping_levels",
        "grouping_index",
        "block_sizes",
        "sample_names",
        "is_mixed",
    ],
)
def test_no_attribute_of_a_design_can_be_reassigned(metadata, attribute):
    design = _design("~ sex + age + (1|donor)", metadata)
    with pytest.raises(AttributeError):
        setattr(design, attribute, None)


def test_the_arrays_of_a_design_are_read_only(metadata):
    design = _design("~ sex + age + (1|donor)", metadata)
    arrays = [
        design.X,
        design.Z,
        np.asarray(design.sample_names),
        design.grouping_levels["donor"],
        design.grouping_index["donor"],
    ]
    for array in arrays:
        assert isinstance(array, np.ndarray)
        assert array.flags.writeable is False
    with pytest.raises(ValueError):
        design.X[0, 0] = 5.0
    with pytest.raises(ValueError):
        design.Z[0, 0] = 5.0


def test_the_collections_of_a_design_cannot_be_changed(metadata):
    metadata["plate"] = "p1"
    design = _design("~ sex + age + (1|plate) + (1|donor)", metadata)

    for sequence in (
        design.coef_names,
        design.term_of_column,
        design.block_sizes,
        design.grouping_names,
        design.messages,
    ):
        assert isinstance(sequence, tuple)

    with pytest.raises(TypeError):
        design.dropped["plate"] = "changed"
    with pytest.raises(TypeError):
        design.grouping_levels["donor"] = np.array(["x"])
    with pytest.raises(TypeError):
        design.grouping_index["other"] = np.zeros(N_SAMPLES, dtype=int)


def test_a_design_does_not_follow_later_changes_to_the_metadata(metadata):
    """The design holds its own copy of what it needs, and no metadata."""
    design = _design("~ sex + age + (1|donor)", metadata)
    X_before = design.X.copy()
    Z_before = design.Z.copy()
    age_before = metadata["age"].to_numpy().copy()

    metadata["age"] = 0.0
    metadata["donor"] = "d00"
    metadata.index = [f"renamed{i}" for i in range(N_SAMPLES)]

    np.testing.assert_array_equal(design.X, X_before)
    np.testing.assert_array_equal(design.X[:, 2], age_before)
    np.testing.assert_array_equal(design.Z, Z_before)
    assert list(design.sample_names) == [f"s{i:02d}" for i in range(N_SAMPLES)]


def test_building_a_design_does_not_change_the_metadata(metadata):
    metadata["const"] = 1.0
    before = metadata.copy(deep=True)
    _design("~ const + arm + cohort + (1|donor)", metadata)
    pd.testing.assert_frame_equal(metadata, before)


# =============================================================================
# 5. The formula may be text or a Formula
# =============================================================================


@pytest.mark.parametrize("with_columns", [True, False])
def test_a_formula_object_gives_the_same_design_as_its_text(metadata, with_columns):
    text = "~ sex + age + (1|donor)"
    columns = metadata.columns if with_columns else None
    from_text = _design(text, metadata)
    from_object = _design(Formula(text, columns=columns), metadata)

    assert from_object.coef_names == from_text.coef_names
    assert from_object.grouping_names == from_text.grouping_names
    np.testing.assert_array_equal(from_object.X, from_text.X)
    np.testing.assert_array_equal(from_object.Z, from_text.Z)
    assert from_object.formula == from_text.formula


def test_a_formula_object_is_checked_against_the_metadata_it_is_used_with(metadata):
    """A formula parsed without column names can name a variable that is not there."""
    formula = Formula("~ sex + agee")
    assert "'agee' is not a column in the metadata" in _error_text(build_design, formula, metadata)


# =============================================================================
# 6. Messages are issued as warnings of one kind
# =============================================================================


def test_design_warning_is_a_user_warning():
    assert issubclass(DesignWarning, UserWarning)


def test_each_message_is_issued_once_as_a_design_warning(metadata):
    metadata["const"] = 1.0
    metadata["plate"] = "p1"
    design, issued = _design_warnings(
        build_design, "~ const + age + (1|plate) + (1|donor)", metadata
    )
    assert len(design.messages) == 2
    assert sorted(issued) == sorted(design.messages)


def test_a_message_of_the_warn_kind_is_issued_under_either_setting(metadata):
    rng = np.random.default_rng(11)
    rng.normal(size=N_SAMPLES)
    metadata["age_again"] = metadata["age"] + 0.05 * rng.normal(size=N_SAMPLES)

    for on_redundant in ("drop", "raise"):
        design, issued = _design_warnings(
            build_design, "~ age + age_again", metadata, on_redundant=on_redundant
        )
        assert len(issued) == 1
        assert issued == list(design.messages)


def test_a_design_with_nothing_redundant_issues_no_warning(metadata):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build_design("~ sex + age + (1|donor) + (1|cohort)", metadata)


def test_no_warning_is_issued_when_the_design_cannot_be_built():
    """
    Three samples; the copy is removed, and three columns for three samples
    still stops. The error reports the removal, so a warning ahead of it would
    read as a diagnosis of the design.
    """
    rng = np.random.default_rng(11)
    small = pd.DataFrame({"x1": rng.normal(size=3), "x2": rng.normal(size=3)})
    small["x1_copy"] = small["x1"]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="x1_copy"):
            build_design("~ x1 + x2 + x1_copy", small)
    assert [w for w in caught if issubclass(w.category, DesignWarning)] == []


def test_a_rewrite_under_raise_issues_no_warning(metadata):
    metadata["const"] = 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="'const'"):
            build_design("~ const + age", metadata, on_redundant="raise")
    assert [w for w in caught if issubclass(w.category, DesignWarning)] == []


def test_design_warnings_can_be_filtered_without_hiding_other_warnings(metadata):
    metadata["const"] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", DesignWarning)
        design = build_design("~ const + age", metadata)
    assert len(design.messages) == 1


# =============================================================================
# 7. build_model_matrices is a wrapper around the design
# =============================================================================

WRAPPED = [
    pytest.param("~ sex + age", id="fixed_effects"),
    pytest.param("~ 0 + cohort + age", id="no_intercept"),
    pytest.param("~ sex + age + (1|donor) + (1|cohort)", id="two_random_effects"),
    pytest.param("~ const + arm + cohort + (1|plate) + (1|donor)", id="rewritten"),
    pytest.param("~ donor + (1|cohort)", id="every_random_effect_removed"),
]


@pytest.mark.parametrize("formula", WRAPPED)
def test_the_wrapper_returns_what_the_design_holds(metadata, formula):
    metadata["const"] = 1.0
    metadata["plate"] = "p1"
    design = _design(formula, metadata)
    X, coef_names, Z, block_sizes, re_names, formula_clean, messages = _quietly(
        build_model_matrices, formula, metadata, verbose=False
    )

    np.testing.assert_array_equal(X, design.X)
    assert coef_names == list(design.coef_names)
    assert formula_clean == design.formula.to_string()
    assert messages == list(design.messages)
    if design.is_mixed:
        np.testing.assert_array_equal(Z, design.Z)
        assert block_sizes == list(design.block_sizes)
        assert re_names == list(design.grouping_names)
    else:
        assert Z is None and block_sizes is None and re_names is None


def test_the_wrapper_returns_lists_as_it_always_did(metadata):
    """Anchor: callers compare these with lists."""
    _X, coef_names, _Z, block_sizes, re_names, formula_clean, messages = _quietly(
        build_model_matrices, "~ sex + age + (1|donor)", metadata, verbose=False
    )
    assert isinstance(coef_names, list) and isinstance(messages, list)
    assert isinstance(block_sizes, list) and isinstance(re_names, list)
    assert isinstance(formula_clean, str)


def test_the_wrapper_takes_the_setting(metadata):
    metadata["const"] = 1.0
    assert "'const'" in _error_text(
        build_model_matrices, "~ const + age", metadata, verbose=False, on_redundant="raise"
    )


def test_the_wrapper_warns_only_when_verbose(metadata):
    """As in 0.1.2. build_design itself always warns."""
    metadata["const"] = 1.0

    result, issued = _design_warnings(build_model_matrices, "~ const + age", metadata, verbose=True)
    assert issued == result[6] and len(issued) == 1

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = build_model_matrices("~ const + age", metadata, verbose=False)
    assert quiet[6] == result[6]


@pytest.mark.parametrize("verbose", [True, False])
def test_nothing_is_printed(metadata, capsys, verbose):
    """0.1.2 printed a summary line from the design code when verbose."""
    metadata["const"] = 1.0
    _quietly(build_model_matrices, "~ const + age + (1|donor)", metadata, verbose=verbose)
    _quietly(build_design, "~ const + age + (1|donor)", metadata)
    printed = capsys.readouterr()
    assert printed.out == "" and printed.err == ""


# =============================================================================
# 8. validate_formula runs the same checks
# =============================================================================

CANNOT_BE_USED = [
    pytest.param("", id="empty"),
    pytest.param("age + sex", id="no_tilde"),
    pytest.param("~ sex + agee", id="unknown_variable"),
    pytest.param("~ sex:age", id="interaction"),
    pytest.param("~ age + (age|donor)", id="random_slope"),
    pytest.param("~ age + (1|doner)", id="unknown_grouping_variable"),
    pytest.param("~ cohort + (1|cohort)", id="fixed_and_grouping"),
    pytest.param("~ age + (1|sample)", id="one_level_per_sample"),
    pytest.param("~ sex + gappy", id="missing_values"),
    pytest.param("~ sex + endless", id="non_finite_value"),
    pytest.param("~ 0 + (1|donor)", id="no_fixed_column"),
    pytest.param("~ wide + age + sex", id="too_few_samples"),
]

CAN_BE_USED = [
    pytest.param("~ 1", id="intercept_only"),
    pytest.param("~ sex + age", id="fixed_effects"),
    pytest.param("~ 0 + cohort + age", id="no_intercept"),
    pytest.param("expression ~ sex + age - 1", id="left_hand_side_and_minus_one"),
    pytest.param("~ sex + age + (1|donor) + (1|cohort)", id="two_random_effects"),
    pytest.param("~ arm + (1|cohort)", id="one_level_coincides"),
]


def _with_awkward_columns(metadata):
    metadata["sample"] = metadata.index
    metadata["gappy"] = metadata["age"].where(np.arange(N_SAMPLES) != 3)
    metadata["endless"] = metadata["age"].where(np.arange(N_SAMPLES) != 3, np.inf)
    # 23 levels in 24 samples: with the intercept and age, as many columns as samples.
    metadata["wide"] = [f"w{i:02d}" for i in range(23)] + ["w00"]
    return metadata


@pytest.mark.parametrize("on_redundant", ["drop", "raise"])
@pytest.mark.parametrize("formula", CANNOT_BE_USED)
def test_validate_formula_raises_what_build_design_raises(metadata, formula, on_redundant):
    metadata = _with_awkward_columns(metadata)
    from_design = _error_text(build_design, formula, metadata, on_redundant=on_redundant)
    from_validation = _error_text(validate_formula, formula, metadata, on_redundant=on_redundant)
    assert from_validation == from_design


@pytest.mark.parametrize("on_redundant", ["drop", "raise"])
@pytest.mark.parametrize("formula", CAN_BE_USED)
def test_validate_formula_accepts_what_build_design_accepts(metadata, formula, on_redundant):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        design = build_design(formula, metadata, on_redundant=on_redundant)
        validated = validate_formula(formula, metadata, on_redundant=on_redundant)
    assert isinstance(validated, Formula)
    assert validated == design.formula_given


def test_validate_formula_returns_the_formula_as_written(metadata):
    """What was removed is on the design; the formula returned is the one given."""
    metadata["const"] = 1.0
    validated = _quietly(validate_formula, "expression ~ const + age", metadata)
    assert validated.original == "expression ~ const + age"
    assert validated.to_string() == "~ const + age"
    assert validated.resolved is True
    assert validated == Formula("~ const + age", columns=metadata.columns)


def test_validate_formula_warns_as_build_design_does(metadata):
    metadata["const"] = 1.0
    metadata["plate"] = "p1"
    formula = "~ const + age + (1|plate) + (1|donor)"
    _design_object, from_design = _design_warnings(build_design, formula, metadata)
    _formula_object, from_validation = _design_warnings(validate_formula, formula, metadata)
    assert len(from_design) == 2
    assert from_validation == from_design


def test_validate_formula_raises_on_a_rewrite_under_raise(metadata):
    metadata["const"] = 1.0
    from_design = _error_text(build_design, "~ const + age", metadata, on_redundant="raise")
    from_validation = _error_text(validate_formula, "~ const + age", metadata, on_redundant="raise")
    assert "'const'" in from_validation
    assert from_validation == from_design


def test_validate_formula_refuses_an_unknown_setting(metadata):
    message = _error_text(validate_formula, "~ age", metadata, on_redundant="warn")
    assert "'drop'" in message and "'raise'" in message, message


def test_validate_formula_requires_metadata():
    """0.1.2 took a formula alone and checked its syntax only."""
    with pytest.raises(TypeError, match="metadata"):
        validate_formula("~ age")


def test_validate_formula_takes_a_formula_object(metadata):
    validated = _quietly(validate_formula, Formula("~ sex + age"), metadata)
    assert validated == Formula("~ sex + age", columns=metadata.columns)
    assert "'agee' is not a column in the metadata" in _error_text(
        validate_formula, Formula("~ sex + agee"), metadata
    )


# =============================================================================
# 9. Names at the top of the package
# =============================================================================


@pytest.mark.parametrize(
    "name", ["Design", "DesignWarning", "build_design", "Formula", "Term", "validate_formula"]
)
def test_the_design_names_are_importable_from_dreampy(name):
    assert hasattr(dp, name)
    assert name in dp.__all__
