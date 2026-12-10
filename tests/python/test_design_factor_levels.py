"""
The levels of each categorical fixed variable, held on the design.

A design names its columns, and under reference coding the first level of a
categorical variable has no column: nothing on the design says that it exists.
Comparing every level of a variable with every other needs all of them, so the
design holds them:

    design.factor_levels    a read-only mapping from each categorical fixed
                            variable to a tuple of its levels

The rules tested here:

    1. One entry for each categorical or text fixed variable that has a column
       in the design, in the order of the formula. A numeric or boolean
       variable, a grouping variable and the intercept have none.
    2. The levels are in the order of the coding: the order of a pandas
       Categorical without the categories that have no sample, sorted order
       for anything else. The labels are those of the metadata, not text made
       from them.
    3. A reference-coded variable has its reference level first and one more
       level than it has columns. A variable that carries a column for every
       level, in a formula without an intercept, has as many levels as
       columns.
    4. A variable removed from the design has no entry.
    5. A design without a categorical fixed variable has an empty mapping,
       never None.
    6. The mapping cannot be changed.

Not covered here: a categorical variable that keeps some of its columns and
loses others to redundancy.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from dreampy.design import build_design

N_SAMPLES = 24
STAGES = ("control", "early", "late")


@pytest.fixture
def metadata():
    """
    24 samples: 8 donors with one sample at each of three stages.

    stage    text: control, early, late
    batch    text, one per donor: b1, b2, b3
    dose     a pandas Categorical of the integers 1, 2 and 3
    sex      one value for every sample
    treated  boolean
    age      numeric
    """
    rng = np.random.default_rng(11)
    donor = np.repeat(np.arange(8), 3)
    within = np.tile(np.arange(3), 8)
    return pd.DataFrame(
        {
            "donor": [f"d{d}" for d in donor],
            "stage": [STAGES[(d + w) % 3] for d, w in zip(donor, within)],
            "batch": [f"b{d % 3 + 1}" for d in donor],
            "dose": pd.Categorical([int((d + 2 * w) % 3 + 1) for d, w in zip(donor, within)]),
            "sex": "F",
            "treated": (donor % 2 == 0),
            "age": rng.normal(50.0, 10.0, N_SAMPLES),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )


def _design(formula, metadata):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_design(formula, metadata)


def _n_columns(design, variable):
    return sum(term == variable for term in design.term_of_column)


# =============================================================================
# 1. Which variables have an entry
# =============================================================================


def test_a_text_variable_has_its_levels(metadata):
    assert _design("~ stage + age", metadata).factor_levels["stage"] == STAGES


def test_the_levels_are_a_tuple(metadata):
    assert isinstance(_design("~ stage + age", metadata).factor_levels["stage"], tuple)


def test_a_numeric_variable_has_no_entry(metadata):
    assert "age" not in _design("~ stage + age", metadata).factor_levels


def test_a_boolean_variable_has_no_entry(metadata):
    assert "treated" not in _design("~ stage + treated", metadata).factor_levels


def test_a_grouping_variable_has_no_entry(metadata):
    assert "donor" not in _design("~ stage + age + (1|donor)", metadata).factor_levels


def test_a_mixed_model_holds_the_levels_of_its_fixed_variables(metadata):
    assert _design("~ stage + age + (1|donor)", metadata).factor_levels["stage"] == STAGES


def test_the_entries_are_in_the_order_of_the_formula(metadata):
    design = _design("~ batch + age + stage", metadata)
    assert list(design.factor_levels) == ["batch", "stage"]


def test_only_the_categorical_variables_have_entries(metadata):
    design = _design("~ stage + age + treated + batch", metadata)
    assert set(design.factor_levels) == {"stage", "batch"}


# =============================================================================
# 2. The order and the labels of the levels
# =============================================================================


def test_the_order_of_a_categorical_is_kept(metadata):
    order = ["late", "control", "early"]
    metadata["stage"] = pd.Categorical(metadata["stage"], categories=order)
    assert _design("~ stage + age", metadata).factor_levels["stage"] == tuple(order)


def test_a_category_without_a_sample_is_not_a_level(metadata):
    order = ["never", "control", "early", "late"]
    metadata["stage"] = pd.Categorical(metadata["stage"], categories=order)
    assert _design("~ stage + age", metadata).factor_levels["stage"] == STAGES


def test_levels_that_are_numbers_stay_numbers(metadata):
    levels = _design("~ dose + age", metadata).factor_levels["dose"]
    assert levels == (1, 2, 3)
    assert not any(isinstance(level, str) for level in levels)


def test_each_level_but_the_reference_names_a_column(metadata):
    design = _design("~ stage + age", metadata)
    names = [f"stage_{level}" for level in design.factor_levels["stage"][1:]]
    assert all(name in design.coef_names for name in names)


# =============================================================================
# 3. Reference coding and a column for every level
# =============================================================================


def test_a_reference_coded_variable_has_one_more_level_than_columns(metadata):
    design = _design("~ stage + age", metadata)
    assert len(design.factor_levels["stage"]) == _n_columns(design, "stage") + 1


def test_the_reference_level_is_first(metadata):
    design = _design("~ stage + age", metadata)
    assert f"stage_{design.factor_levels['stage'][0]}" not in design.coef_names


def test_without_an_intercept_the_levels_are_the_same(metadata):
    assert _design("~ 0 + stage + age", metadata).factor_levels["stage"] == STAGES


def test_without_an_intercept_the_first_variable_has_a_column_for_every_level(metadata):
    design = _design("~ 0 + stage + batch", metadata)
    assert len(design.factor_levels["stage"]) == _n_columns(design, "stage")


def test_without_an_intercept_the_second_variable_is_reference_coded(metadata):
    design = _design("~ 0 + stage + batch", metadata)
    assert design.factor_levels["batch"] == ("b1", "b2", "b3")
    assert len(design.factor_levels["batch"]) == _n_columns(design, "batch") + 1


# =============================================================================
# 4 and 5. Variables removed, and designs without a categorical variable
# =============================================================================


def test_a_variable_removed_from_the_design_has_no_entry(metadata):
    design = _design("~ stage + sex", metadata)
    assert "sex" in design.dropped
    assert "sex" not in design.factor_levels


@pytest.mark.parametrize("formula", ["~ age", "~ age + treated", "~ age + (1|donor)", "~ 1"])
def test_a_design_without_a_categorical_variable_has_an_empty_mapping(metadata, formula):
    levels = _design(formula, metadata).factor_levels
    assert levels is not None
    assert len(levels) == 0


# =============================================================================
# 6. The mapping cannot be changed
# =============================================================================


def test_an_entry_cannot_be_replaced(metadata):
    design = _design("~ stage + age", metadata)
    with pytest.raises(TypeError):
        design.factor_levels["stage"] = ("a", "b")


def test_an_entry_cannot_be_added(metadata):
    design = _design("~ stage + age", metadata)
    with pytest.raises(TypeError):
        design.factor_levels["age"] = ("a", "b")


def test_the_field_cannot_be_replaced(metadata):
    design = _design("~ stage + age", metadata)
    assert design.factor_levels is not None
    with pytest.raises(AttributeError):
        design.factor_levels = {}


def test_the_levels_do_not_follow_a_later_change_of_the_metadata(metadata):
    design = _design("~ stage + age", metadata)
    metadata["stage"] = "control"
    assert design.factor_levels["stage"] == STAGES
