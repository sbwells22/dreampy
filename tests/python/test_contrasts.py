"""
Building contrasts: dreampy.contrasts.

A contrast is a weighted sum of the coefficients of a model. Nothing is fitted
here: the functions turn what a user writes into a checked matrix.

    dp.coef_names(formula, metadata)
        The coefficient names of a model, before any fit.

    dp.make_contrasts(formula, metadata, contrasts=None, pairwise=None)
        A DataFrame with one row for each coefficient and one column for each
        contrast. A design can be given in place of the formula and metadata.

        contrasts   a dictionary keyed by contrast name; each value is an
                    expression over coefficient names, or a dictionary of
                    weights
        pairwise    a categorical fixed variable, or a list of them: every
                    level against every other

    dreampy.contrasts.check_contrasts(contrasts, design)
        What fitting will call: the same matrix from a dictionary, or a
        DataFrame checked against the design. Not exported from dreampy.

The rules tested here:

     1. coef_names is the design's coefficient names.
     2. What make_contrasts returns: rows in the order of the coefficients,
        columns in the order given, floating-point values.
     3. Expressions: names, numbers, + - * /, parentheses and unary minus. A
        name that is not a valid identifier is written in backticks.
     4. A dictionary of weights gives the same column as the expression for
        the same contrast, and the two can be mixed.
     5. What an expression may not be: anything not linear in the
        coefficients, anything else Python can parse, a sum with a constant
        left over, a division by zero, a weight that is not finite.
     6. Backticks: unclosed, empty, two names with nothing between them, and
        whitespace inside them, which is part of the name.
     7. A name that is not a coefficient, with the names listed; a column that
        was removed from the design, with the design's message.
     8. Contrast names: not a coefficient name, not another contrast, text and
        not empty.
     9. A weight counts as zero when it is smaller than
        sqrt(eps) * max(1, largest absolute weight). A contrast with every
        weight zero is refused. One non-zero weight warns that the contrast
        repeats the test of a coefficient. In a design without an intercept,
        weights that do not sum to zero warn. Weights below the threshold are
        returned as they were written.
    10. Weights given as numbers: not finite, or not numbers.
    11. pairwise: the names, the signs, the order, both codings, several
        variables, with contrasts, and what is refused. A generated contrast
        with one non-zero weight does not warn.
    12. check_contrasts with a DataFrame: rows are matched by label and put in
        the order of the coefficients; what is refused. A DataFrame is checked
        for errors only and warns about nothing: what make_contrasts returns
        passes through without a warning.
    13. The arguments themselves. Metadata passed with a design is a
        ValueError, as it is from fit_models and estimate_weights.
    14. on_redundant, on make_contrasts and coef_names, as on the functions
        that fit: "raise" makes every removal from the formula an error, with
        the message the design would have stored; an unknown value is refused;
        with a design the setting has no effect, because nothing is built.

Not covered here: fitting with contrasts; a contrast that is valid for one
assay and not for another; interactions; a categorical variable that keeps
some of its columns and loses others to redundancy.
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy.design import build_design

N_SAMPLES = 24
STAGES = ("control", "early", "late")
PHASE_OF_STAGE = {"control": "healthy", "early": "early-MS", "late": "late MS"}

WITH_INTERCEPT = "~ stage + age"
WITHOUT_INTERCEPT = "~ 0 + stage + age"
AWKWARD = "~ 0 + phase + age"


# =============================================================================
# Data and helpers
# =============================================================================


@pytest.fixture
def metadata():
    """
    24 samples: 8 donors with one sample at each of three stages.

    stage          text: control, early, late
    phase          the stages under labels that are not identifiers:
                   healthy, early-MS, late MS
    batch          text, one per donor: b1, b2, b3
    arm            text, two levels
    dose           a pandas Categorical of the integers 1, 2 and 3
    sex            one value for every sample
    grp            "x" for late samples and "y" for the others, so that after
                   stage its column adds nothing
    age            numeric
    age_doubled    twice age, so that after age it adds nothing
    late_vs_early  numeric; its name is one that pairwise generates
    """
    rng = np.random.default_rng(11)
    donor = np.repeat(np.arange(8), 3)
    within = np.tile(np.arange(3), 8)
    stage = [STAGES[(d + w) % 3] for d, w in zip(donor, within)]
    age = rng.normal(50.0, 10.0, N_SAMPLES)
    return pd.DataFrame(
        {
            "donor": [f"d{d}" for d in donor],
            "stage": stage,
            "phase": [PHASE_OF_STAGE[s] for s in stage],
            "batch": [f"b{d % 3 + 1}" for d in donor],
            "arm": np.where(donor < 4, "A", "B"),
            "dose": pd.Categorical([int((d + 2 * w) % 3 + 1) for d, w in zip(donor, within)]),
            "sex": "F",
            "grp": np.where(np.array(stage) == "late", "x", "y"),
            "age": age,
            "age_doubled": 2.0 * age,
            "late_vs_early": rng.normal(0.0, 1.0, N_SAMPLES),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )


def _design(formula, metadata):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_design(formula, metadata)


def _quietly(function, *args, **settings):
    """Call a function with its warnings discarded."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **settings)


def _strictly(function, *args, **settings):
    """Call a function with any warning turned into an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return function(*args, **settings)


def _check(contrasts, design):
    from dreampy.contrasts import check_contrasts

    return check_contrasts(contrasts, design)


def _one(design, value):
    """The weights of one contrast, as an array in the order of the coefficients."""
    return _quietly(dp.make_contrasts, design, contrasts={"c": value})["c"].to_numpy()


def _weights(design, **weights):
    """An array in the order of the coefficients, from weights by name; zero elsewhere."""
    return _named(design, weights)


def _named(design, weights):
    column = np.zeros(len(design.coef_names))
    for name, weight in weights.items():
        column[design.coef_names.index(name)] = weight
    return column


def _frame(design, **columns):
    """A contrast matrix as a user would build one by hand."""
    return pd.DataFrame(
        {name: _named(design, weights) for name, weights in columns.items()},
        index=list(design.coef_names),
    )


@pytest.fixture
def with_intercept(metadata):
    """(Intercept), stage_early, stage_late, age."""
    return _design(WITH_INTERCEPT, metadata)


@pytest.fixture
def without_intercept(metadata):
    """stage_control, stage_early, stage_late, age."""
    return _design(WITHOUT_INTERCEPT, metadata)


@pytest.fixture
def awkward(metadata):
    """phase_early-MS, phase_healthy, phase_late MS, age."""
    return _design(AWKWARD, metadata)


def test_the_designs_have_the_coefficients_the_tests_assume(
    with_intercept, without_intercept, awkward
):
    assert with_intercept.coef_names == ("(Intercept)", "stage_early", "stage_late", "age")
    assert without_intercept.coef_names == ("stage_control", "stage_early", "stage_late", "age")
    assert awkward.coef_names == ("phase_early-MS", "phase_healthy", "phase_late MS", "age")


# =============================================================================
# 1. coef_names
# =============================================================================


@pytest.mark.parametrize(
    "formula", [WITH_INTERCEPT, WITHOUT_INTERCEPT, AWKWARD, "~ age + (1|donor)"]
)
def test_coef_names_are_those_of_the_design(metadata, formula):
    assert _quietly(dp.coef_names, formula, metadata) == _design(formula, metadata).coef_names


def test_coef_names_takes_a_design(with_intercept):
    assert dp.coef_names(with_intercept) == with_intercept.coef_names


def test_coef_names_is_a_tuple(metadata):
    assert isinstance(dp.coef_names(WITH_INTERCEPT, metadata), tuple)


def test_coef_names_needs_metadata_with_a_formula():
    with pytest.raises(TypeError, match="metadata"):
        dp.coef_names(WITH_INTERCEPT)


def test_coef_names_refuses_metadata_with_a_design(with_intercept, metadata):
    with pytest.raises(ValueError, match="metadata"):
        dp.coef_names(with_intercept, metadata)


# =============================================================================
# 2. What make_contrasts returns
# =============================================================================


TWO = {"late_vs_early": "stage_late - stage_early", "ms": "(stage_early + stage_late) / 2"}


def test_the_result_is_a_data_frame(with_intercept):
    assert isinstance(dp.make_contrasts(with_intercept, contrasts=TWO), pd.DataFrame)


def test_the_rows_are_the_coefficients_in_order(with_intercept):
    result = dp.make_contrasts(with_intercept, contrasts=TWO)
    assert list(result.index) == list(with_intercept.coef_names)


def test_the_columns_are_the_contrasts_in_the_order_given(with_intercept):
    reverse = dict(reversed(list(TWO.items())))
    assert list(dp.make_contrasts(with_intercept, contrasts=TWO).columns) == list(TWO)
    assert list(dp.make_contrasts(with_intercept, contrasts=reverse).columns) == list(reverse)


def test_the_values_are_floating_point(with_intercept):
    result = dp.make_contrasts(
        with_intercept, contrasts={"c": {"stage_late": 1, "stage_early": -1}}
    )
    assert all(dtype == np.float64 for dtype in result.dtypes)


def test_a_formula_and_metadata_give_what_the_design_gives(metadata, with_intercept):
    from_formula = dp.make_contrasts(WITH_INTERCEPT, metadata, contrasts=TWO)
    pd.testing.assert_frame_equal(from_formula, dp.make_contrasts(with_intercept, contrasts=TWO))


def test_a_mixed_model_has_rows_for_its_fixed_coefficients_only(metadata):
    design = _design("~ stage + age + (1|donor)", metadata)
    result = dp.make_contrasts(design, contrasts=TWO)
    assert list(result.index) == ["(Intercept)", "stage_early", "stage_late", "age"]


def test_the_design_is_not_changed(with_intercept):
    before = with_intercept.X.copy()
    dp.make_contrasts(with_intercept, contrasts=TWO)
    assert np.array_equal(with_intercept.X, before)


def test_the_dictionary_is_not_changed(with_intercept):
    given = {"c": {"stage_late": 1, "stage_early": -1}, "d": "stage_late - age"}
    copy = {"c": dict(given["c"]), "d": given["d"]}
    dp.make_contrasts(with_intercept, contrasts=given)
    assert given == copy


# =============================================================================
# 3. Expressions
# =============================================================================


EXPRESSIONS = [
    ("stage_late - stage_early", {"stage_late": 1.0, "stage_early": -1.0}),
    ("stage_late-stage_early", {"stage_late": 1.0, "stage_early": -1.0}),
    ("  stage_late - stage_early  ", {"stage_late": 1.0, "stage_early": -1.0}),
    ("-stage_early + stage_late", {"stage_late": 1.0, "stage_early": -1.0}),
    ("-(stage_early - stage_late)", {"stage_late": 1.0, "stage_early": -1.0}),
    ("--stage_late - stage_early", {"stage_late": 1.0, "stage_early": -1.0}),
    ("(stage_early + stage_late) / 2", {"stage_late": 0.5, "stage_early": 0.5}),
    ("stage_early / 2 + stage_late * (1 / 2)", {"stage_late": 0.5, "stage_early": 0.5}),
    ("0.5 * stage_early + .5 * stage_late", {"stage_late": 0.5, "stage_early": 0.5}),
    ("stage_late - 10 * age", {"stage_late": 1.0, "age": -10.0}),
    ("stage_late - age * 10", {"stage_late": 1.0, "age": -10.0}),
    ("stage_late - 1e1 * age", {"stage_late": 1.0, "age": -10.0}),
    ("stage_late - (2 + 8) * age", {"stage_late": 1.0, "age": -10.0}),
    ("stage_late - -10 * -age", {"stage_late": 1.0, "age": -10.0}),
    ("2 * (stage_late - stage_early)", {"stage_late": 2.0, "stage_early": -2.0}),
    ("(stage_late - stage_early) * 2", {"stage_late": 2.0, "stage_early": -2.0}),
    ("stage_late + stage_late - 2 * stage_early", {"stage_late": 2.0, "stage_early": -2.0}),
    ("stage_late - (stage_early - age)", {"stage_late": 1.0, "stage_early": -1.0, "age": 1.0}),
    ("((stage_late)) - ((stage_early))", {"stage_late": 1.0, "stage_early": -1.0}),
    ("stage_late - stage_early + age - age", {"stage_late": 1.0, "stage_early": -1.0}),
    ("stage_late - stage_early + 1 - 1", {"stage_late": 1.0, "stage_early": -1.0}),
    ("`stage_late` - `stage_early`", {"stage_late": 1.0, "stage_early": -1.0}),
    ("`(Intercept)` + stage_late", {"(Intercept)": 1.0, "stage_late": 1.0}),
    ("`(Intercept)`+stage_late/2", {"(Intercept)": 1.0, "stage_late": 0.5}),
]


@pytest.mark.parametrize("expression, expected", EXPRESSIONS, ids=[e for e, _ in EXPRESSIONS])
def test_an_expression_gives_its_weights(with_intercept, expression, expected):
    np.testing.assert_array_equal(
        _one(with_intercept, expression), _named(with_intercept, expected)
    )


AWKWARD_EXPRESSIONS = [
    ("`phase_late MS` - `phase_early-MS`", {"phase_late MS": 1.0, "phase_early-MS": -1.0}),
    ("`phase_late MS`-`phase_early-MS`", {"phase_late MS": 1.0, "phase_early-MS": -1.0}),
    (
        "(`phase_late MS` + `phase_early-MS`) / 2 - phase_healthy",
        {"phase_late MS": 0.5, "phase_early-MS": 0.5, "phase_healthy": -1.0},
    ),
    ("`phase_early-MS` - 10 * age + 10 * `age`", {"phase_early-MS": 1.0, "phase_healthy": 0.0}),
]


@pytest.mark.parametrize(
    "expression, expected", AWKWARD_EXPRESSIONS, ids=[e for e, _ in AWKWARD_EXPRESSIONS]
)
def test_backticks_mark_a_name_that_is_not_an_identifier(awkward, expression, expected):
    np.testing.assert_array_equal(_one(awkward, expression), _named(awkward, expected))


# =============================================================================
# 4. Dictionaries of weights
# =============================================================================


def test_a_dictionary_of_weights_gives_the_column_of_the_expression(with_intercept):
    np.testing.assert_array_equal(
        _one(with_intercept, {"stage_late": 0.5, "stage_early": 0.5, "age": -10}),
        _one(with_intercept, "(stage_late + stage_early) / 2 - 10 * age"),
    )


def test_a_dictionary_of_weights_needs_no_backticks(awkward):
    np.testing.assert_array_equal(
        _one(awkward, {"phase_late MS": 1, "phase_early-MS": -1}),
        _one(awkward, "`phase_late MS` - `phase_early-MS`"),
    )


def test_expressions_and_dictionaries_can_be_mixed(with_intercept):
    result = dp.make_contrasts(
        with_intercept,
        contrasts={"a": "stage_late - stage_early", "b": {"stage_late": 1, "age": -10}},
    )
    np.testing.assert_array_equal(
        result["a"], _weights(with_intercept, stage_late=1, stage_early=-1)
    )
    np.testing.assert_array_equal(result["b"], _weights(with_intercept, stage_late=1, age=-10))


def test_a_weight_of_zero_may_be_written(with_intercept):
    np.testing.assert_array_equal(
        _one(with_intercept, {"stage_late": 1, "stage_early": -1, "age": 0}),
        _weights(with_intercept, stage_late=1, stage_early=-1),
    )


@pytest.mark.parametrize(
    "one", [1, 1.0, np.float64(1.0), np.float32(1.0), np.int64(1), np.int8(1)], ids=repr
)
def test_a_weight_may_be_any_real_number_type(with_intercept, one):
    np.testing.assert_array_equal(
        _one(with_intercept, {"stage_late": one, "stage_early": -one}),
        _weights(with_intercept, stage_late=1, stage_early=-1),
    )


# =============================================================================
# 5. What an expression may not be
# =============================================================================


NOT_LINEAR = [
    "stage_late * stage_early",
    "age * age",
    "(stage_late - stage_early) * (age - stage_late)",
    "stage_late / age",
    "2 / age",
    "age / age",
    "1 / (stage_late - stage_early)",
]


@pytest.mark.parametrize("expression", NOT_LINEAR)
def test_an_expression_must_be_linear_in_the_coefficients(with_intercept, expression):
    with pytest.raises(ValueError, match="linear") as raised:
        _one(with_intercept, expression)
    assert expression in str(raised.value)


NOT_ALLOWED = [
    "age ** 2",
    "age // 2",
    "age % 2",
    "age @ age",
    "~age",
    "not age",
    "abs(age)",
    "age > 1",
    "age == stage_late",
    "age and stage_late",
    "age if age else stage_late",
    "age, stage_late",
    "[age]",
    "{age}",
    "age.real",
    "age[0]",
    "lambda: age",
    "(age := 1)",
    "age = 1",
    "age; stage_late",
    "age\nstage_late",
    "import os",
    "__import__('os').getcwd()",
    "'age'",
    "f'{age}'",
    "True * age",
    "age - True",
    "None",
    "2j * age",
    "age -",
    "(age - stage_late",
    "age stage_late",
    "age - $stage_late",
    "(" * 500 + "age" + ")" * 500,
]


@pytest.mark.parametrize("expression", NOT_ALLOWED, ids=[repr(e[:30]) for e in NOT_ALLOWED])
def test_an_expression_holds_names_numbers_and_arithmetic_only(with_intercept, expression):
    with pytest.raises(ValueError):
        _one(with_intercept, expression)


@pytest.mark.parametrize("expression", ["age ** 2", "abs(age)", "age > 1", "age -", "True * age"])
def test_the_error_quotes_the_expression(with_intercept, expression):
    with pytest.raises(ValueError, match=re.escape(expression)):
        _one(with_intercept, expression)


@pytest.mark.parametrize("expression", ["", " ", "\t", "\n"], ids=repr)
def test_an_empty_expression_is_refused(with_intercept, expression):
    with pytest.raises(ValueError, match="empty"):
        _one(with_intercept, expression)


@pytest.mark.parametrize(
    "expression",
    ["age + 1", "1", "1 + 2", "stage_late - stage_early - 1 + 2", "2 * (age + 1)", "(age + 1) / 2"],
)
def test_a_constant_left_over_is_refused(with_intercept, expression):
    with pytest.raises(ValueError, match="constant"):
        _one(with_intercept, expression)


@pytest.mark.parametrize(
    "expression", ["age / 0", "age / 0.0", "age / (1 - 1)", "(stage_late - age) / (2 * 0)"]
)
def test_division_by_zero_is_a_value_error(with_intercept, expression):
    with pytest.raises(ValueError, match="zero") as raised:
        _one(with_intercept, expression)
    assert expression in str(raised.value)


@pytest.mark.parametrize(
    "expression",
    ["stage_late - age / 1e-320", "stage_late - age * 1e308 * 10", "stage_late - 1e999 * age"],
)
def test_a_weight_that_is_not_finite_is_refused(with_intercept, expression):
    with pytest.raises(ValueError, match="finite"):
        _one(with_intercept, expression)


# =============================================================================
# 6. Backticks
# =============================================================================


@pytest.mark.parametrize(
    "expression",
    ["`age - stage_late", "age - stage_late`", "`age` - `stage_late", "`", "age - ` + stage_late"],
)
def test_an_unclosed_backtick_is_refused(with_intercept, expression):
    with pytest.raises(ValueError, match="backtick") as raised:
        _one(with_intercept, expression)
    assert expression in str(raised.value)


@pytest.mark.parametrize("expression", ["`` - age", "age - ``", "``"])
def test_empty_backticks_are_refused(with_intercept, expression):
    with pytest.raises(ValueError, match="backtick") as raised:
        _one(with_intercept, expression)
    assert expression in str(raised.value)


@pytest.mark.parametrize(
    "expression", ["`age``stage_late`", "`age` `stage_late`", "age `stage_late`"]
)
def test_two_names_with_nothing_between_them_are_refused(with_intercept, expression):
    with pytest.raises(ValueError) as raised:
        _one(with_intercept, expression)
    assert expression in str(raised.value)


@pytest.mark.parametrize(
    "expression", ["`age ` - stage_late", "` age` - stage_late", "`phase_late  MS` - age"]
)
def test_whitespace_inside_backticks_is_part_of_the_name(awkward, expression):
    with pytest.raises(ValueError, match="not a coefficient"):
        _one(awkward, expression.replace("stage_late", "phase_healthy"))


def test_a_backticked_name_that_is_not_a_coefficient_is_named(with_intercept):
    with pytest.raises(ValueError, match="'no such-name'"):
        _one(with_intercept, "`no such-name` - age")


def test_a_name_holding_python_code_is_only_a_name(with_intercept):
    with pytest.raises(ValueError, match="not a coefficient"):
        _one(with_intercept, "`__import__('os').getcwd()` - age")


# =============================================================================
# 7. Names that are not coefficients, and columns that were removed
# =============================================================================


@pytest.mark.parametrize(
    "value", ["stage_late - stage_middle", {"stage_late": 1, "stage_middle": -1}]
)
def test_an_unknown_name_is_named(with_intercept, value):
    with pytest.raises(ValueError, match="'stage_middle'"):
        _one(with_intercept, value)


@pytest.mark.parametrize(
    "value", ["stage_late - stage_middle", {"stage_late": 1, "stage_middle": -1}]
)
def test_an_unknown_name_lists_the_coefficients(with_intercept, value):
    with pytest.raises(ValueError) as raised:
        _one(with_intercept, value)
    assert all(f"'{name}'" in str(raised.value) for name in with_intercept.coef_names)


def test_names_are_case_sensitive(with_intercept):
    with pytest.raises(ValueError, match="'Age'"):
        _one(with_intercept, "stage_late - Age")


def test_a_variable_is_not_a_coefficient(with_intercept):
    with pytest.raises(ValueError, match="'stage'"):
        _one(with_intercept, "stage - age")


def test_the_reference_level_is_not_a_coefficient(with_intercept):
    with pytest.raises(ValueError, match="'stage_control'"):
        _one(with_intercept, "stage_late - stage_control")


def test_the_intercept_needs_its_backticks(with_intercept):
    with pytest.raises(ValueError, match="'Intercept'"):
        _one(with_intercept, "(Intercept) + stage_late")


def test_without_backticks_a_minus_sign_ends_the_name(awkward):
    # "phase_early-MS" is read as phase_early minus MS, and neither is a
    # coefficient. It is never read as the coefficient of that name.
    with pytest.raises(ValueError, match=r"'phase_early'"):
        _one(awkward, "phase_early-MS - phase_healthy")


@pytest.mark.parametrize("value", ["age_doubled - age", {"age_doubled": 1, "age": -1}])
def test_a_removed_column_is_refused_with_the_message_of_the_design(metadata, value):
    design = _design("~ stage + age + age_doubled", metadata)
    with pytest.raises(ValueError) as raised:
        _one(design, value)
    assert design.dropped["age_doubled"] in str(raised.value)


def test_a_removed_level_is_refused_with_the_message_of_the_design(metadata):
    design = _design("~ stage + grp", metadata)
    with pytest.raises(ValueError) as raised:
        _one(design, "grp_y - stage_late")
    assert design.dropped["grp_y"] in str(raised.value)


def test_a_removed_column_is_refused_even_when_it_cancels(metadata):
    design = _design("~ stage + age + age_doubled", metadata)
    with pytest.raises(ValueError, match="age_doubled"):
        _one(design, "stage_late - stage_early + age_doubled - age_doubled")


# =============================================================================
# 8. Contrast names
# =============================================================================


@pytest.mark.parametrize("name", ["age", "stage_late", "(Intercept)"])
def test_a_contrast_may_not_have_the_name_of_a_coefficient(with_intercept, name):
    with pytest.raises(ValueError, match=re.escape(f"'{name}'")):
        dp.make_contrasts(with_intercept, contrasts={name: "stage_late - stage_early"})


@pytest.mark.parametrize("name", ["Age", "stage_Late", "stage", "Intercept", "stage_control"])
def test_a_name_that_only_resembles_a_coefficient_is_allowed(with_intercept, name):
    result = dp.make_contrasts(with_intercept, contrasts={name: "stage_late - stage_early"})
    assert list(result.columns) == [name]


@pytest.mark.parametrize("name", ["late - early", "late vs early", "a:b", "`x`", "1", "später"])
def test_a_contrast_name_need_not_be_an_identifier(with_intercept, name):
    result = dp.make_contrasts(with_intercept, contrasts={name: "stage_late - stage_early"})
    assert list(result.columns) == [name]


@pytest.mark.parametrize("name", [1, 1.5, None, ("a", "b"), b"a"], ids=repr)
def test_a_contrast_name_is_text(with_intercept, name):
    with pytest.raises(TypeError, match="name"):
        dp.make_contrasts(with_intercept, contrasts={name: "stage_late - stage_early"})


@pytest.mark.parametrize("name", ["", " ", "\t"], ids=repr)
def test_a_contrast_name_is_not_empty(with_intercept, name):
    with pytest.raises(ValueError, match="name"):
        dp.make_contrasts(with_intercept, contrasts={name: "stage_late - stage_early"})


# =============================================================================
# 9. Weights that count as zero
# =============================================================================

ROUNDING = 0.1 + 0.2 - 0.3  # about 5.6e-17, and not zero


def test_the_rounding_these_tests_rely_on_is_not_zero():
    assert 0.0 < ROUNDING < 1e-15


@pytest.mark.parametrize(
    "value",
    [
        "stage_late - stage_late",
        "0 * age",
        "age * 0 + stage_late * 0",
        "0.1 * age + 0.2 * age - 0.3 * age",
        "1e-9 * (stage_late - stage_early)",
        {"stage_late": 0, "stage_early": 0},
        {"stage_late": 0.0},
        {"stage_late": 1e-9, "stage_early": -1e-9},
        {},
    ],
    ids=repr,
)
def test_a_contrast_with_every_weight_zero_is_refused(with_intercept, value):
    with pytest.raises(ValueError, match="zero"):
        dp.make_contrasts(with_intercept, contrasts={"nothing": value})


def test_the_error_for_a_zero_contrast_names_it(with_intercept):
    with pytest.raises(ValueError, match="'nothing'"):
        dp.make_contrasts(with_intercept, contrasts={"nothing": "age - age"})


def test_small_weights_above_the_threshold_are_a_contrast(with_intercept):
    np.testing.assert_array_equal(
        _one(with_intercept, {"stage_late": 1e-7, "stage_early": -1e-7}),
        _weights(with_intercept, stage_late=1e-7, stage_early=-1e-7),
    )


@pytest.mark.parametrize(
    "value",
    [
        "stage_late",
        "2 * age",
        "-stage_early",
        "stage_late + stage_early - stage_early",
        "age + 0.1 * stage_late + 0.2 * stage_late - 0.3 * stage_late",
        {"stage_late": 1},
        {"stage_late": 1, "age": 0},
        {"stage_late": 1e9, "age": 1.0},
    ],
    ids=repr,
)
def test_one_non_zero_weight_warns(with_intercept, value):
    with pytest.warns(UserWarning, match="coefficient"):
        dp.make_contrasts(with_intercept, contrasts={"c": value})


def test_the_warning_for_one_weight_names_the_contrast_and_the_coefficient(with_intercept):
    with pytest.warns(UserWarning) as caught:
        dp.make_contrasts(with_intercept, contrasts={"only_late": "2 * stage_late"})
    assert any("'only_late'" in str(w.message) and "'stage_late'" in str(w.message) for w in caught)


def test_one_non_zero_weight_is_still_returned(with_intercept):
    np.testing.assert_array_equal(
        _one(with_intercept, "2 * stage_late"), _weights(with_intercept, stage_late=2)
    )


def test_a_weight_below_the_threshold_is_returned_as_written(with_intercept):
    column = _one(with_intercept, "age + 0.1 * stage_late + 0.2 * stage_late - 0.3 * stage_late")
    assert column[with_intercept.coef_names.index("stage_late")] == ROUNDING


@pytest.mark.parametrize(
    "value",
    [
        "stage_late - stage_early",
        "(stage_early + stage_late) / 2",
        "stage_late - 10 * age",
        "`(Intercept)` + stage_late",
        {"stage_late": 1, "stage_early": 1e-7},
    ],
    ids=repr,
)
def test_with_an_intercept_two_weights_warn_about_nothing(with_intercept, value):
    _strictly(dp.make_contrasts, with_intercept, contrasts={"c": value})


@pytest.mark.parametrize(
    "value",
    [
        "(stage_early + stage_late) / 2",
        "stage_late - 10 * age",
        "stage_late + stage_early - stage_control",
        {"stage_control": 1, "stage_early": 1, "stage_late": -2 + 1e-6},
        {"stage_control": 1e-3, "stage_early": -1e-3 + 1e-7},
    ],
    ids=repr,
)
def test_without_an_intercept_weights_that_do_not_sum_to_zero_warn(without_intercept, value):
    with pytest.warns(UserWarning, match="sum to zero"):
        dp.make_contrasts(without_intercept, contrasts={"c": value})


def test_the_warning_for_the_sum_names_the_contrast(without_intercept):
    with pytest.warns(UserWarning, match="'uneven'"):
        dp.make_contrasts(without_intercept, contrasts={"uneven": "stage_late - 10 * age"})


@pytest.mark.parametrize(
    "value",
    [
        "stage_late - stage_early",
        "(stage_early + stage_late) / 2 - stage_control",
        "(stage_control + stage_early + stage_late) / 3 - age",
        # Rounding: the sum is about 5.6e-17.
        "0.1 * stage_control + 0.2 * stage_early - 0.3 * stage_late",
        # R's rule for weights no larger than one: a sum below sqrt(eps).
        {"stage_control": 1e-3, "stage_early": -1e-3 + 1e-9},
        # Large weights: the sum is 1, the threshold about 30.
        {"stage_control": 1e9, "stage_early": 1e9, "stage_late": -2e9 + 1.0},
    ],
    ids=repr,
)
def test_without_an_intercept_weights_that_sum_to_zero_warn_about_nothing(without_intercept, value):
    _strictly(dp.make_contrasts, without_intercept, contrasts={"c": value})


def test_without_an_intercept_one_weight_gets_both_warnings(without_intercept):
    with pytest.warns(UserWarning) as caught:
        dp.make_contrasts(without_intercept, contrasts={"c": "stage_late"})
    messages = [str(w.message) for w in caught]
    assert any("sum to zero" in message for message in messages)
    assert any("coefficient" in message and "sum to zero" not in message for message in messages)


def test_with_an_intercept_the_sum_is_not_checked(with_intercept):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dp.make_contrasts(with_intercept, contrasts={"c": "stage_late"})
    assert not any("sum to zero" in str(w.message) for w in caught)


def test_a_warning_for_one_contrast_does_not_stop_the_others(without_intercept):
    result = _quietly(
        dp.make_contrasts,
        without_intercept,
        contrasts={"a": "stage_late", "b": "stage_late - stage_early"},
    )
    assert list(result.columns) == ["a", "b"]


# =============================================================================
# 10. Weights given as numbers
# =============================================================================


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), -float("inf"), np.nan], ids=repr)
def test_a_weight_that_is_not_finite_is_a_value_error(with_intercept, weight):
    with pytest.raises(ValueError, match="finite"):
        _one(with_intercept, {"stage_late": 1, "stage_early": weight})


@pytest.mark.parametrize(
    "weight", ["1", None, True, False, np.True_, [1], (1,), 1j, {"a": 1}, b"1"], ids=repr
)
def test_a_weight_that_is_not_a_number_is_a_type_error(with_intercept, weight):
    with pytest.raises(TypeError, match="stage_early"):
        _one(with_intercept, {"stage_late": 1, "stage_early": weight})


@pytest.mark.parametrize("value", [1, 1.5, None, ["stage_late"], ("stage_late", 1), True], ids=repr)
def test_a_contrast_is_an_expression_or_a_dictionary(with_intercept, value):
    with pytest.raises(TypeError, match="'c'"):
        dp.make_contrasts(with_intercept, contrasts={"c": value})


# =============================================================================
# 11. pairwise
# =============================================================================

PAIRS = ["early_vs_control", "late_vs_control", "late_vs_early"]


@pytest.mark.parametrize("formula", [WITH_INTERCEPT, WITHOUT_INTERCEPT])
def test_pairwise_names_later_levels_against_earlier(metadata, formula):
    result = dp.make_contrasts(_design(formula, metadata), pairwise="stage")
    assert list(result.columns) == PAIRS


@pytest.mark.parametrize(
    "name, expected",
    [
        ("early_vs_control", {"stage_early": 1.0}),
        ("late_vs_control", {"stage_late": 1.0}),
        ("late_vs_early", {"stage_late": 1.0, "stage_early": -1.0}),
    ],
)
def test_pairwise_with_an_intercept(with_intercept, name, expected):
    result = dp.make_contrasts(with_intercept, pairwise="stage")
    np.testing.assert_array_equal(result[name], _named(with_intercept, expected))


@pytest.mark.parametrize(
    "name, expected",
    [
        ("early_vs_control", {"stage_early": 1.0, "stage_control": -1.0}),
        ("late_vs_control", {"stage_late": 1.0, "stage_control": -1.0}),
        ("late_vs_early", {"stage_late": 1.0, "stage_early": -1.0}),
    ],
)
def test_pairwise_without_an_intercept(without_intercept, name, expected):
    result = dp.make_contrasts(without_intercept, pairwise="stage")
    np.testing.assert_array_equal(result[name], _named(without_intercept, expected))


@pytest.mark.parametrize("formula", [WITH_INTERCEPT, WITHOUT_INTERCEPT])
def test_pairwise_warns_about_nothing(metadata, formula):
    _strictly(dp.make_contrasts, _design(formula, metadata), pairwise="stage")


def test_pairwise_from_a_formula_and_metadata(metadata, with_intercept):
    pd.testing.assert_frame_equal(
        dp.make_contrasts(WITH_INTERCEPT, metadata, pairwise="stage"),
        dp.make_contrasts(with_intercept, pairwise="stage"),
    )


def test_pairwise_equals_the_contrasts_written_by_hand(without_intercept):
    by_hand = dp.make_contrasts(
        without_intercept,
        contrasts={
            "early_vs_control": "stage_early - stage_control",
            "late_vs_control": "stage_late - stage_control",
            "late_vs_early": "stage_late - stage_early",
        },
    )
    pd.testing.assert_frame_equal(dp.make_contrasts(without_intercept, pairwise="stage"), by_hand)


def test_pairwise_follows_the_order_of_a_categorical(metadata):
    metadata["stage"] = pd.Categorical(metadata["stage"], categories=["late", "control", "early"])
    result = dp.make_contrasts(_design(WITH_INTERCEPT, metadata), pairwise="stage")
    assert list(result.columns) == ["control_vs_late", "early_vs_late", "early_vs_control"]


def test_pairwise_for_two_levels_is_one_contrast(metadata):
    design = _design("~ arm + age", metadata)
    result = _strictly(dp.make_contrasts, design, pairwise="arm")
    assert list(result.columns) == ["B_vs_A"]
    np.testing.assert_array_equal(result["B_vs_A"], _named(design, {"arm_B": 1.0}))


def test_pairwise_with_levels_that_are_numbers(metadata):
    design = _design("~ dose + age", metadata)
    result = dp.make_contrasts(design, pairwise="dose")
    assert list(result.columns) == ["2_vs_1", "3_vs_1", "3_vs_2"]
    np.testing.assert_array_equal(result["3_vs_2"], _named(design, {"dose_3": 1.0, "dose_2": -1.0}))


def test_pairwise_with_levels_that_are_not_identifiers(awkward):
    result = dp.make_contrasts(awkward, pairwise="phase")
    assert list(result.columns) == [
        "healthy_vs_early-MS",
        "late MS_vs_early-MS",
        "late MS_vs_healthy",
    ]
    np.testing.assert_array_equal(
        result["late MS_vs_healthy"], _named(awkward, {"phase_late MS": 1.0, "phase_healthy": -1.0})
    )


def test_pairwise_in_a_mixed_model(metadata):
    design = _design("~ stage + age + (1|donor)", metadata)
    assert list(dp.make_contrasts(design, pairwise="stage").columns) == PAIRS


def test_a_list_of_one_variable_is_that_variable(with_intercept):
    pd.testing.assert_frame_equal(
        dp.make_contrasts(with_intercept, pairwise=["stage"]),
        dp.make_contrasts(with_intercept, pairwise="stage"),
    )


@pytest.mark.parametrize("formula", ["~ stage + batch + age", "~ 0 + stage + batch + age"])
def test_several_variables_have_their_names_in_front(metadata, formula):
    result = dp.make_contrasts(_design(formula, metadata), pairwise=["stage", "batch"])
    assert list(result.columns) == [f"stage:{pair}" for pair in PAIRS] + [
        "batch:b2_vs_b1",
        "batch:b3_vs_b1",
        "batch:b3_vs_b2",
    ]


def test_several_variables_come_in_the_order_given(metadata):
    design = _design("~ stage + batch + age", metadata)
    result = dp.make_contrasts(design, pairwise=["batch", "stage"])
    assert list(result.columns)[:3] == ["batch:b2_vs_b1", "batch:b3_vs_b1", "batch:b3_vs_b2"]


def test_the_second_variable_without_an_intercept_is_reference_coded(metadata):
    design = _design("~ 0 + stage + batch + age", metadata)
    result = dp.make_contrasts(design, pairwise=["stage", "batch"])
    np.testing.assert_array_equal(result["batch:b2_vs_b1"], _named(design, {"batch_b2": 1.0}))
    np.testing.assert_array_equal(
        result["batch:b3_vs_b2"], _named(design, {"batch_b3": 1.0, "batch_b2": -1.0})
    )


def test_pairwise_columns_come_before_the_contrasts(with_intercept):
    result = dp.make_contrasts(
        with_intercept, pairwise="stage", contrasts={"ms": "(stage_early + stage_late) / 2"}
    )
    assert list(result.columns) == [*PAIRS, "ms"]


def test_a_contrast_beside_pairwise_is_checked_as_any_other(with_intercept):
    with pytest.warns(UserWarning, match="'only_late'"):
        dp.make_contrasts(with_intercept, pairwise="stage", contrasts={"only_late": "stage_late"})


def test_a_contrast_with_a_generated_name_is_refused(with_intercept):
    with pytest.raises(ValueError, match="'late_vs_early'"):
        dp.make_contrasts(
            with_intercept, pairwise="stage", contrasts={"late_vs_early": "stage_late - age"}
        )


def test_a_generated_name_that_is_a_coefficient_is_refused(metadata):
    design = _design("~ stage + late_vs_early", metadata)
    with pytest.raises(ValueError, match="'late_vs_early'"):
        dp.make_contrasts(design, pairwise="stage")


@pytest.mark.parametrize(
    "term, formula",
    [
        ("batch", WITH_INTERCEPT),
        ("nothing", WITH_INTERCEPT),
        ("stage_late", WITH_INTERCEPT),
        ("(Intercept)", WITH_INTERCEPT),
        ("Stage", WITH_INTERCEPT),
    ],
)
def test_pairwise_needs_a_variable_of_the_model(metadata, term, formula):
    with pytest.raises(ValueError, match=re.escape(f"'{term}'")) as raised:
        dp.make_contrasts(_design(formula, metadata), pairwise=term)
    assert "'stage'" in str(raised.value)


def test_pairwise_refuses_a_numeric_variable(with_intercept):
    with pytest.raises(ValueError, match="'age'") as raised:
        dp.make_contrasts(with_intercept, pairwise="age")
    assert "categorical" in str(raised.value)


def test_pairwise_refuses_a_grouping_variable(metadata):
    design = _design("~ stage + age + (1|donor)", metadata)
    with pytest.raises(ValueError, match="'donor'") as raised:
        dp.make_contrasts(design, pairwise="donor")
    assert "random" in str(raised.value) or "grouping" in str(raised.value)


def test_pairwise_refuses_a_variable_removed_from_the_design(metadata):
    design = _design("~ stage + sex", metadata)
    with pytest.raises(ValueError) as raised:
        dp.make_contrasts(design, pairwise="sex")
    assert design.dropped["sex"] in str(raised.value)


def test_pairwise_refuses_a_variable_named_twice(with_intercept):
    with pytest.raises(ValueError, match="'stage'"):
        dp.make_contrasts(with_intercept, pairwise=["stage", "stage"])


@pytest.mark.parametrize("pairwise", [[], ()], ids=repr)
def test_pairwise_refuses_an_empty_list(with_intercept, pairwise):
    with pytest.raises(ValueError, match="pairwise"):
        dp.make_contrasts(with_intercept, pairwise=pairwise)


@pytest.mark.parametrize("pairwise", [1, True, ["stage", 1], {"stage": 1}, b"stage"], ids=repr)
def test_pairwise_is_a_name_or_a_list_of_names(with_intercept, pairwise):
    with pytest.raises(TypeError, match="pairwise"):
        dp.make_contrasts(with_intercept, pairwise=pairwise)


# =============================================================================
# 12. check_contrasts
# =============================================================================


def test_a_dictionary_gives_what_make_contrasts_gives(with_intercept):
    pd.testing.assert_frame_equal(
        _check(TWO, with_intercept), dp.make_contrasts(with_intercept, contrasts=TWO)
    )


def test_a_dictionary_is_checked_as_make_contrasts_checks_it(with_intercept):
    with pytest.raises(ValueError, match="'stage_middle'"):
        _check({"c": "stage_late - stage_middle"}, with_intercept)
    with pytest.warns(UserWarning, match="coefficient"):
        _check({"c": "stage_late"}, with_intercept)


def test_a_data_frame_in_order_is_returned_equal(with_intercept):
    frame = _frame(
        with_intercept, a={"stage_late": 1, "stage_early": -1}, b={"age": 1, "stage_late": 2}
    )
    pd.testing.assert_frame_equal(_check(frame, with_intercept), frame)


def test_what_is_returned_is_not_the_frame_given(with_intercept):
    frame = _frame(with_intercept, a={"stage_late": 1, "stage_early": -1})
    result = _check(frame, with_intercept)
    result.iloc[0, 0] = 99.0
    assert frame.iloc[0, 0] == 0.0


def test_rows_in_another_order_are_matched_by_label(with_intercept):
    frame = _frame(
        with_intercept, a={"stage_late": 1, "stage_early": -1}, b={"age": 1, "stage_late": 2}
    )
    pd.testing.assert_frame_equal(_check(frame.iloc[::-1], with_intercept), frame)
    pd.testing.assert_frame_equal(_check(frame.iloc[[2, 0, 3, 1]], with_intercept), frame)


def test_whole_numbers_become_floating_point(with_intercept):
    frame = _frame(with_intercept, a={"stage_late": 1, "stage_early": -1}).astype(int)
    result = _check(frame, with_intercept)
    assert all(dtype == np.float64 for dtype in result.dtypes)
    pd.testing.assert_frame_equal(result, frame.astype(float))


def test_what_make_contrasts_returns_passes_without_a_warning(metadata):
    for formula in (WITH_INTERCEPT, WITHOUT_INTERCEPT):
        design = _design(formula, metadata)
        made = _quietly(
            dp.make_contrasts, design, pairwise="stage", contrasts={"only_late": "stage_late"}
        )
        pd.testing.assert_frame_equal(_strictly(_check, made, design), made)


def test_a_data_frame_with_one_non_zero_weight_does_not_warn(with_intercept):
    _strictly(_check, _frame(with_intercept, a={"stage_late": 1}), with_intercept)


def test_a_data_frame_whose_weights_do_not_sum_to_zero_does_not_warn(without_intercept):
    frame = _frame(without_intercept, a={"stage_late": 1, "stage_early": 1})
    _strictly(_check, frame, without_intercept)


def test_a_missing_row_is_named(with_intercept):
    frame = _frame(with_intercept, a={"stage_late": 1, "stage_early": -1}).drop(index="age")
    with pytest.raises(ValueError, match="'age'"):
        _check(frame, with_intercept)


def test_a_row_that_is_not_a_coefficient_is_named(with_intercept):
    frame = _frame(with_intercept, a={"stage_late": 1, "stage_early": -1})
    frame.loc["stage_middle"] = 0.0
    with pytest.raises(ValueError, match="'stage_middle'"):
        _check(frame, with_intercept)


def test_rows_without_labels_are_refused(with_intercept):
    frame = _frame(with_intercept, a={"stage_late": 1, "stage_early": -1}).reset_index(drop=True)
    with pytest.raises(ValueError, match="row"):
        _check(frame, with_intercept)


def test_a_row_for_a_removed_column_gets_the_message_of_the_design(metadata):
    design = _design("~ stage + age + age_doubled", metadata)
    frame = _frame(design, a={"stage_late": 1, "stage_early": -1})
    frame.loc["age_doubled"] = 0.0
    with pytest.raises(ValueError) as raised:
        _check(frame, design)
    assert design.dropped["age_doubled"] in str(raised.value)


def test_a_row_label_given_twice_is_refused(with_intercept):
    frame = _frame(with_intercept, a={"stage_late": 1, "stage_early": -1})
    with pytest.raises(ValueError, match="'age'"):
        _check(pd.concat([frame, frame.loc[["age"]]]), with_intercept)


def test_a_column_name_given_twice_is_refused(with_intercept):
    frame = _frame(with_intercept, a={"stage_late": 1, "stage_early": -1})
    with pytest.raises(ValueError, match="'a'"):
        _check(pd.concat([frame, frame], axis=1), with_intercept)


def test_a_column_with_the_name_of_a_coefficient_is_refused(with_intercept):
    frame = _frame(with_intercept, age={"stage_late": 1, "stage_early": -1})
    with pytest.raises(ValueError, match="'age'"):
        _check(frame, with_intercept)


def test_a_column_name_that_is_not_text_is_refused(with_intercept):
    frame = _frame(with_intercept, a={"stage_late": 1, "stage_early": -1})
    frame.columns = [0]
    with pytest.raises(TypeError, match="name"):
        _check(frame, with_intercept)


def test_a_data_frame_without_columns_is_refused(with_intercept):
    with pytest.raises(ValueError, match="no contrast"):
        _check(pd.DataFrame(index=list(with_intercept.coef_names)), with_intercept)


@pytest.mark.parametrize("weights", [{}, {"stage_late": 1e-9, "stage_early": -1e-9}], ids=repr)
def test_a_column_with_every_weight_zero_is_refused(with_intercept, weights):
    frame = _frame(with_intercept, a={"stage_late": 1, "stage_early": -1}, nothing=weights)
    with pytest.raises(ValueError, match="'nothing'"):
        _check(frame, with_intercept)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf], ids=repr)
def test_a_value_that_is_not_finite_is_refused(with_intercept, value):
    frame = _frame(with_intercept, a={"stage_late": 1, "stage_early": -1})
    frame.loc["age", "a"] = value
    with pytest.raises(ValueError, match="finite"):
        _check(frame, with_intercept)


@pytest.mark.parametrize("kind", [str, object, bool, complex], ids=lambda kind: kind.__name__)
def test_values_that_are_not_real_numbers_are_refused(with_intercept, kind):
    frame = _frame(with_intercept, a={"stage_late": 1, "stage_early": -1}).astype(kind)
    with pytest.raises(TypeError, match="'a'"):
        _check(frame, with_intercept)


@pytest.mark.parametrize(
    "contrasts", [None, "stage_late - stage_early", ["stage_late"], 1, np.eye(4)], ids=repr
)
def test_contrasts_are_a_dictionary_or_a_data_frame(with_intercept, contrasts):
    with pytest.raises(TypeError, match="contrasts"):
        _check(contrasts, with_intercept)


def test_check_contrasts_needs_a_design(metadata):
    with pytest.raises(TypeError, match="design"):
        _check(TWO, WITH_INTERCEPT)


# =============================================================================
# 13. The arguments of make_contrasts
# =============================================================================


def test_contrasts_or_pairwise_is_needed(with_intercept):
    with pytest.raises(ValueError, match="pairwise"):
        dp.make_contrasts(with_intercept)


def test_an_empty_dictionary_is_refused(with_intercept):
    with pytest.raises(ValueError, match="no contrast"):
        dp.make_contrasts(with_intercept, contrasts={})


@pytest.mark.parametrize(
    "contrasts", ["stage_late - stage_early", ["stage_late - stage_early"], 1], ids=repr
)
def test_make_contrasts_takes_a_dictionary(with_intercept, contrasts):
    with pytest.raises(TypeError, match="contrasts"):
        dp.make_contrasts(with_intercept, contrasts=contrasts)


def test_make_contrasts_does_not_take_a_data_frame(with_intercept):
    frame = _frame(with_intercept, a={"stage_late": 1, "stage_early": -1})
    with pytest.raises(TypeError, match="contrasts"):
        dp.make_contrasts(with_intercept, contrasts=frame)


def test_a_formula_needs_metadata():
    with pytest.raises(TypeError, match="metadata"):
        dp.make_contrasts(WITH_INTERCEPT, contrasts=TWO)


def test_a_design_refuses_metadata(with_intercept, metadata):
    with pytest.raises(ValueError, match="metadata"):
        dp.make_contrasts(with_intercept, metadata, contrasts=TWO)


@pytest.mark.parametrize("formula", [None, 1, ["~ stage"]], ids=repr)
def test_the_first_argument_is_a_formula_or_a_design(metadata, formula):
    with pytest.raises(TypeError):
        dp.make_contrasts(formula, metadata, contrasts=TWO)


def test_a_formula_the_design_refuses_raises_its_error(metadata):
    with pytest.raises(ValueError, match="nothing"):
        dp.make_contrasts("~ stage + nothing", metadata, contrasts=TWO)


def test_the_warnings_of_the_design_are_issued_once(metadata):
    with pytest.warns(dp.DesignWarning) as caught:
        dp.make_contrasts("~ stage + age + age_doubled", metadata, contrasts=TWO)
    assert sum("age_doubled" in str(w.message) for w in caught) == 1


# =============================================================================
# 14. on_redundant
# =============================================================================

REWRITTEN = "~ stage + age + age_doubled"


def _builders():
    return [
        pytest.param(
            lambda *a, **k: dp.make_contrasts(*a, contrasts=TWO, **k), id="make_contrasts"
        ),
        pytest.param(lambda *a, **k: dp.coef_names(*a, **k), id="coef_names"),
    ]


@pytest.mark.parametrize("build", _builders())
def test_on_redundant_raise_refuses_a_formula_that_would_be_rewritten(metadata, build):
    stored = _design(REWRITTEN, metadata).dropped["age_doubled"]
    with pytest.raises(ValueError) as raised:
        build(REWRITTEN, metadata, on_redundant="raise")
    assert stored in str(raised.value)


@pytest.mark.parametrize("build", _builders())
def test_on_redundant_raise_changes_nothing_where_nothing_is_redundant(metadata, build):
    strict = _strictly(build, WITH_INTERCEPT, metadata, on_redundant="raise")
    usual = _strictly(build, WITH_INTERCEPT, metadata)
    if isinstance(usual, pd.DataFrame):
        pd.testing.assert_frame_equal(strict, usual)
    else:
        assert strict == usual


@pytest.mark.parametrize("build", _builders())
def test_on_redundant_drop_is_the_default(metadata, build):
    named = _quietly(build, REWRITTEN, metadata, on_redundant="drop")
    usual = _quietly(build, REWRITTEN, metadata)
    if isinstance(usual, pd.DataFrame):
        pd.testing.assert_frame_equal(named, usual)
    else:
        assert named == usual


@pytest.mark.parametrize("build", _builders())
@pytest.mark.parametrize("value", ["warn", "Drop", "", None, True], ids=repr)
def test_an_unknown_value_of_on_redundant_is_refused(metadata, build, value):
    with pytest.raises(ValueError, match="on_redundant"):
        build(WITH_INTERCEPT, metadata, on_redundant=value)


@pytest.mark.parametrize("build", _builders())
def test_with_a_design_on_redundant_has_no_effect(metadata, build):
    design = _design(REWRITTEN, metadata)
    assert "age_doubled" in design.dropped
    strict = _strictly(build, design, on_redundant="raise")
    usual = _strictly(build, design)
    if isinstance(usual, pd.DataFrame):
        pd.testing.assert_frame_equal(strict, usual)
    else:
        assert strict == usual


def test_on_redundant_raise_with_pairwise(metadata):
    with pytest.raises(ValueError, match="age_doubled"):
        dp.make_contrasts(REWRITTEN, metadata, pairwise="stage", on_redundant="raise")


def test_on_redundant_is_given_by_name(metadata):
    with pytest.raises(TypeError):
        dp.make_contrasts(WITH_INTERCEPT, metadata, TWO, None, "raise")
