"""
The formula parser: dreampy.formula.Formula and its terms.

dreampy 0.1.2 parsed a formula in seven places, which did not agree on every
input. There is now one parser. Everything else takes its terms from it.

A formula is parsed in two stages.

    Splitting   needs no metadata. The text after the tilde is cut at every
                "+" that is outside parentheses and outside backticks.
    Resolving   gives each piece a meaning. It needs the column names of the
                metadata, because a piece such as "cell-type" is a column if
                there is one of that name, and otherwise a request to remove
                a term.

With column names, every variable must be a column, and all the terms that
cannot be used are reported in one error. Without column names nothing is
checked against metadata: a piece that holds no operator other than "-" is
taken as a name.

What is tested here is the parse only. The checks that need the values of the
metadata are tested in test_formula_and_design_checks.py.
"""

import pandas as pd
import pytest

import dreampy.formula as formula_module
from dreampy.formula import Formula

COLUMNS = ["treatment", "age", "sex", "donor", "batch"]


def _labels(formula):
    return [term.label for term in formula.terms]


def _kinds(formula):
    return [term.kind for term in formula.terms]


def _error(text, columns=COLUMNS):
    """Require a ValueError and return its text."""
    with pytest.raises(ValueError) as error:
        Formula(text, columns=columns)
    return str(error.value)


# =============================================================================
# 1. Terms
# =============================================================================


def test_a_formula_is_an_intercept_control_then_its_terms_in_order():
    formula = Formula("~ treatment + (1|donor) + age", columns=COLUMNS)
    assert _kinds(formula) == ["intercept", "fixed", "random", "fixed"]
    assert _labels(formula) == ["1", "treatment", "(1|donor)", "age"]
    assert formula.has_intercept is True


def test_a_fixed_term_names_its_variable():
    term = Formula("~ age", columns=COLUMNS).terms[1]
    assert isinstance(term, formula_module.Term)
    assert term.kind == "fixed"
    assert term.variables == ("age",)
    assert term.expression is None and term.group is None


def test_a_random_term_has_an_expression_and_a_grouping_variable():
    term = Formula("~ age + ( 1 | donor )", columns=COLUMNS).terms[2]
    assert term.kind == "random"
    assert term.group == "donor"
    assert term.variables == ("donor",)
    assert [part.kind for part in term.expression] == ["intercept"]
    assert [part.label for part in term.expression] == ["1"]
    assert term.label == "(1|donor)"
    assert term.source == "( 1 | donor )"


def test_the_intercept_control_uses_no_variable():
    kept, removed = Formula("~ age").terms[0], Formula("~ 0 + age").terms[0]
    assert kept.kind == removed.kind == "intercept"
    assert kept.variables == removed.variables == ()
    assert (kept.label, removed.label) == ("1", "0")


def test_the_views_of_the_terms():
    formula = Formula("~ treatment + age + (1|donor) + (1|batch)", columns=COLUMNS)
    assert formula.fixed_terms == ("treatment", "age")
    assert formula.random_terms == (("1", "donor"), ("1", "batch"))
    assert formula.grouping_variables == ("donor", "batch")
    assert formula.variables == ("treatment", "age", "donor", "batch")
    assert formula.has_random_effects() is True
    assert Formula("~ treatment", columns=COLUMNS).has_random_effects() is False


def test_variables_are_listed_once_in_the_order_they_appear():
    formula = Formula("~ (1|donor) + age + treatment", columns=COLUMNS)
    assert formula.variables == ("donor", "age", "treatment")


def test_the_text_as_given_is_kept():
    formula = Formula("  ~ age   +treatment ", columns=COLUMNS)
    assert formula.original == "~ age   +treatment"
    assert formula.to_string() == "~ age + treatment"
    assert str(formula) == "~ age + treatment"
    assert repr(formula) == "Formula('~ age + treatment')"


# =============================================================================
# 2. Normal forms
# =============================================================================


@pytest.mark.parametrize(
    "text",
    ["~ 0 + age", "~ -1 + age", "~ age - 1", "~ age-1", "~ age + 0", "~ - 1 + age", "~ age + -1"],
)
def test_every_way_of_removing_the_intercept_is_one_formula(text):
    formula = Formula(text, columns=COLUMNS)
    assert formula.has_intercept is False
    assert formula.to_string() == "~ 0 + age"
    assert _labels(formula) == ["0", "age"]


@pytest.mark.parametrize("text", ["~ age", "~ 1 + age", "~ age + 1"])
def test_an_intercept_is_the_same_whether_or_not_it_is_written(text):
    formula = Formula(text, columns=COLUMNS)
    assert formula.has_intercept is True
    assert formula.to_string() == "~ age"


@pytest.mark.parametrize("text", ["~ 0 + 1 + age", "~ 1 + 0 + age", "~ 1 + age - 1"])
def test_removing_the_intercept_wins_over_asking_for_it(text):
    assert Formula(text, columns=COLUMNS).to_string() == "~ 0 + age"


@pytest.mark.parametrize(
    ("text", "normal_form"),
    [
        ("~ 1", "~ 1"),
        ("~ 0", "~ 0"),
        ("~ (1|donor)", "~ (1|donor)"),
        ("~ 1 + (1|donor)", "~ (1|donor)"),
        ("~ 0 + (1|donor)", "~ 0 + (1|donor)"),
    ],
)
def test_normal_form_of_a_formula_without_fixed_terms(text, normal_form):
    """Whether such a model can be fitted is for the design checks, not the parser."""
    assert Formula(text, columns=COLUMNS).to_string() == normal_form


@pytest.mark.parametrize("text", ["~ age + (1|donor)", "~ age + ( 1 | donor )", "~age+(1 |donor)"])
def test_spacing_does_not_matter(text):
    assert Formula(text, columns=COLUMNS).to_string() == "~ age + (1|donor)"


def test_terms_keep_the_order_they_were_written_in():
    formula = Formula("~ (1|donor) + age - 1 + treatment", columns=COLUMNS)
    assert formula.to_string() == "~ 0 + (1|donor) + age + treatment"


@pytest.mark.parametrize(
    ("text", "normal_form"),
    [
        ("~ age + age", "~ age"),
        ("~ sex + age + sex", "~ sex + age"),
        ("~ age + (1|donor) + ( 1 | donor )", "~ age + (1|donor)"),
        ("~ age + `age`", "~ age"),
    ],
)
def test_a_term_written_twice_is_one_term(text, normal_form):
    assert Formula(text, columns=COLUMNS).to_string() == normal_form


def test_empty_pieces_between_plus_signs_are_ignored():
    """Anchor: as in 0.1.2."""
    assert Formula("~ age + + sex +", columns=COLUMNS).to_string() == "~ age + sex"


def test_formulas_with_the_same_normal_form_are_equal():
    one = Formula("~ age - 1 + ( 1 | donor )", columns=COLUMNS)
    two = Formula("~ 0 + age + (1|donor)", columns=COLUMNS)
    other = Formula("~ age + (1|donor)", columns=COLUMNS)
    assert one == two and hash(one) == hash(two)
    assert one != other
    assert one != "~ 0 + age + (1|donor)"


def test_the_left_hand_side_is_recorded_and_changes_nothing():
    with_response = Formula("expression ~ age + sex", columns=COLUMNS)
    without = Formula("~ age + sex", columns=COLUMNS)
    assert with_response.response == "expression"
    assert without.response is None
    assert with_response == without


# =============================================================================
# 3. Names
# =============================================================================


def test_a_piece_that_is_a_column_name_is_that_column():
    """A hyphen, a space or parentheses in a column name do not need quoting."""
    columns = ["cell-type", "cell type", "CD4 (pct)", "age"]
    formula = Formula("~ cell-type + cell type + CD4 (pct) + age", columns=columns)
    assert formula.fixed_terms == ("cell-type", "cell type", "CD4 (pct)", "age")
    assert formula.has_intercept is True


def test_a_column_is_matched_before_minus_one_is_read():
    """'x - 1' is the column of that name if there is one; otherwise x without an intercept."""
    as_column = Formula("~ x - 1", columns=["x", "x - 1"])
    assert as_column.fixed_terms == ("x - 1",) and as_column.has_intercept is True

    as_removal = Formula("~ x - 1", columns=["x"])
    assert as_removal.fixed_terms == ("x",) and as_removal.has_intercept is False


def test_minus_one_after_a_column_with_a_hyphen():
    formula = Formula("~ cell-type - 1", columns=["cell-type"])
    assert formula.fixed_terms == ("cell-type",) and formula.has_intercept is False


@pytest.mark.parametrize("name", ["a+b", "cell (type)", "donor id", "x:y", "a~b", "(1|donor)"])
def test_backticks_quote_a_name_as_a_fixed_term_and_as_a_grouping_variable(name):
    columns = [name, "age"]
    fixed = Formula(f"~ `{name}` + age", columns=columns)
    assert fixed.fixed_terms == (name, "age")
    grouping = Formula(f"~ age + (1|`{name}`)", columns=columns)
    assert grouping.grouping_variables == (name,)
    assert grouping.terms[2].kind == "random"


def test_a_quoted_name_is_taken_whole_without_column_names_too():
    formula = Formula("~ `a+b` + (1|`donor id`)")
    assert formula.fixed_terms == ("a+b",)
    assert formula.grouping_variables == ("donor id",)


@pytest.mark.parametrize("name", ["0", "1", "-1"])
def test_an_unquoted_intercept_control_is_never_a_column(name):
    columns = [name, "age"]
    unquoted = Formula(f"~ {name} + age", columns=columns)
    assert unquoted.fixed_terms == ("age",)
    assert unquoted.has_intercept is (name == "1")

    quoted = Formula(f"~ `{name}` + age", columns=columns)
    assert quoted.fixed_terms == (name, "age")
    assert quoted.has_intercept is True


@pytest.mark.parametrize("name", ["Intercept", "intercept", "INTERCEPT"])
def test_the_word_intercept_is_a_name_like_any_other(name):
    formula = Formula(f"~ {name} + age", columns=[name, "age"])
    assert formula.fixed_terms == (name, "age")
    assert formula.has_intercept is True


def test_the_word_intercept_without_such_a_column_is_an_unknown_variable():
    assert "'intercept' is not a column in the metadata" in _error("~ intercept + age")


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("age", "age"),
        ("age_2", "age_2"),
        ("lib.size", "lib.size"),
        ("cell-type", "`cell-type`"),
        ("donor id", "`donor id`"),
        ("a+b", "`a+b`"),
        ("1", "`1`"),
        ("2nd", "`2nd`"),
    ],
)
def test_a_label_is_quoted_only_when_the_name_needs_it(name, label):
    formula = Formula(f"~ `{name}` + (1|`{name}`)", columns=[name])
    assert _labels(formula) == ["1", label, f"(1|{label})"]


@pytest.mark.parametrize(
    "text",
    [
        "~ `a+b` + cell-type + (1|`donor id`)",
        "~ cell type - 1 + `1` + (1|cell-type)",
        "~ 0 + `x:y` + age",
    ],
)
def test_the_normal_form_parses_to_the_same_formula(text):
    columns = ["a+b", "cell-type", "cell type", "donor id", "1", "x:y", "age"]
    formula = Formula(text, columns=columns)
    again = Formula(formula.to_string(), columns=columns)
    assert again == formula
    assert _labels(again) == _labels(formula)
    assert Formula(formula.to_string()) == formula


# =============================================================================
# 4. Errors
# =============================================================================


@pytest.mark.parametrize("text", ["", "   ", "~", "~   ", "expression ~"])
def test_an_empty_formula_raises(text):
    assert "empty" in _error(text)


def test_a_formula_without_a_tilde_raises():
    message = _error("age + sex")
    assert "'age + sex'" in message and "no '~'" in message, message


def test_a_second_tilde_raises():
    message = _error("expression ~ age ~ sex")
    assert "more than one '~'" in message, message


@pytest.mark.parametrize("text", ["~ age + (1|donor", "~ age) + sex", "~ ((1|donor)"])
def test_unbalanced_parentheses_raise(text):
    assert "parenthes" in _error(text)


def test_an_unclosed_backtick_raises():
    assert "backtick" in _error("~ `age + sex")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("~ treatment + agee", "'agee' is not a column in the metadata"),
        ("~ Treatment", "Did you mean 'treatment'?"),
        ("~ treatment:age", "interaction terms are not supported"),
        ("~ treatment*age", "interaction terms are not supported"),
        ("~ age + I(age**2)", "transformations and function calls are not supported"),
        ("~ treatment - age", "removing a term with '-' is not supported"),
        ("~ treatment + 1|donor", "a random effect must be written in parentheses"),
        ("~ age + (age|donor)", "only random intercepts are supported"),
        ("~ age + (1|doner)", "the grouping variable cannot be used"),
        ("~ age + (1|doner)", "Did you mean 'donor'?"),
        ("~ age + (1|batch/donor)", "the grouping variable cannot be used"),
        ("~ age + (1||donor)", "the grouping variable cannot be used"),
        ("~ treatment %in% batch", "are not supported"),
        ("~ `a+b`", "'a+b' is not a column in the metadata"),
        ("~ `age` sex", "a quoted name must be the whole term"),
    ],
)
def test_a_term_that_cannot_be_used_raises(text, message):
    """The messages of 0.1.2 are kept; the last six cases are new."""
    assert message in _error(text)


def test_all_the_terms_that_cannot_be_used_are_reported_together():
    message = _error("~ agee + treatment:age + (age|donor)")
    assert "~ agee + treatment:age + (age|donor)" in message
    assert "'agee' is not a column in the metadata" in message
    assert "interaction terms are not supported" in message
    assert "only random intercepts are supported" in message
    assert f"Available metadata columns: {COLUMNS}" in message


def test_a_formula_that_is_not_text_raises():
    with pytest.raises(TypeError, match="text"):
        Formula(None, columns=COLUMNS)
    with pytest.raises(TypeError, match="text"):
        Formula(["~ age"], columns=COLUMNS)


# =============================================================================
# 5. Without column names
# =============================================================================


def test_without_column_names_no_variable_is_looked_up():
    formula = Formula("~ treatment + agee + (1|doner)")
    assert formula.fixed_terms == ("treatment", "agee")
    assert formula.random_terms == (("1", "doner"),)


def test_without_column_names_a_hyphen_is_part_of_the_name():
    """Only a trailing '- 1' is read as an operator; the columns would be needed for more."""
    formula = Formula("~ cell-type - 1 + (1|donor-id)")
    assert formula.fixed_terms == ("cell-type",)
    assert formula.grouping_variables == ("donor-id",)
    assert formula.has_intercept is False


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("~ treatment:age", "interaction terms are not supported"),
        ("~ log(age)", "transformations and function calls are not supported"),
        ("~ age + (age|donor)", "only random intercepts are supported"),
        ("~ age + (1|batch/donor)", "the grouping variable cannot be used"),
        ("age + sex", "no '~'"),
        ("", "empty"),
    ],
)
def test_without_column_names_the_syntax_is_still_checked(text, message):
    error_text = _error(text, columns=None)
    assert message in error_text
    assert "Available metadata columns" not in error_text


def test_whether_column_names_were_given_is_recorded():
    assert Formula("~ age", columns=COLUMNS).resolved is True
    assert Formula("~ age").resolved is False


# =============================================================================
# 6. A formula does not change
# =============================================================================


def test_a_formula_and_its_terms_cannot_be_changed():
    formula = Formula("~ age + (1|donor)", columns=COLUMNS)
    with pytest.raises(AttributeError):
        formula.has_intercept = False
    with pytest.raises(AttributeError):
        formula.terms = ()
    with pytest.raises(AttributeError):
        formula.terms[1].label = "sex"
    assert isinstance(formula.terms, tuple)
    assert isinstance(formula.fixed_terms, tuple)
    assert not hasattr(formula, "remove_term")


def test_column_names_may_be_any_iterable_of_text():
    index = pd.Index(COLUMNS)
    assert Formula("~ age", columns=index) == Formula("~ age", columns=tuple(COLUMNS))
    assert Formula("~ age", columns=iter(COLUMNS)).to_string() == "~ age"
