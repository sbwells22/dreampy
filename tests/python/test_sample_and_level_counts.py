"""
Too few samples for the design, and too many levels for a random effect (item D8).

Two designs cannot be fitted however the data look.

    1. No more samples than fixed-effect columns. With n samples and p columns
       the residual degrees of freedom are n - p. At n <= p the model
       reproduces every gene exactly and there is no residual variance to
       estimate. dreampy 0.1.1 fitted such a design anyway: each gene came
       back marked as converged, with a residual standard deviation that was
       rounding noise.

    2. A random-effect grouping variable with one level per sample. Its random
       intercept cannot be separated from the residual. dreampy 0.1.1 either
       fitted it, with the variance parameter running to the limit of the
       search, or dropped the term under an unrelated reason.

Both now raise one error per call, from build_model_matrices, before any gene
is fitted. fit_models and estimate_weights build their design there, so they
raise the same error.

Rules tested here:

    1. n <= p raises. The count is taken after design cleaning, because
       cleaning can legitimately rescue a design: a duplicated column is
       dropped with a warning and the rest is fitted.
    2. The message gives the number of samples, the number of columns after
       cleaning and their names, and, when cleaning dropped anything, the
       number and names of the columns before cleaning. With more columns than
       samples, cleaning drops columns until the two counts are equal, and
       which ones it drops is arbitrary; the analyst has to see all of them.
    3. No cleaning warning is issued when this error is raised. Its content is
       in the message.
    4. n = p + 1 is fitted. One residual degree of freedom is legitimate.
    5. A grouping variable with as many levels as samples raises. This is
       checked before cleaning, on the metadata as given, so the message can
       name every such variable.
    6. One fewer level than samples is fitted, as lme4 allows.
    7. Errors about the formula and about missing values still come first.

lme4 stops in case 5 with "number of levels of each grouping factor must be <
number of observations". dreamlet removes a text or factor variable with one
example per level without a message, and fits the smaller model. dreampy
follows lme4: a model that is silently changed can be misread, and an error
cannot.
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy.design import build_model_matrices

# =============================================================================
# Helpers
# =============================================================================


def _metadata(n_samples, **columns):
    """Metadata with one row per sample. Each column is given in full."""
    for name, values in columns.items():
        assert len(values) == n_samples, f"column '{name}' has {len(values)} values"
    return pd.DataFrame(columns, index=[f"s{i:02d}" for i in range(n_samples)])


def _numeric_columns(n_samples, names, seed=1):
    """Independent numeric columns, so no two are collinear by construction."""
    rng = np.random.default_rng(seed)
    return {name: rng.normal(size=n_samples) for name in names}


def _error_from(formula, metadata, verbose=False):
    """Call build_model_matrices, require a ValueError, and return its message."""
    with pytest.raises(ValueError) as error:
        build_model_matrices(formula, metadata, verbose=verbose)
    return str(error.value)


def _assert_counts_in_message(message, n_samples, n_columns):
    """The too-few-samples message states both counts in a fixed wording."""
    assert re.search(rf"\b{n_samples} samples?\b", message), message
    assert re.search(rf"\b{n_columns} fixed-effect columns?\b", message), message


def _assert_names_in_message(message, names):
    for name in names:
        assert f"'{name}'" in message, f"'{name}' is not named in: {message}"


def _assert_levels_in_message(message, variable, n_levels, n_samples):
    """The too-many-levels message names the variable with its count of levels."""
    assert re.search(rf"'{variable}' has {n_levels} levels?\b", message), message
    assert re.search(rf"\b{n_samples} samples?\b", message), message


def _fits(formula, metadata):
    """Build the design quietly; return X, coefficient names, Z and the cleaned formula."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, coef_names, Z, _blocks, _re_names, formula_clean, _notes = build_model_matrices(
            formula, metadata, verbose=False
        )
    return X, coef_names, Z, formula_clean


# =============================================================================
# 1 and 2. No more samples than fixed-effect columns
# =============================================================================


def test_as_many_factor_levels_as_samples_raises():
    """Four samples and a four-level factor: an intercept and three indicators."""
    metadata = _metadata(4, group=["a", "b", "c", "d"])
    message = _error_from("~ group", metadata)
    _assert_counts_in_message(message, n_samples=4, n_columns=4)
    _assert_names_in_message(message, ["(Intercept)", "group_b", "group_c", "group_d"])


def test_as_many_numeric_columns_as_samples_raises():
    metadata = _metadata(3, **_numeric_columns(3, ["x1", "x2"]))
    message = _error_from("~ x1 + x2", metadata)
    _assert_counts_in_message(message, n_samples=3, n_columns=3)
    _assert_names_in_message(message, ["(Intercept)", "x1", "x2"])


def test_no_intercept_design_with_as_many_columns_as_samples_raises():
    metadata = _metadata(4, group=["a", "b", "c", "d"])
    message = _error_from("~ 0 + group", metadata)
    _assert_counts_in_message(message, n_samples=4, n_columns=4)


def test_a_single_sample_raises():
    """One sample and an intercept: n equals p at the smallest size there is."""
    metadata = _metadata(1, x=[0.5])
    message = _error_from("~ 1", metadata)
    _assert_counts_in_message(message, n_samples=1, n_columns=1)


def test_more_columns_than_samples_raises_and_names_every_column():
    """
    Three samples, an intercept and four numeric columns. Cleaning drops two
    columns to reach three, and which two is an accident of the algorithm. The
    message gives the count before cleaning and names all five columns, so the
    analyst sees the whole design and not only what was left.
    """
    metadata = _metadata(3, **_numeric_columns(3, ["x1", "x2", "x3", "x4"]))
    message = _error_from("~ x1 + x2 + x3 + x4", metadata)
    _assert_counts_in_message(message, n_samples=3, n_columns=3)
    assert re.search(r"\b5 columns before cleaning\b", message), message
    _assert_names_in_message(message, ["(Intercept)", "x1", "x2", "x3", "x4"])
    assert "not a recommendation" in message, message


def test_message_does_not_mention_cleaning_when_nothing_was_dropped():
    metadata = _metadata(4, group=["a", "b", "c", "d"])
    message = _error_from("~ group", metadata)
    assert "before cleaning" not in message, message


def test_mixed_model_with_too_few_samples_for_its_fixed_effects_raises():
    """The grouping variable is fine here (two donors, four samples); the fixed part is not."""
    metadata = _metadata(4, group=["a", "b", "c", "d"], donor=["p", "p", "q", "q"])
    message = _error_from("~ group + (1|donor)", metadata)
    _assert_counts_in_message(message, n_samples=4, n_columns=4)


# =============================================================================
# 3. No cleaning warning ahead of the error
# =============================================================================


@pytest.mark.parametrize("verbose", [False, True])
def test_no_warning_is_issued_when_there_are_too_few_samples(verbose):
    """
    With more columns than samples, cleaning reports columns as rank deficient.
    Shown ahead of the error, those warnings read as a diagnosis of the design.
    They are not issued; what cleaning dropped is in the error message.
    """
    metadata = _metadata(3, **_numeric_columns(3, ["x1", "x2", "x3", "x4"]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            build_model_matrices("~ x1 + x2 + x3 + x4", metadata, verbose=verbose)
    assert [str(w.message) for w in caught] == []


def test_cleaning_warnings_are_still_issued_when_the_design_is_fitted():
    """Anchor: holding warnings back applies only when the error is raised."""
    columns = _numeric_columns(6, ["x1", "x2"])
    columns["x1_copy"] = columns["x1"].copy()
    metadata = _metadata(6, **columns)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_model_matrices("~ x1 + x2 + x1_copy", metadata, verbose=True)
    messages = [str(w.message) for w in caught]
    assert any("x1_copy" in m for m in messages), messages


# =============================================================================
# 4. Designs that are fitted
# =============================================================================


def test_one_more_sample_than_columns_is_fitted():
    metadata = _metadata(4, **_numeric_columns(4, ["x1", "x2"]))
    X, coef_names, Z, _formula = _fits("~ x1 + x2", metadata)
    assert X.shape == (4, 3)
    assert coef_names == ["(Intercept)", "x1", "x2"]
    assert Z is None


def test_a_design_that_cleaning_rescues_is_fitted():
    """
    Four samples and four raw columns, one a copy of another. Cleaning drops
    the copy, which leaves three columns for four samples. The count that
    matters is the one after cleaning.
    """
    columns = _numeric_columns(4, ["x1", "x2"])
    columns["x1_copy"] = columns["x1"].copy()
    metadata = _metadata(4, **columns)
    X, coef_names, _Z, _formula = _fits("~ x1 + x2 + x1_copy", metadata)
    assert X.shape == (4, 3)
    assert coef_names == ["(Intercept)", "x1", "x2"]


def test_fit_models_fits_with_one_residual_degree_of_freedom():
    metadata = _metadata(4, **_numeric_columns(4, ["x1", "x2"]))
    expression = np.random.default_rng(2).normal(5.0, 1.0, size=(6, 4))
    fit = dp.fit_models(expression, "~ x1 + x2", metadata, show_progress=False)
    assert fit.method == "lm"
    assert len(fit.failed_genes()) == 0
    np.testing.assert_array_equal(fit.df_resid_eb, np.ones(6))
    assert np.all(fit.sigma > 0)


# =============================================================================
# 5. A grouping variable with one level per sample
# =============================================================================

EIGHT_DONORS = [f"d{i}" for i in range(8)]


def test_one_donor_per_sample_raises():
    metadata = _metadata(8, donor=EIGHT_DONORS)
    message = _error_from("~ (1|donor)", metadata)
    _assert_levels_in_message(message, "donor", n_levels=8, n_samples=8)


@pytest.mark.parametrize(
    "covariate",
    [
        pytest.param(list(np.linspace(20.0, 70.0, 8)), id="numeric"),
        pytest.param(["a", "b"] * 4, id="factor"),
    ],
)
def test_one_donor_per_sample_beside_a_fixed_term_raises(covariate):
    """
    Beside a numeric covariate this design used to lose its donor term as
    "collinear" and be fitted without it. It is now reported for what it is.
    """
    metadata = _metadata(8, x=covariate, donor=EIGHT_DONORS)
    message = _error_from("~ x + (1|donor)", metadata)
    _assert_levels_in_message(message, "donor", n_levels=8, n_samples=8)


def test_numeric_identifiers_count_as_levels():
    metadata = _metadata(8, donor=list(range(101, 109)))
    message = _error_from("~ (1|donor)", metadata)
    _assert_levels_in_message(message, "donor", n_levels=8, n_samples=8)


def test_every_grouping_variable_with_one_level_per_sample_is_named():
    """
    Two such variables have identical groups, and cleaning would drop the
    second as collinear with the first. Checked before cleaning, both are named.
    """
    metadata = _metadata(6, donor=list("abcdef"), visit=list("uvwxyz"))
    message = _error_from("~ (1|donor) + (1|visit)", metadata)
    _assert_levels_in_message(message, "donor", n_levels=6, n_samples=6)
    _assert_levels_in_message(message, "visit", n_levels=6, n_samples=6)


def test_only_the_grouping_variable_at_fault_is_named():
    metadata = _metadata(8, donor=EIGHT_DONORS, batch=["a", "a", "b", "b", "c", "c", "d", "d"])
    message = _error_from("~ (1|donor) + (1|batch)", metadata)
    _assert_levels_in_message(message, "donor", n_levels=8, n_samples=8)
    assert "'batch' has" not in message, message


def test_too_many_levels_is_reported_before_too_few_samples():
    """Both faults in one call: the grouping variable is checked first."""
    metadata = _metadata(4, group=["a", "b", "c", "d"], donor=["p", "q", "r", "s"])
    message = _error_from("~ group + (1|donor)", metadata)
    _assert_levels_in_message(message, "donor", n_levels=4, n_samples=4)
    assert "fixed-effect column" not in message, message


@pytest.mark.parametrize("verbose", [False, True])
def test_no_warning_is_issued_when_a_grouping_variable_has_too_many_levels(verbose):
    metadata = _metadata(6, donor=list("abcdef"), visit=list("uvwxyz"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            build_model_matrices("~ (1|donor) + (1|visit)", metadata, verbose=verbose)
    assert [str(w.message) for w in caught] == []


# =============================================================================
# 6. One fewer level than samples is fitted
# =============================================================================


def test_one_fewer_donor_than_samples_is_fitted():
    donors = ["d0", "d0", "d1", "d2", "d3", "d4", "d5", "d6"]
    metadata = _metadata(8, x=list(np.linspace(0.0, 1.0, 8)), donor=donors)
    X, _coef_names, Z, formula_clean = _fits("~ x + (1|donor)", metadata)
    assert X.shape == (8, 2)
    assert Z is not None and Z.shape == (8, 7)
    assert "(1|donor)" in formula_clean.replace(" ", ""), formula_clean


# =============================================================================
# 7. Errors about the formula and missing values come first
# =============================================================================


def test_unusable_formula_is_reported_before_the_counts():
    metadata = _metadata(4, group=["a", "b", "c", "d"])
    message = _error_from("~ group + agee", metadata)
    assert "'agee' is not a column in the metadata" in message, message


def test_missing_values_are_reported_before_the_counts():
    metadata = _metadata(4, group=["a", "b", "c", None], donor=["p", "q", "r", "s"])
    message = _error_from("~ group + (1|donor)", metadata)
    assert "Missing values" in message and "'group' (1 of 4 samples)" in message, message


# =============================================================================
# fit_models and estimate_weights raise the same errors
# =============================================================================


def _expression_and_lib_size(n_samples, n_genes=5):
    expression = np.random.default_rng(11).normal(5.0, 1.0, size=(n_genes, n_samples))
    return expression, np.full(n_samples, 1.0e6)


def test_fitting_functions_raise_the_too_few_samples_error():
    metadata = _metadata(4, group=["a", "b", "c", "d"])
    formula = "~ group"
    expected = _error_from(formula, metadata)
    expression, lib_size = _expression_and_lib_size(4)

    with pytest.raises(ValueError) as error:
        dp.fit_models(expression, formula, metadata, show_progress=False)
    assert str(error.value) == expected

    with pytest.raises(ValueError) as error:
        dp.estimate_weights(expression, formula, metadata, lib_size, span=0.5, quiet=True)
    assert str(error.value) == expected


def test_fitting_functions_raise_the_too_many_levels_error():
    metadata = _metadata(8, x=list(np.linspace(20.0, 70.0, 8)), donor=EIGHT_DONORS)
    formula = "~ x + (1|donor)"
    expected = _error_from(formula, metadata)
    expression, lib_size = _expression_and_lib_size(8)

    with pytest.raises(ValueError) as error:
        dp.fit_models(expression, formula, metadata, show_progress=False)
    assert str(error.value) == expected

    with pytest.raises(ValueError) as error:
        dp.estimate_weights(expression, formula, metadata, lib_size, span=0.5, quiet=True)
    assert str(error.value) == expected
