"""
fit_models and estimate_weights take a design in place of a formula.

A formula and its metadata do not change between estimating weights and
fitting, but dreampy 0.1.2 checked and cleaned them again on every call. A
design built once by build_design can now be passed where the formula goes.
Nothing is checked again, and no warning about the design is issued again.

Also tested here, for a call that still passes a formula:

    - each message about the design is issued once. 0.1.2 issued it twice
      when progress was shown, once from the design code and once from the
      caller;
    - the on_redundant setting reaches the design from both functions.

Fits use a fixed-effects formula where the point does not depend on a random
effect, so that most tests need no optimiser.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import dreampy as dp
from dreampy.design import DesignWarning, build_design

N_GENES = 20
N_DONORS = 12
N_SAMPLES = 2 * N_DONORS
SEED = 11

FIXED = "~ condition + age"
MIXED = "~ condition + age + (1|donor)"
REWRITTEN = "~ condition + age + plate"  # plate has one value and is removed


# =============================================================================
# The data
# =============================================================================


def _metadata():
    rng = np.random.default_rng(SEED)
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], N_DONORS),
            "donor": np.repeat([f"d{i:02d}" for i in range(N_DONORS)], 2),
            "age": rng.normal(50.0, 10.0, N_SAMPLES),
            "plate": "p1",
            "lib_size": np.full(N_SAMPLES, 1e6),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )


def _expression():
    """Log2 counts per million, genes by samples, with a donor effect and a spread of means."""
    rng = np.random.default_rng(SEED)
    rng.normal(size=N_SAMPLES)  # the draws the metadata used for age
    donor_effect = np.repeat(rng.normal(0.0, 0.5, size=(N_GENES, N_DONORS)), 2, axis=1)
    noise = rng.normal(0.0, 0.3, size=(N_GENES, N_SAMPLES))
    return rng.uniform(2.0, 10.0, size=(N_GENES, 1)) + donor_effect + noise


def _anndata(metadata=None):
    """Samples by genes, as the pipeline passes it."""
    return AnnData(
        X=_expression().T.astype(np.float64).copy(),
        obs=_metadata() if metadata is None else metadata,
        var=pd.DataFrame(index=[f"g{i:02d}" for i in range(N_GENES)]),
    )


def _design(formula=FIXED, metadata=None, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_design(formula, _metadata() if metadata is None else metadata, **settings)


LIB_SIZE = np.full(N_SAMPLES, 1e6)


def _fit(formula_or_design, *, metadata=None, **settings):
    """fit_models on arrays, quietly."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dp.fit_models(
            _expression(), formula_or_design, metadata, n_jobs=1, show_progress=False, **settings
        )


def _weights(formula_or_design, *, metadata=None, **settings):
    """estimate_weights on arrays, quietly. Returns (weights, info)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dp.estimate_weights(
            _expression(),
            formula_or_design,
            metadata,
            LIB_SIZE,
            span=0.5,
            n_jobs=1,
            quiet=True,
            **settings,
        )


def _fit_models_call(formula_or_design, metadata, **settings):
    return dp.fit_models(
        _expression(), formula_or_design, metadata, n_jobs=1, show_progress=False, **settings
    )


def _estimate_weights_call(formula_or_design, metadata, **settings):
    return dp.estimate_weights(
        _expression(),
        formula_or_design,
        metadata,
        LIB_SIZE,
        span=0.5,
        n_jobs=1,
        quiet=True,
        **settings,
    )


BOTH_FUNCTIONS = [
    pytest.param(_fit_models_call, id="fit_models"),
    pytest.param(_estimate_weights_call, id="estimate_weights"),
]


def _design_warnings(function, *args, **settings):
    """Call a function and return the text of each DesignWarning it issued."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function(*args, **settings)
    return [str(w.message) for w in caught if issubclass(w.category, DesignWarning)]


def _assert_same_fit(one, other):
    assert list(one.coef_names) == list(other.coef_names)
    assert one.formula == other.formula
    assert one.method == other.method
    assert list(one.sample_names) == list(other.sample_names)
    np.testing.assert_array_equal(one.design_matrix, other.design_matrix)
    for field in ("coefficients", "stdev_unscaled", "sigma", "df_resid_eb", "df_resid_test"):
        np.testing.assert_array_equal(getattr(one, field), getattr(other, field), err_msg=field)


# =============================================================================
# 1. fit_models from a design
# =============================================================================


@pytest.mark.parametrize("formula", [FIXED, MIXED, "~ 0 + condition + age"])
def test_a_fit_from_a_design_equals_the_fit_from_its_formula(formula):
    from_formula = _fit(formula, metadata=_metadata())
    from_design = _fit(_design(formula))
    _assert_same_fit(from_design, from_formula)


def test_a_fit_from_a_rewritten_design_equals_the_fit_from_its_formula():
    from_formula = _fit(REWRITTEN, metadata=_metadata())
    from_design = _fit(_design(REWRITTEN))
    _assert_same_fit(from_design, from_formula)
    assert list(from_design.coef_names) == ["(Intercept)", "condition_b", "age"]
    assert from_design.formula == "~ condition + age"


def test_a_fit_from_a_design_takes_its_names_from_the_design():
    design = _design(MIXED)
    fit = _fit(design)
    assert list(fit.sample_names) == list(design.sample_names)
    assert list(fit.coef_names) == list(design.coef_names)
    assert fit.formula == design.formula.to_string()
    np.testing.assert_array_equal(fit.design_matrix, design.X)


def test_the_same_design_can_be_used_for_more_than_one_fit():
    """Fitting does not change the design."""
    design = _design(MIXED)
    X_before, Z_before = design.X.copy(), design.Z.copy()
    first = _fit(design)
    second = _fit(design)
    _assert_same_fit(first, second)
    np.testing.assert_array_equal(design.X, X_before)
    np.testing.assert_array_equal(design.Z, Z_before)
    assert design.X.flags.writeable is False


def test_a_fit_from_a_design_with_anndata_equals_the_fit_from_its_formula():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from_formula = dp.fit_models(_anndata(), FIXED, n_jobs=1, show_progress=False)
        from_design = dp.fit_models(_anndata(), _design(FIXED), n_jobs=1, show_progress=False)
    _assert_same_fit(from_design, from_formula)


# =============================================================================
# 2. estimate_weights from a design
# =============================================================================


@pytest.mark.parametrize("formula", [FIXED, MIXED, REWRITTEN])
def test_weights_from_a_design_equal_the_weights_from_its_formula(formula):
    weights_formula, info_formula = _weights(formula, metadata=_metadata())
    weights_design, info_design = _weights(_design(formula))
    np.testing.assert_array_equal(weights_design, weights_formula)
    assert info_design["formula_clean"] == info_formula["formula_clean"]
    assert info_design["formula_original"] == info_formula["formula_original"]


def test_weights_from_a_design_with_anndata_equal_the_weights_from_its_formula():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from_formula = dp.estimate_weights(_anndata(), FIXED, span=0.5, n_jobs=1, quiet=True)
        from_design = dp.estimate_weights(
            _anndata(), _design(FIXED), span=0.5, n_jobs=1, quiet=True
        )
    np.testing.assert_array_equal(from_design.layers["weights"], from_formula.layers["weights"])
    assert from_design.uns["voom_info"]["formula_clean"] == "~ condition + age"
    assert from_design.uns["voom_info"]["formula_original"] == FIXED


def test_one_design_serves_the_weights_and_the_fit():
    """The use the design is for: build once, then estimate weights and fit."""
    design = _design(MIXED)
    weights, _info = _weights(design)
    fit_from_design = _fit(design, weights=weights)

    weights_formula, _info = _weights(MIXED, metadata=_metadata())
    fit_from_formula = _fit(MIXED, metadata=_metadata(), weights=weights_formula)
    _assert_same_fit(fit_from_design, fit_from_formula)


# =============================================================================
# 3. A design that does not match the data
# =============================================================================


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_a_design_for_another_number_of_samples_raises(function):
    shorter = _design(FIXED, metadata=_metadata().iloc[:-2])
    with pytest.raises(ValueError) as error:
        function(shorter, None)
    message = str(error.value)
    assert str(N_SAMPLES) in message and str(N_SAMPLES - 2) in message, message
    assert "design" in message, message


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_metadata_passed_with_a_design_raises(function):
    """The design already holds what it needs; metadata beside it would be ignored."""
    with pytest.raises(ValueError, match="metadata"):
        function(_design(FIXED), _metadata())


def test_anndata_whose_sample_names_differ_from_the_design_raises():
    renamed = _metadata()
    renamed.index = [f"other{i:02d}" for i in range(N_SAMPLES)]
    design = _design(FIXED)

    with pytest.raises(ValueError, match="sample names"):
        dp.fit_models(_anndata(renamed), design, n_jobs=1, show_progress=False)
    with pytest.raises(ValueError, match="sample names"):
        dp.estimate_weights(_anndata(renamed), design, span=0.5, n_jobs=1, quiet=True)


def test_anndata_with_the_samples_in_another_order_raises_and_says_so():
    reordered = _metadata().iloc[::-1]
    design = _design(FIXED)

    with pytest.raises(ValueError, match="order"):
        dp.fit_models(_anndata(reordered), design, n_jobs=1, show_progress=False)
    with pytest.raises(ValueError, match="order"):
        dp.estimate_weights(_anndata(reordered), design, span=0.5, n_jobs=1, quiet=True)


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_array_input_still_requires_metadata_with_a_formula(function):
    """Anchor."""
    with pytest.raises(ValueError, match="metadata"):
        function(FIXED, None)


# =============================================================================
# 4. Warnings about the design
# =============================================================================


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_a_design_issues_no_warning_when_it_is_used(function):
    """The warning was issued when the design was built."""
    design = _design(REWRITTEN)
    assert len(design.messages) == 1
    assert _design_warnings(function, design, None) == []


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_a_formula_issues_each_message_once(function):
    expected = list(_design(REWRITTEN).messages)
    assert len(expected) == 1
    assert _design_warnings(function, REWRITTEN, _metadata()) == expected


def test_each_message_is_issued_once_when_progress_is_shown(capsys):
    """With progress shown the count is still one. The next test covers the second
    warning 0.1.2 issued from the caller, which was of another category."""
    expected = list(_design(REWRITTEN).messages)
    issued = _design_warnings(
        dp.fit_models, _expression(), REWRITTEN, _metadata(), n_jobs=1, show_progress=True
    )
    assert issued == expected
    issued = _design_warnings(
        dp.estimate_weights,
        _expression(),
        REWRITTEN,
        _metadata(),
        LIB_SIZE,
        span=0.5,
        n_jobs=1,
        quiet=False,
    )
    assert issued == expected
    capsys.readouterr()


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_no_other_warning_repeats_the_message(function):
    """The message reaches the user as a DesignWarning and as nothing else."""
    message = _design(REWRITTEN).messages[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function(REWRITTEN, _metadata())
    carrying = [w for w in caught if message in str(w.message)]
    assert len(carrying) == 1
    assert issubclass(carrying[0].category, DesignWarning)


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_the_warning_points_at_the_callers_line(function):
    """So that the user sees which of their calls rewrote a formula."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function(REWRITTEN, _metadata())
    design_warnings = [w for w in caught if issubclass(w.category, DesignWarning)]
    assert len(design_warnings) == 1
    assert design_warnings[0].filename == __file__


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_a_clean_formula_issues_no_design_warning(function):
    """Anchor."""
    assert _design_warnings(function, FIXED, _metadata()) == []


# =============================================================================
# 5. The setting
# =============================================================================


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_on_redundant_raise_stops_before_anything_is_fitted(function):
    with pytest.raises(ValueError, match="'plate'"):
        function(REWRITTEN, _metadata(), on_redundant="raise")


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_on_redundant_raise_fits_a_formula_with_nothing_redundant(function):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        function(FIXED, _metadata(), on_redundant="raise")


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_an_unknown_value_of_on_redundant_raises(function):
    with pytest.raises(ValueError) as error:
        function(FIXED, _metadata(), on_redundant="warn")
    assert "'drop'" in str(error.value) and "'raise'" in str(error.value)


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_on_redundant_reaches_the_design_with_anndata_input(function):
    """The AnnData paths pass the setting on as the array paths do."""

    def call(**settings):
        if function is _fit_models_call:
            return dp.fit_models(_anndata(), REWRITTEN, n_jobs=1, show_progress=False, **settings)
        return dp.estimate_weights(
            _anndata(), REWRITTEN, span=0.5, n_jobs=1, quiet=True, **settings
        )

    with pytest.raises(ValueError, match="'plate'"):
        call(on_redundant="raise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call()


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_a_design_keeps_the_setting_it_was_built_with(function):
    """With a design, on_redundant has no effect: nothing is built again."""
    design = _design(REWRITTEN)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        function(design, None, on_redundant="raise")


@pytest.mark.parametrize("function", BOTH_FUNCTIONS)
def test_a_formula_object_is_still_accepted(function):
    """Anchor."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        function(dp.Formula(FIXED), _metadata())
