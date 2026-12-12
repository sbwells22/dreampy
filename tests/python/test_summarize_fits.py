"""
The summary of several fits, and the one name of each assay.

summarize_fits(fits) takes a dictionary of fit objects by assay name and
returns one row for each assay. It takes the place of DEResult.summary();
the class DEResult is gone, since nothing in the package returned one.

    1. summarize_fits is exported from dreampy and lives in dreampy.results.
       DEResult is neither in dreampy nor in dreampy.de_types.
    2. The columns, in order: assay, n_genes, n_samples, n_success, n_failed,
       eb_applied, n_boundary. The rows are in the order of the dictionary.
    3. n_success counts the features with a usable fit, boundary fits
       included. n_failed counts the features with no usable fit, those with
       the status low_df among them. n_boundary counts the boundary fits.
       n_success and n_failed together are n_genes.
    4. The name of an assay is the fit's own assay_name where it has one,
       and the key of the dictionary otherwise.
    5. There is one fit to an assay name. Two fits that come to the same
       name raise ValueError, which gives the name and the keys.
    6. An empty dictionary raises ValueError. Something that is not a
       dictionary, and a value that is not a fit object, raise TypeError;
       the second names the key.

Rules 4 and 5 hold for get_results_multi_assay too; its tests are in
test_get_results.py.

The fits are made by hand, so no model is fitted.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy import de_types
from dreampy.de_types import DEFit, FitStatus

SEED = 11
N_SAMPLES = 24

COLUMNS = ["assay", "n_genes", "n_samples", "n_success", "n_failed", "eb_applied", "n_boundary"]


# =============================================================================
# Fits made by hand
# =============================================================================


def _make_fit(
    n_features=40, n_failed=0, n_low_df=0, n_boundary=0, n_samples=N_SAMPLES, assay_name=None
):
    """
    A fixed-effects fit object with made-up numbers.

    The first n_failed features have the status failed, the next n_low_df
    the status low_df, and the next n_boundary the status boundary.
    """
    rng = np.random.default_rng(SEED)
    coef_names = ["Intercept", "stage_late"]
    p = len(coef_names)

    coefficients = rng.normal(0.0, 1.0, size=(n_features, p))
    stdev_unscaled = rng.uniform(0.2, 0.6, size=(n_features, p))
    sigma = np.exp(rng.normal(0.0, 0.6, size=n_features))
    df_resid = np.full(n_features, float(n_samples - p))
    df_test = np.tile(df_resid[:, None], (1, p))
    status = np.full(n_features, int(FitStatus.SUCCESS))

    no_fit = n_failed + n_low_df
    status[:n_failed] = int(FitStatus.FAILED)
    status[n_failed:no_fit] = int(FitStatus.LOW_DF)
    status[no_fit : no_fit + n_boundary] = int(FitStatus.BOUNDARY)
    coefficients[:no_fit] = np.nan
    stdev_unscaled[:no_fit] = np.nan
    sigma[:no_fit] = np.nan
    df_resid[:no_fit] = np.nan
    df_test[:no_fit] = np.nan

    return DEFit(
        gene_names=np.array([f"feature_{i:02d}" for i in range(n_features)]),
        sample_names=np.array([f"sample_{i:02d}" for i in range(n_samples)]),
        formula="~ stage",
        design_matrix=np.column_stack([rng.normal(size=n_samples) for _ in range(p)]),
        coef_names=coef_names,
        test_names=coef_names,
        coefficients=coefficients,
        stdev_unscaled=stdev_unscaled,
        sigma=sigma,
        df_resid_eb=df_resid,
        df_resid_test=df_test,
        ave_expr=rng.uniform(2.0, 9.0, size=n_features),
        fit_status=status,
        method="lm",
        assay_name=assay_name,
    )


def _with_ebayes(fit):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dp.ebayes(fit)


# What each of the three assays below holds, by column of the summary.
EXPECTED = {
    "B cells": {
        "n_genes": 40,
        "n_samples": 24,
        "n_success": 34,
        "n_failed": 6,
        "eb_applied": False,
        "n_boundary": 3,
    },
    "T cells": {
        "n_genes": 55,
        "n_samples": 18,
        "n_success": 55,
        "n_failed": 0,
        "eb_applied": True,
        "n_boundary": 0,
    },
    "monocytes": {
        "n_genes": 12,
        "n_samples": 24,
        "n_success": 11,
        "n_failed": 1,
        "eb_applied": False,
        "n_boundary": 5,
    },
}


def _assays():
    """Three assays that differ in every column of the summary."""
    return {
        "B cells": _make_fit(n_features=40, n_failed=2, n_low_df=4, n_boundary=3),
        "T cells": _with_ebayes(_make_fit(n_features=55, n_samples=18)),
        "monocytes": _make_fit(n_features=12, n_low_df=1, n_boundary=5),
    }


# =============================================================================
# 1. Where the function is, and that the class is gone
# =============================================================================


def test_the_function_is_exported():
    assert "summarize_fits" in dp.__all__


def test_the_function_lives_with_the_results_functions():
    import dreampy.results as results_module

    assert dp.summarize_fits is results_module.summarize_fits


def test_the_multi_assay_container_is_not_exported():
    assert "DEResult" not in dp.__all__
    assert not hasattr(dp, "DEResult")


def test_the_multi_assay_container_is_not_in_its_module():
    assert not hasattr(de_types, "DEResult")
    assert "DEResult" not in de_types.__all__


# =============================================================================
# 2. The columns and the rows
# =============================================================================


def test_the_summary_is_a_data_frame():
    assert isinstance(dp.summarize_fits(_assays()), pd.DataFrame)


def test_the_columns_and_their_order():
    assert list(dp.summarize_fits(_assays()).columns) == COLUMNS


def test_there_is_one_row_for_each_assay():
    assert len(dp.summarize_fits(_assays())) == 3


def test_the_rows_are_in_the_order_of_the_dictionary():
    fits = _assays()
    reordered = {name: fits[name] for name in ["monocytes", "B cells", "T cells"]}

    summary = dp.summarize_fits(reordered)

    assert list(summary["assay"]) == ["monocytes", "B cells", "T cells"]


def test_the_rows_are_numbered_from_zero():
    assert list(dp.summarize_fits(_assays()).index) == [0, 1, 2]


def test_one_assay_gives_one_row():
    summary = dp.summarize_fits({"B cells": _assays()["B cells"]})

    assert list(summary["assay"]) == ["B cells"]


# =============================================================================
# 3. The counts
# =============================================================================


@pytest.mark.parametrize("assay", list(EXPECTED))
@pytest.mark.parametrize("column", COLUMNS[1:])
def test_each_column_of_each_assay(column, assay):
    summary = dp.summarize_fits(_assays()).set_index("assay")

    assert summary.loc[assay, column] == EXPECTED[assay][column]


def test_boundary_fits_are_counted_as_successes():
    summary = dp.summarize_fits({"a": _make_fit(n_features=10, n_boundary=4)})

    assert summary.loc[0, "n_success"] == 10
    assert summary.loc[0, "n_boundary"] == 4


def test_low_df_features_are_counted_with_the_failed():
    summary = dp.summarize_fits({"a": _make_fit(n_features=10, n_low_df=3)})

    assert summary.loc[0, "n_failed"] == 3


def test_failed_and_low_df_features_share_the_one_count():
    summary = dp.summarize_fits({"a": _make_fit(n_features=10, n_failed=2, n_low_df=3)})

    assert summary.loc[0, "n_failed"] == 5


def test_successes_and_failures_account_for_every_feature():
    summary = dp.summarize_fits(_assays())

    assert np.all(summary["n_success"] + summary["n_failed"] == summary["n_genes"])


def test_an_assay_with_no_usable_fit_has_no_successes():
    summary = dp.summarize_fits({"a": _make_fit(n_features=6, n_failed=6)})

    assert summary.loc[0, "n_success"] == 0
    assert summary.loc[0, "n_failed"] == 6


@pytest.mark.parametrize("column", ["n_genes", "n_samples", "n_success", "n_failed", "n_boundary"])
def test_the_counts_are_whole_numbers(column):
    summary = dp.summarize_fits(_assays())

    assert pd.api.types.is_integer_dtype(summary[column])


def test_eb_applied_is_true_or_false():
    summary = dp.summarize_fits(_assays())

    assert pd.api.types.is_bool_dtype(summary["eb_applied"])


def test_the_fits_are_not_changed():
    fits = _assays()
    before = {name: fit.fit_status.copy() for name, fit in fits.items()}

    dp.summarize_fits(fits)

    for name, fit in fits.items():
        np.testing.assert_array_equal(fit.fit_status, before[name])


# =============================================================================
# 4. The name of an assay
# =============================================================================


def test_the_key_is_the_name_of_a_fit_that_has_none():
    summary = dp.summarize_fits({"B cells": _make_fit(), "T cells": _make_fit()})

    assert list(summary["assay"]) == ["B cells", "T cells"]


def test_the_name_of_the_fit_comes_before_its_key():
    summary = dp.summarize_fits({"first": _make_fit(assay_name="B cells")})

    assert list(summary["assay"]) == ["B cells"]


def test_named_and_unnamed_fits_together():
    fits = {
        "first": _make_fit(assay_name="B cells"),
        "T cells": _make_fit(),
        "third": _make_fit(assay_name="monocytes"),
    }

    summary = dp.summarize_fits(fits)

    assert list(summary["assay"]) == ["B cells", "T cells", "monocytes"]


def test_a_fit_named_as_its_key_is_one_assay():
    summary = dp.summarize_fits({"B cells": _make_fit(assay_name="B cells")})

    assert list(summary["assay"]) == ["B cells"]


# =============================================================================
# 5. One fit to an assay name
# =============================================================================


def test_two_fits_with_the_same_name_raise():
    fits = {
        "batch_1": _make_fit(assay_name="B cells"),
        "batch_2": _make_fit(assay_name="B cells"),
    }

    with pytest.raises(ValueError, match="B cells"):
        dp.summarize_fits(fits)


@pytest.mark.parametrize("key", ["batch_1", "batch_2"])
def test_the_error_for_a_repeated_name_gives_the_keys(key):
    fits = {
        "batch_1": _make_fit(assay_name="B cells"),
        "batch_2": _make_fit(assay_name="B cells"),
        "T cells": _make_fit(),
    }

    with pytest.raises(ValueError, match=key):
        dp.summarize_fits(fits)


def test_the_error_for_a_repeated_name_leaves_out_the_other_assays():
    fits = {
        "batch_1": _make_fit(assay_name="B cells"),
        "batch_2": _make_fit(assay_name="B cells"),
        "monocytes": _make_fit(),
    }

    with pytest.raises(ValueError) as raised:
        dp.summarize_fits(fits)

    assert "monocytes" not in str(raised.value)


def test_a_fit_named_as_the_key_of_another_raises():
    fits = {
        "B cells": _make_fit(),
        "other": _make_fit(assay_name="B cells"),
    }

    with pytest.raises(ValueError, match="B cells"):
        dp.summarize_fits(fits)


def test_the_same_fit_under_two_keys_raises_when_it_has_a_name():
    fit = _make_fit(assay_name="B cells")

    with pytest.raises(ValueError, match="B cells"):
        dp.summarize_fits({"a": fit, "b": fit})


def test_the_same_fit_under_two_keys_is_two_assays_when_it_has_no_name():
    fit = _make_fit()

    summary = dp.summarize_fits({"a": fit, "b": fit})

    assert list(summary["assay"]) == ["a", "b"]


# =============================================================================
# 6. What is refused
# =============================================================================


def test_no_assays_at_all_raise():
    with pytest.raises(ValueError):
        dp.summarize_fits({})


@pytest.mark.parametrize(
    "fits",
    [
        pytest.param(None, id="nothing"),
        pytest.param([_make_fit()], id="a_list_of_fits"),
        pytest.param(_make_fit(), id="one_fit"),
        pytest.param("B cells", id="a_name"),
    ],
)
def test_something_that_is_not_a_dictionary_raises(fits):
    with pytest.raises(TypeError):
        dp.summarize_fits(fits)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(None, id="nothing"),
        pytest.param(pd.DataFrame({"id": ["feature_00"]}), id="a_table"),
        pytest.param({"fit": 1}, id="a_dictionary"),
    ],
)
def test_a_value_that_is_not_a_fit_raises_and_names_its_key(value):
    fits = {"B cells": _make_fit(), "T cells": value}

    with pytest.raises(TypeError, match="T cells"):
        dp.summarize_fits(fits)
