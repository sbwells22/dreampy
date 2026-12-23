"""
The tables of get_results and get_results_multi_assay.

get_results(fit, coef=None, assay_name=None, adjust_method="BH", sort_by="p")
returns one row for every feature of the fit, for one tested column.

    1. coef is one name, of a contrast or of a coefficient. An integer, a
       boolean and a list raise TypeError; a name the fit does not have raises
       ValueError; both list what can be asked for. It may be left out only on
       a fit without contrasts that has exactly one column to test, which is
       its one column other than the intercept, or its only column.
    2. Every feature is returned, for the one column asked for.
    3. After ebayes the table holds the fit's own t, p, log-odds and z_std,
       to the last bit.
    4. Without ebayes, t is the estimate over sigma times the unscaled
       standard deviation, and p uses the test degrees of freedom of the
       column, which for a mixed model are not the residual degrees of
       freedom. A standard error that is not a positive finite number gives
       NaN for t and for p.
    5. The adjustment is made within the column, over the rows whose p-value
       is finite. The other rows have NaN, and take no part in it.
    6. The column "status": success, boundary, failed or low_df.
    7. The column "statistics": moderated where ebayes ran and its prior
       degrees of freedom are above zero, infinite included; ordinary where
       ebayes was not run or its prior degrees of freedom are zero;
       unavailable, for a row alone, where the feature has a fit and the
       column has no test degrees of freedom. A feature without a fit carries
       the word of the table.
    8. The columns "b" and "z_std" are there exactly when ebayes ran. The
       column "ddf_method" is there for a mixed model and holds what each
       feature got.
    9. The order of the columns, and of the rows.
   16. sort_by, in both functions: "p" and "adj_p" ascending, "logfc" and "t"
       by absolute value descending, "b" descending, and "none" the order of
       the fit, with missing values last; in any case. Two behaviours of 0.2.1
       are pinned as they are: a value it does not know sorts by p-value, and
       "b" on a table without ebayes, which has no column "b", leaves the
       order of the fit.

get_results_multi_assay(fits, coef, adjust_method="BH", sort_by="p",
on_missing="raise") puts the tables of several assays under one another and
adjusts across all of them.

   10. coef is one name, and required.
   11. An assay whose fit does not have the column: on_missing="raise" raises,
       naming the column and the assay; "skip" leaves the assay out with a
       warning, and raises if no assay is left.
   12. Fits with ebayes and fits without, together, raise, naming the assays.
   13. Any other error of an assay is raised, not turned into a warning.
   14. The columns of fixed-effects and mixed-model assays together.
   15. The name of an assay is the fit's own assay_name where it has one and
       its key otherwise, and there is one fit to a name: two fits that come
       to the same name raise ValueError, which gives the name and the keys.

Not covered here: the statistics themselves, which the tests of ebayes and of
the fitting hold; a table for several columns at once.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as t_dist

import dreampy as dp
from dreampy.de_types import DEFit, FitStatus

SEED = 11
N_SAMPLES = 24
N_FEATURES = 40

# The rows that are spoiled in a fit made with spoil=True.
FAILED_ROW = 3
LOW_DF_ROW = 7
BOUNDARY_ROW = 11
NO_DF_ROW = 15  # a fit, and no test degrees of freedom in the tested column
ZERO_SE_ROW = 19  # an estimate over a standard error of zero
NEGATIVE_SE_ROW = 23
NO_FIT_ROWS = [FAILED_ROW, LOW_DF_ROW]
NO_P_ROWS = [FAILED_ROW, LOW_DF_ROW, NO_DF_ROW, ZERO_SE_ROW, NEGATIVE_SE_ROW]

WITH_INTERCEPT = ["Intercept", "stage_late", "age"]
TESTED = "stage_late"
CONTRAST = "late_vs_age"

STATISTICS_WORDS = {"moderated", "ordinary", "unavailable"}
STATUS_WORDS = {"success", "boundary", "failed", "low_df"}


# =============================================================================
# Fits made by hand
# =============================================================================


def _make_fit(
    mixed=False,
    coef_names=WITH_INTERCEPT,
    contrast=False,
    spoil=False,
    n_features=N_FEATURES,
    seed=SEED,
    equal_variances=False,
    assay_name=None,
):
    """
    A fit object with made-up numbers, as fit_models would leave it.

    spoil=True gives one failed feature, one low_df feature, one boundary
    feature, and, in the column TESTED, one feature without test degrees of
    freedom, one with a standard error of zero and one with a negative one.
    """
    rng = np.random.default_rng(seed)
    coef_names = list(coef_names)
    test_names = ([CONTRAST] if contrast else []) + coef_names
    n_test = len(test_names)
    p = len(coef_names)

    coefficients = rng.normal(0.0, 1.0, size=(n_features, n_test))
    stdev_unscaled = rng.uniform(0.2, 0.6, size=(n_features, n_test))
    if equal_variances:
        sigma = np.full(n_features, 1.3)
    else:
        sigma = np.exp(rng.normal(0.0, 0.6, size=n_features))
    if mixed:
        df_resid = rng.uniform(15.0, 20.0, size=n_features)
        df_test = df_resid[:, None] - rng.uniform(3.0, 8.0, size=(n_features, n_test))
        used = np.array(["Satterthwaite"] * n_features, dtype=object)
    else:
        df_resid = np.full(n_features, float(N_SAMPLES - p))
        df_test = np.tile(df_resid[:, None], (1, n_test))
        used = None
    status = np.full(n_features, int(FitStatus.SUCCESS))

    if spoil:
        j = test_names.index(TESTED)
        for row, state in ((FAILED_ROW, FitStatus.FAILED), (LOW_DF_ROW, FitStatus.LOW_DF)):
            coefficients[row] = np.nan
            stdev_unscaled[row] = np.nan
            sigma[row] = np.nan
            df_resid[row] = np.nan
            df_test[row] = np.nan
            status[row] = int(state)
            if mixed:
                used[row] = None
        status[BOUNDARY_ROW] = int(FitStatus.BOUNDARY)
        df_test[NO_DF_ROW, j] = np.nan
        stdev_unscaled[ZERO_SE_ROW, j] = 0.0
        stdev_unscaled[NEGATIVE_SE_ROW, j] = -0.4

    design = np.column_stack([rng.normal(size=N_SAMPLES) for _ in range(p)])
    return DEFit(
        gene_names=np.array([f"feature_{i:02d}" for i in range(n_features)]),
        sample_names=np.array([f"sample_{i:02d}" for i in range(N_SAMPLES)]),
        formula="~ stage + age",
        design_matrix=design,
        coef_names=coef_names,
        contrast_matrix=np.ones((p, 1)) if contrast else None,
        contrast_names=[CONTRAST] if contrast else None,
        test_names=test_names,
        coefficients=coefficients,
        stdev_unscaled=stdev_unscaled,
        sigma=sigma,
        df_resid_eb=df_resid,
        df_resid_test=df_test,
        ave_expr=rng.uniform(2.0, 9.0, size=n_features),
        fit_status=status,
        method="lmm" if mixed else "lm",
        ddf_method="Satterthwaite" if mixed else None,
        ddf_method_used=used,
        assay_name=assay_name,
    )


def _quietly(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _fit(ebayes=False, **kwargs):
    fit = _make_fit(**kwargs)
    return _quietly(dp.ebayes, fit) if ebayes else fit


def _table(fit, coef=TESTED, **kwargs):
    """The table in the order of the fit's features."""
    table = _quietly(dp.get_results, fit, coef=coef, **kwargs)
    return table.set_index("id").loc[list(fit.gene_names)]


def _column_of(fit, name=TESTED):
    return list(fit.test_names).index(name)


def _benjamini_hochberg(p):
    """Adjusted p-values of the finite entries of p; NaN elsewhere."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    order = finite[np.argsort(p[finite])]
    n = len(order)
    scaled = p[order] * n / np.arange(1, n + 1)
    out[order] = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    return out


MODELS = [pytest.param(False, id="fixed"), pytest.param(True, id="mixed")]
EBAYES = [pytest.param(False, id="without_ebayes"), pytest.param(True, id="with_ebayes")]


# =============================================================================
# 1. coef
# =============================================================================


@pytest.mark.parametrize("coef", [1, 0, np.int64(1), True, 1.0], ids=repr)
@pytest.mark.parametrize("contrast", [False, True], ids=["no_contrasts", "contrasts"])
def test_a_coef_that_is_not_a_name_raises(coef, contrast):
    """A position is not accepted: it moves when contrasts stand in front."""
    fit = _fit(contrast=contrast)

    with pytest.raises(TypeError, match=TESTED):
        dp.get_results(fit, coef=coef)


@pytest.mark.parametrize("coef", [[TESTED], (TESTED,), [TESTED, "age"]], ids=repr)
def test_a_list_of_names_raises(coef):
    """One column to a table."""
    with pytest.raises(TypeError, match=TESTED):
        dp.get_results(_fit(), coef=coef)


def test_a_coef_that_is_not_a_name_lists_the_contrasts_too():
    with pytest.raises(TypeError, match=CONTRAST):
        dp.get_results(_fit(contrast=True), coef=0)


@pytest.mark.parametrize("contrast", [False, True], ids=["no_contrasts", "contrasts"])
def test_an_unknown_name_raises_and_lists_the_names(contrast):
    with pytest.raises(ValueError, match=TESTED):
        dp.get_results(_fit(contrast=contrast), coef="nothing")


def test_a_contrast_is_asked_for_by_its_name():
    fit = _fit(contrast=True)

    table = _table(fit, coef=CONTRAST)

    np.testing.assert_array_equal(table["logfc"].to_numpy(), fit.coefficients[:, 0])


def test_the_intercept_may_be_asked_for_by_name():
    fit = _fit()

    table = _table(fit, coef="Intercept")

    np.testing.assert_array_equal(table["logfc"].to_numpy(), fit.coefficients[:, 0])


@pytest.mark.parametrize(
    "coef_names, expected",
    [
        pytest.param(["Intercept", "stage_late"], 1, id="intercept_and_one_column"),
        pytest.param(["(Intercept)", "stage_late"], 1, id="r_style_intercept_and_one_column"),
        pytest.param(["stage_late"], 0, id="one_column_and_no_intercept"),
        pytest.param(["Intercept"], 0, id="the_intercept_alone"),
    ],
)
def test_coef_may_be_left_out_with_one_column_to_test(coef_names, expected):
    fit = _fit(coef_names=coef_names)

    table = _quietly(dp.get_results, fit).set_index("id").loc[list(fit.gene_names)]

    np.testing.assert_array_equal(table["logfc"].to_numpy(), fit.coefficients[:, expected])


@pytest.mark.parametrize(
    "coef_names",
    [
        pytest.param(WITH_INTERCEPT, id="intercept_and_two_columns"),
        pytest.param(["stage_early", "stage_late"], id="two_columns_and_no_intercept"),
    ],
)
def test_coef_left_out_with_several_columns_to_test_raises(coef_names):
    with pytest.raises(ValueError, match=coef_names[-1]):
        dp.get_results(_fit(coef_names=coef_names))


def test_coef_left_out_on_a_fit_with_contrasts_raises():
    """Even with one coefficient to test: the contrast is a column to test too."""
    fit = _fit(coef_names=["Intercept", "stage_late"], contrast=True)

    with pytest.raises(ValueError, match=CONTRAST):
        dp.get_results(fit)


# =============================================================================
# 2. Every feature has a row
# =============================================================================


@pytest.mark.parametrize("mixed", MODELS)
@pytest.mark.parametrize("ebayes", EBAYES)
def test_every_feature_has_a_row(mixed, ebayes):
    fit = _fit(mixed=mixed, ebayes=ebayes, spoil=True)

    table = _quietly(dp.get_results, fit, coef=TESTED)

    assert sorted(table["id"]) == sorted(fit.gene_names)


# =============================================================================
# 3. After ebayes: the fit's own statistics
# =============================================================================

STORED = {"logfc": "coefficients", "t": "t", "p_value": "p_value", "b": "lods", "z_std": "z_std"}


@pytest.mark.parametrize("column", list(STORED))
@pytest.mark.parametrize("mixed", MODELS)
@pytest.mark.parametrize("contrast", [False, True], ids=["no_contrasts", "contrasts"])
def test_after_ebayes_the_table_is_the_column_of_the_fit(mixed, contrast, column):
    fit = _fit(mixed=mixed, ebayes=True, contrast=contrast, spoil=True)
    j = _column_of(fit)

    table = _table(fit)

    np.testing.assert_array_equal(table[column].to_numpy(), getattr(fit, STORED[column])[:, j])


@pytest.mark.parametrize("mixed", MODELS)
@pytest.mark.parametrize("ebayes", EBAYES)
def test_the_average_expression_is_that_of_the_fit(mixed, ebayes):
    fit = _fit(mixed=mixed, ebayes=ebayes)

    np.testing.assert_array_equal(_table(fit)["ave_expr"].to_numpy(), fit.ave_expr)


# =============================================================================
# 4. Without ebayes: ordinary statistics
# =============================================================================


def _ordinary(fit, name=TESTED):
    """t and p of a column from sigma and the test degrees of freedom, row by row."""
    j = _column_of(fit, name)
    t = np.full(len(fit.gene_names), np.nan)
    p = np.full(len(fit.gene_names), np.nan)
    for g in range(len(fit.gene_names)):
        se = fit.sigma[g] * fit.stdev_unscaled[g, j]
        if np.isfinite(se) and se > 0:
            t[g] = fit.coefficients[g, j] / se
            df = fit.df_resid_test[g, j]
            if np.isfinite(df) and df > 0:
                p[g] = 2.0 * t_dist.sf(abs(t[g]), df)
    return t, p


@pytest.mark.parametrize("mixed", MODELS)
@pytest.mark.parametrize("contrast", [False, True], ids=["no_contrasts", "contrasts"])
def test_without_ebayes_t_is_the_estimate_over_its_standard_error(mixed, contrast):
    fit = _fit(mixed=mixed, contrast=contrast)
    expected, _ = _ordinary(fit)

    np.testing.assert_allclose(_table(fit)["t"].to_numpy(), expected, rtol=1e-12)


@pytest.mark.parametrize("mixed", MODELS)
@pytest.mark.parametrize("contrast", [False, True], ids=["no_contrasts", "contrasts"])
def test_without_ebayes_p_uses_the_test_degrees_of_freedom(mixed, contrast):
    """
    For a mixed model these are the Satterthwaite or Kenward-Roger degrees of
    freedom of the column, not the residual degrees of freedom of the feature.
    """
    fit = _fit(mixed=mixed, contrast=contrast)
    _, expected = _ordinary(fit)

    np.testing.assert_allclose(_table(fit)["p_value"].to_numpy(), expected, rtol=1e-12)


def test_the_test_degrees_of_freedom_of_the_mixed_fit_are_not_the_residual_ones():
    """What the test above rests on."""
    fit = _fit(mixed=True)

    assert np.all(fit.df_resid_test[:, _column_of(fit)] < fit.df_resid_eb - 1.0)


@pytest.mark.parametrize("row", [ZERO_SE_ROW, NEGATIVE_SE_ROW], ids=["zero", "negative"])
@pytest.mark.parametrize("column", ["t"])
@pytest.mark.parametrize("mixed", MODELS)
def test_without_ebayes_a_standard_error_that_is_not_positive_gives_nan(mixed, column, row):
    """An estimate over zero is not an infinite t, and a negative standard error is not a test."""
    fit = _fit(mixed=mixed, spoil=True)

    assert np.isnan(_table(fit)[column].iloc[row])


@pytest.mark.parametrize("mixed", MODELS)
def test_without_ebayes_a_row_without_test_df_keeps_its_t(mixed):
    fit = _fit(mixed=mixed, spoil=True)
    expected, _ = _ordinary(fit)

    row = _table(fit).iloc[NO_DF_ROW]

    assert row["t"] == pytest.approx(expected[NO_DF_ROW], rel=1e-12)
    assert np.isnan(row["p_value"])


@pytest.mark.parametrize("mixed", MODELS)
def test_without_ebayes_the_spoiled_fit_has_the_ordinary_statistics_elsewhere(mixed):
    fit = _fit(mixed=mixed, spoil=True)
    _, expected = _ordinary(fit)

    np.testing.assert_allclose(_table(fit)["p_value"].to_numpy(), expected, rtol=1e-12)


# =============================================================================
# 5. The adjustment
# =============================================================================


@pytest.mark.parametrize("mixed", MODELS)
@pytest.mark.parametrize("ebayes", EBAYES)
@pytest.mark.parametrize("spoil", [False, True], ids=["clean", "spoiled"])
def test_the_adjustment_is_over_the_finite_p_values_of_the_column(mixed, ebayes, spoil):
    fit = _fit(mixed=mixed, ebayes=ebayes, spoil=spoil)

    table = _table(fit)

    np.testing.assert_allclose(
        table["adj_p_val"].to_numpy(),
        _benjamini_hochberg(table["p_value"].to_numpy()),
        rtol=1e-12,
    )


@pytest.mark.parametrize("mixed", MODELS)
@pytest.mark.parametrize("ebayes", EBAYES)
def test_rows_without_a_p_value_have_no_adjusted_p_value(mixed, ebayes):
    fit = _fit(mixed=mixed, ebayes=ebayes, spoil=True)

    table = _table(fit)

    assert sorted(np.flatnonzero(table["p_value"].isna())) == sorted(NO_P_ROWS)
    assert sorted(np.flatnonzero(table["adj_p_val"].isna())) == sorted(NO_P_ROWS)


@pytest.mark.parametrize("ebayes", EBAYES)
def test_a_contrast_is_adjusted_alone(ebayes):
    """The other tested columns of the fit take no part."""
    fit = _fit(mixed=True, ebayes=ebayes, contrast=True)

    table = _table(fit, coef=CONTRAST)

    np.testing.assert_allclose(
        table["adj_p_val"].to_numpy(),
        _benjamini_hochberg(table["p_value"].to_numpy()),
        rtol=1e-12,
    )


def test_adjust_method_none_leaves_the_p_values():
    table = _table(_fit(spoil=True), adjust_method="none")

    np.testing.assert_array_equal(table["adj_p_val"].to_numpy(), table["p_value"].to_numpy())


def test_bonferroni_counts_the_finite_p_values_only():
    table = _table(_fit(spoil=True), adjust_method="bonferroni")
    p = table["p_value"].to_numpy()
    n_finite = int(np.isfinite(p).sum())

    np.testing.assert_allclose(
        table["adj_p_val"].to_numpy(), np.minimum(1.0, p * n_finite), rtol=1e-12
    )


def test_a_column_with_no_p_value_at_all_gives_a_table_of_nan():
    fit = _make_fit()
    fit.df_resid_test[:, _column_of(fit)] = np.nan

    table = _table(fit)

    assert table["p_value"].isna().all()
    assert table["adj_p_val"].isna().all()


# =============================================================================
# 6. status
# =============================================================================


@pytest.mark.parametrize(
    "row, word",
    [(0, "success"), (BOUNDARY_ROW, "boundary"), (FAILED_ROW, "failed"), (LOW_DF_ROW, "low_df")],
)
@pytest.mark.parametrize("mixed", MODELS)
@pytest.mark.parametrize("ebayes", EBAYES)
def test_status_is_that_of_the_feature(mixed, ebayes, row, word):
    fit = _fit(mixed=mixed, ebayes=ebayes, spoil=True)

    assert _table(fit)["status"].iloc[row] == word


@pytest.mark.parametrize("row", [NO_DF_ROW, ZERO_SE_ROW, NEGATIVE_SE_ROW])
@pytest.mark.parametrize("ebayes", EBAYES)
def test_a_row_without_a_p_value_keeps_the_status_of_its_fit(ebayes, row):
    fit = _fit(mixed=True, ebayes=ebayes, spoil=True)

    assert _table(fit)["status"].iloc[row] == "success"


@pytest.mark.parametrize("mixed", MODELS)
@pytest.mark.parametrize("ebayes", EBAYES)
def test_status_has_no_other_word(mixed, ebayes):
    fit = _fit(mixed=mixed, ebayes=ebayes, spoil=True)

    assert set(_table(fit)["status"]) == STATUS_WORDS


@pytest.mark.parametrize("row", NO_FIT_ROWS, ids=["failed", "low_df"])
@pytest.mark.parametrize("column", ["logfc", "t"])
@pytest.mark.parametrize("ebayes", EBAYES)
def test_a_feature_without_a_fit_has_nan_statistics(ebayes, column, row):
    fit = _fit(mixed=True, ebayes=ebayes, spoil=True)

    assert np.isnan(_table(fit)[column].iloc[row])


@pytest.mark.parametrize("column", ["logfc", "t", "p_value", "adj_p_val"])
@pytest.mark.parametrize("ebayes", EBAYES)
def test_a_boundary_feature_has_numbers(ebayes, column):
    fit = _fit(mixed=True, ebayes=ebayes, spoil=True)

    assert np.isfinite(_table(fit)[column].iloc[BOUNDARY_ROW])


# =============================================================================
# 7. statistics
# =============================================================================


@pytest.mark.parametrize("mixed", MODELS)
def test_without_ebayes_the_statistics_are_ordinary(mixed):
    assert set(_table(_fit(mixed=mixed))["statistics"]) == {"ordinary"}


@pytest.mark.parametrize("mixed", MODELS)
def test_after_ebayes_the_statistics_are_moderated(mixed):
    fit = _fit(mixed=mixed, ebayes=True)
    assert np.isfinite(fit.df_prior) and fit.df_prior > 0

    assert set(_table(fit)["statistics"]) == {"moderated"}


def test_after_ebayes_with_an_infinite_prior_the_statistics_are_moderated():
    """The prior variance still enters."""
    fit = _fit(ebayes=True, equal_variances=True)
    assert np.isposinf(fit.df_prior)

    assert set(_table(fit)["statistics"]) == {"moderated"}


@pytest.mark.parametrize("n_features", [1, 2])
def test_after_ebayes_with_a_prior_of_zero_the_statistics_are_ordinary(n_features):
    """Fewer than three features: ebayes ran and shrank nothing."""
    fit = _fit(ebayes=True, n_features=n_features)
    assert fit.df_prior == 0.0

    assert set(_table(fit)["statistics"]) == {"ordinary"}


@pytest.mark.parametrize("mixed", MODELS)
@pytest.mark.parametrize("ebayes, word", [(False, "ordinary"), (True, "moderated")])
@pytest.mark.parametrize("row", NO_FIT_ROWS, ids=["failed", "low_df"])
def test_a_feature_without_a_fit_carries_the_word_of_the_table(mixed, ebayes, word, row):
    """So that the table says which calculation was run, on every row."""
    fit = _fit(mixed=mixed, ebayes=ebayes, spoil=True)

    assert _table(fit)["statistics"].iloc[row] == word


@pytest.mark.parametrize("mixed", MODELS)
@pytest.mark.parametrize("ebayes", EBAYES)
def test_unavailable_is_for_that_row_alone(mixed, ebayes):
    fit = _fit(mixed=mixed, ebayes=ebayes, spoil=True)

    words = _table(fit)["statistics"]

    assert list(np.flatnonzero(words == "unavailable")) == [NO_DF_ROW]


@pytest.mark.parametrize("ebayes", EBAYES)
def test_unavailable_is_for_the_column_without_df_alone(ebayes):
    """The same feature in another column has its statistics."""
    fit = _fit(mixed=True, ebayes=ebayes, spoil=True)

    words = _table(fit, coef="age")["statistics"]

    assert "unavailable" not in set(words)


@pytest.mark.parametrize("ebayes", EBAYES)
def test_an_unavailable_row_has_its_estimate_and_its_t(ebayes):
    fit = _fit(mixed=True, ebayes=ebayes, spoil=True)

    row = _table(fit).iloc[NO_DF_ROW]

    assert np.isfinite(row["logfc"]) and np.isfinite(row["t"])
    assert np.isnan(row["p_value"]) and np.isnan(row["adj_p_val"])


@pytest.mark.parametrize("ebayes, word", [(False, "ordinary"), (True, "moderated")])
@pytest.mark.parametrize("row", [ZERO_SE_ROW, NEGATIVE_SE_ROW], ids=["zero", "negative"])
def test_a_row_without_a_standard_error_carries_the_word_of_the_table(ebayes, word, row):
    """It has test degrees of freedom; what it lacks is a standard error."""
    fit = _fit(mixed=True, ebayes=ebayes, spoil=True)

    assert _table(fit)["statistics"].iloc[row] == word


@pytest.mark.parametrize("mixed", MODELS)
@pytest.mark.parametrize("ebayes", EBAYES)
def test_statistics_has_no_other_word(mixed, ebayes):
    fit = _fit(mixed=mixed, ebayes=ebayes, spoil=True)

    assert set(_table(fit)["statistics"]) <= STATISTICS_WORDS


def test_the_adjustment_does_not_go_by_the_word():
    """
    A row called moderated and without a p-value is left out of the
    adjustment, as an unavailable one is: what counts is the p-value.
    """
    fit = _fit(mixed=True, ebayes=True, spoil=True)

    table = _table(fit)
    left_out = table["adj_p_val"].isna()

    assert set(table.loc[left_out, "statistics"]) == {"moderated", "unavailable"}
    np.testing.assert_array_equal(left_out.to_numpy(), table["p_value"].isna().to_numpy())


# =============================================================================
# 8. b, z_std and ddf_method
# =============================================================================


@pytest.mark.parametrize("column", ["b", "z_std"])
@pytest.mark.parametrize("mixed", [pytest.param(True, id="mixed")])
def test_without_ebayes_there_is_no_such_column(mixed, column):
    assert column not in _table(_fit(mixed=mixed)).columns


@pytest.mark.parametrize("column", ["b", "z_std"])
@pytest.mark.parametrize("n_features", [2], ids=["prior_of_zero"])
def test_after_ebayes_the_column_is_there_whatever_the_statistics_are(n_features, column):
    """Tied to whether ebayes ran, so that the columns of assays line up."""
    assert column in _table(_fit(ebayes=True, n_features=n_features)).columns


LABELS = [
    "Satterthwaite",
    "Kenward-Roger",
    "Satterthwaite (KR fallback: ill-conditioned adjusted covariance)",
    "Kenward-Roger (df not computed: zero variance; not finite)",
]


@pytest.mark.parametrize("ebayes", EBAYES)
def test_ddf_method_is_what_each_feature_got(ebayes):
    fit = _make_fit(mixed=True, spoil=True)
    rows = [0, 1, 2, 4]
    for row, label in zip(rows, LABELS, strict=True):
        fit.ddf_method_used[row] = label
    if ebayes:
        fit = _quietly(dp.ebayes, fit)

    column = _table(fit)["ddf_method"]

    assert list(column.iloc[rows]) == LABELS
    assert column.iloc[5] == "Satterthwaite"


@pytest.mark.parametrize("ebayes", EBAYES)
@pytest.mark.parametrize("row", NO_FIT_ROWS, ids=["failed", "low_df"])
def test_ddf_method_is_missing_for_a_feature_without_a_fit(ebayes, row):
    fit = _fit(mixed=True, ebayes=ebayes, spoil=True)

    assert pd.isna(_table(fit)["ddf_method"].iloc[row])


# =============================================================================
# 9. The order of the columns and of the rows
# =============================================================================


@pytest.mark.parametrize(
    "mixed, ebayes, assay_name, expected",
    [
        pytest.param(
            False,
            False,
            None,
            ["id", "logfc", "ave_expr", "t", "p_value", "adj_p_val", "status", "statistics"],
            id="fixed_without_ebayes",
        ),
        pytest.param(
            False,
            True,
            None,
            ["id", "logfc", "ave_expr", "t", "p_value", "adj_p_val", "b", "z_std"]
            + ["status", "statistics"],
            id="fixed_with_ebayes",
        ),
        pytest.param(
            True,
            True,
            "T cells",
            ["assay", "id", "logfc", "ave_expr", "t", "p_value", "adj_p_val", "b", "z_std"]
            + ["status", "statistics", "ddf_method"],
            id="mixed_with_ebayes_and_an_assay",
        ),
    ],
)
def test_the_columns_and_their_order(mixed, ebayes, assay_name, expected):
    fit = _fit(mixed=mixed, ebayes=ebayes)

    table = _quietly(dp.get_results, fit, coef=TESTED, assay_name=assay_name)

    assert list(table.columns) == expected


def test_the_assay_column_holds_the_name_given():
    table = dp.get_results(_fit(), coef=TESTED, assay_name="T cells")

    assert set(table["assay"]) == {"T cells"}


def test_the_assay_name_of_the_fit_is_used_when_none_is_given():
    table = dp.get_results(_fit(assay_name="B cells"), coef=TESTED)

    assert set(table["assay"]) == {"B cells"}


@pytest.mark.parametrize("ebayes", EBAYES)
def test_rows_are_sorted_by_p_value_with_the_missing_last(ebayes):
    fit = _fit(mixed=True, ebayes=ebayes, spoil=True)

    p = _quietly(dp.get_results, fit, coef=TESTED)["p_value"].to_numpy()
    n_finite = int(np.isfinite(p).sum())

    assert n_finite == N_FEATURES - len(NO_P_ROWS)
    assert np.all(np.diff(p[:n_finite]) >= 0)
    assert np.all(np.isnan(p[n_finite:]))


def test_sort_by_none_keeps_the_order_of_the_fit():
    fit = _fit(spoil=True)

    table = dp.get_results(fit, coef=TESTED, sort_by="none")

    assert list(table["id"]) == list(fit.gene_names)


def test_the_index_of_the_table_counts_from_zero():
    table = dp.get_results(_fit(spoil=True), coef=TESTED)

    assert list(table.index) == list(range(N_FEATURES))


# =============================================================================
# 10. Several assays: coef
# =============================================================================


def _assays(ebayes=True, spoil=True, mixed=(True, True, True), contrast=(False, False, False)):
    """Three assays, of different numbers of features."""
    names = ["B cells", "T cells", "monocytes"]
    return {
        name: _fit(
            mixed=mixed[i],
            ebayes=ebayes,
            spoil=spoil,
            contrast=contrast[i],
            n_features=N_FEATURES + 5 * i,
            seed=SEED + i,
        )
        for i, name in enumerate(names)
    }


def _multi(fits, coef=TESTED, **kwargs):
    return _quietly(dp.get_results_multi_assay, fits, coef=coef, **kwargs)


def test_the_multi_assay_function_needs_a_coef():
    with pytest.raises(TypeError):
        dp.get_results_multi_assay(_assays())


@pytest.mark.parametrize("coef", [None, 1, True, [TESTED]], ids=repr)
def test_the_multi_assay_function_takes_one_name(coef):
    with pytest.raises(TypeError, match=TESTED):
        dp.get_results_multi_assay(_assays(), coef=coef)


@pytest.mark.parametrize("ebayes", EBAYES)
def test_the_multi_assay_table_has_a_row_for_every_feature_of_every_assay(ebayes):
    fits = _assays(ebayes=ebayes)

    table = _multi(fits)

    assert len(table) == sum(len(fit.gene_names) for fit in fits.values())
    for name, fit in fits.items():
        assert sorted(table.loc[table["assay"] == name, "id"]) == sorted(fit.gene_names)


@pytest.mark.parametrize("column", ["logfc", "t", "p_value", "status", "statistics"])
@pytest.mark.parametrize("ebayes", EBAYES)
def test_each_assay_has_the_rows_of_its_own_table(ebayes, column):
    fits = _assays(ebayes=ebayes)

    table = _multi(fits, sort_by="none")

    for name, fit in fits.items():
        own = _table(fit)[column]
        rows = table[table["assay"] == name].set_index("id").loc[list(fit.gene_names), column]
        pd.testing.assert_series_equal(rows, own, check_names=False)


@pytest.mark.parametrize("ebayes", EBAYES)
def test_the_adjustment_is_across_the_assays(ebayes):
    table = _multi(_assays(ebayes=ebayes), sort_by="none")

    np.testing.assert_allclose(
        table["adj_p_val"].to_numpy(),
        _benjamini_hochberg(table["p_value"].to_numpy()),
        rtol=1e-12,
    )


def test_the_key_is_the_name_of_an_assay_whose_fit_has_none():
    fits = _assays()

    assert set(_multi(fits)["assay"]) == set(fits)


def test_the_name_of_the_fit_comes_before_its_key():
    fits = {"first": _fit(ebayes=True, assay_name="B cells"), "T cells": _fit(ebayes=True)}

    assert set(_multi(fits)["assay"]) == {"B cells", "T cells"}


def test_two_fits_with_the_same_assay_name_raise():
    fits = {
        "batch_1": _fit(ebayes=True, assay_name="B cells"),
        "batch_2": _fit(ebayes=True, assay_name="B cells"),
    }

    with pytest.raises(ValueError, match="B cells"):
        dp.get_results_multi_assay(fits, coef=TESTED)


@pytest.mark.parametrize("key", ["batch_1", "batch_2"])
def test_the_error_for_a_repeated_assay_name_gives_the_keys(key):
    fits = {
        "batch_1": _fit(ebayes=True, assay_name="B cells"),
        "batch_2": _fit(ebayes=True, assay_name="B cells"),
        "T cells": _fit(ebayes=True),
    }

    with pytest.raises(ValueError, match=key):
        dp.get_results_multi_assay(fits, coef=TESTED)


def test_a_fit_named_as_the_key_of_another_raises():
    fits = {
        "B cells": _fit(ebayes=True),
        "other": _fit(ebayes=True, assay_name="B cells"),
    }

    with pytest.raises(ValueError, match="B cells"):
        dp.get_results_multi_assay(fits, coef=TESTED)


def test_a_repeated_assay_name_raises_before_a_missing_column_is_skipped():
    fits = {
        "batch_1": _fit(ebayes=True, assay_name="B cells"),
        "batch_2": _fit(ebayes=True, assay_name="B cells", coef_names=["Intercept", "age"]),
    }

    with pytest.raises(ValueError, match="batch_1"):
        dp.get_results_multi_assay(fits, coef=TESTED, on_missing="skip")


# =============================================================================
# 11. Several assays: an assay without the column
# =============================================================================


def _one_without_the_contrast(ebayes=True):
    """The contrast is in the first two assays and not in the third."""
    return _assays(ebayes=ebayes, contrast=(True, True, False))


def test_an_assay_without_the_column_raises_by_default():
    with pytest.raises(ValueError, match="monocytes") as error:
        dp.get_results_multi_assay(_one_without_the_contrast(), coef=CONTRAST)

    assert CONTRAST in str(error.value)


def test_on_missing_raise_is_the_default():
    with pytest.raises(ValueError, match="monocytes"):
        dp.get_results_multi_assay(_one_without_the_contrast(), coef=CONTRAST, on_missing="raise")


def test_on_missing_skip_leaves_the_assay_out():
    fits = _one_without_the_contrast()

    table = _multi(fits, coef=CONTRAST, on_missing="skip")

    assert set(table["assay"]) == {"B cells", "T cells"}


def test_on_missing_skip_warns_and_names_the_assay():
    with pytest.warns(UserWarning, match="monocytes"):
        dp.get_results_multi_assay(_one_without_the_contrast(), coef=CONTRAST, on_missing="skip")


def test_on_missing_skip_adjusts_across_the_assays_that_are_left():
    table = _multi(_one_without_the_contrast(), coef=CONTRAST, on_missing="skip", sort_by="none")

    np.testing.assert_allclose(
        table["adj_p_val"].to_numpy(),
        _benjamini_hochberg(table["p_value"].to_numpy()),
        rtol=1e-12,
    )


def test_on_missing_skip_with_no_assay_left_raises():
    """No empty table is returned."""
    fits = _assays(contrast=(False, False, False))

    with pytest.raises(ValueError, match=CONTRAST), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dp.get_results_multi_assay(fits, coef=CONTRAST, on_missing="skip")


def test_on_missing_takes_two_words():
    with pytest.raises(ValueError, match="on_missing"):
        dp.get_results_multi_assay(_assays(), coef=TESTED, on_missing="ignore")


def test_no_assays_at_all_raise():
    with pytest.raises(ValueError):
        dp.get_results_multi_assay({}, coef=TESTED)


# =============================================================================
# 12. Several assays: with ebayes and without
# =============================================================================


def test_assays_with_ebayes_and_without_raise_and_name_the_assays():
    fits = _assays(ebayes=True)
    fits["T cells"] = _fit(mixed=True, ebayes=False, spoil=True)

    with pytest.raises(ValueError, match="T cells") as error:
        dp.get_results_multi_assay(fits, coef=TESTED)

    assert "B cells" in str(error.value) and "monocytes" in str(error.value)


def test_on_missing_skip_does_not_skip_an_assay_without_ebayes():
    """The caller splits them; there is no word that lets the mixture through."""
    fits = _assays(ebayes=True)
    fits["T cells"] = _fit(mixed=True, ebayes=False, spoil=True)

    with pytest.raises(ValueError, match="T cells"):
        dp.get_results_multi_assay(fits, coef=TESTED, on_missing="skip")


def test_assays_with_ebayes_whose_statistics_differ_go_together():
    """One assay of two features is ordinary after ebayes; that is not a mixture."""
    fits = _assays(ebayes=True)
    fits["rare"] = _fit(mixed=True, ebayes=True, n_features=2)

    table = _multi(fits)

    assert set(table.loc[table["assay"] == "rare", "statistics"]) == {"ordinary"}
    assert set(table.loc[table["assay"] == "B cells", "statistics"]) >= {"moderated"}


# =============================================================================
# 13. Several assays: any other error
# =============================================================================


@pytest.mark.parametrize("on_missing", ["raise", "skip"])
def test_an_assay_that_cannot_give_a_table_raises(on_missing):
    """It used to be a warning, and the assay left out."""
    fits = _assays()
    broken = _fit(mixed=True, ebayes=True)
    broken.sigma = np.array([])
    fits["broken"] = broken

    with pytest.raises(ValueError, match="sigma"):
        dp.get_results_multi_assay(fits, coef=TESTED, on_missing=on_missing)


# =============================================================================
# 14. Several assays: fixed-effects and mixed-model fits together
# =============================================================================


@pytest.mark.parametrize("ebayes", EBAYES)
def test_ddf_method_is_missing_for_the_rows_of_a_fixed_effects_assay(ebayes):
    fits = _assays(ebayes=ebayes, spoil=False, mixed=(True, False, True))

    table = _multi(fits)

    assert table.loc[table["assay"] == "T cells", "ddf_method"].isna().all()
    assert set(table.loc[table["assay"] == "B cells", "ddf_method"]) == {"Satterthwaite"}


@pytest.mark.parametrize("ebayes", EBAYES)
def test_fixed_effects_assays_alone_have_no_ddf_method(ebayes):
    fits = _assays(ebayes=ebayes, spoil=False, mixed=(False, False, False))

    assert "ddf_method" not in _multi(fits).columns


@pytest.mark.parametrize(
    "ebayes, expected",
    [
        pytest.param(
            False,
            ["assay", "id", "logfc", "ave_expr", "t", "p_value", "adj_p_val"]
            + ["status", "statistics", "ddf_method"],
            id="without_ebayes",
        ),
        pytest.param(
            True,
            ["assay", "id", "logfc", "ave_expr", "t", "p_value", "adj_p_val", "b", "z_std"]
            + ["status", "statistics", "ddf_method"],
            id="with_ebayes",
        ),
    ],
)
def test_the_columns_of_the_multi_assay_table_and_their_order(ebayes, expected):
    assert list(_multi(_assays(ebayes=ebayes)).columns) == expected


# =============================================================================
# 16. sort_by
# =============================================================================


def _sorted(fit, sort_by):
    return _quietly(dp.get_results, fit, coef=TESTED, sort_by=sort_by)


def _finite_then_missing(values):
    """The finite values, and whether every missing value comes after them."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    n_finite = int(finite.sum())
    return values[:n_finite], bool(finite[:n_finite].all() and not finite[n_finite:].any())


@pytest.mark.parametrize("ebayes", EBAYES)
def test_sort_by_adj_p_is_ascending(ebayes):
    values, _ = _finite_then_missing(
        _sorted(_fit(mixed=True, ebayes=ebayes, spoil=True), "adj_p")["adj_p_val"]
    )
    assert np.all(np.diff(values) >= 0)


@pytest.mark.parametrize("ebayes", EBAYES)
def test_sort_by_adj_p_puts_the_missing_last(ebayes):
    _, missing_last = _finite_then_missing(
        _sorted(_fit(mixed=True, ebayes=ebayes, spoil=True), "adj_p")["adj_p_val"]
    )
    assert missing_last


@pytest.mark.parametrize("column", ["logfc", "t"])
@pytest.mark.parametrize("ebayes", EBAYES)
def test_sort_by_logfc_or_t_is_by_size_descending(ebayes, column):
    values, _ = _finite_then_missing(
        _sorted(_fit(mixed=True, ebayes=ebayes, spoil=True), column)[column]
    )
    assert np.all(np.diff(np.abs(values)) <= 0)


@pytest.mark.parametrize("column", ["logfc", "t"])
def test_sort_by_logfc_or_t_is_not_by_sign(column):
    """The premise of the test above: the column has values of both signs."""
    values = _sorted(_fit(mixed=True, ebayes=True, spoil=True), column)[column].to_numpy()
    assert np.nanmin(values) < 0 < np.nanmax(values)


@pytest.mark.parametrize("column", ["logfc", "t"])
@pytest.mark.parametrize("ebayes", EBAYES)
def test_sort_by_logfc_or_t_puts_the_missing_last(ebayes, column):
    _, missing_last = _finite_then_missing(
        _sorted(_fit(mixed=True, ebayes=ebayes, spoil=True), column)[column]
    )
    assert missing_last


def test_sort_by_b_is_descending():
    values, _ = _finite_then_missing(_sorted(_fit(mixed=True, ebayes=True, spoil=True), "b")["b"])
    assert np.all(np.diff(values) <= 0)


def test_sort_by_b_puts_the_missing_last():
    _, missing_last = _finite_then_missing(
        _sorted(_fit(mixed=True, ebayes=True, spoil=True), "b")["b"]
    )
    assert missing_last


@pytest.mark.parametrize(
    "written, lower", [("P", "p"), ("ADJ_P", "adj_p"), ("LogFC", "logfc"), ("T", "t"), ("B", "b")]
)
def test_sort_by_is_read_in_any_case(written, lower):
    fit = _fit(mixed=True, ebayes=True, spoil=True)
    pd.testing.assert_frame_equal(_sorted(fit, written), _sorted(fit, lower))


def test_sort_by_none_is_read_in_any_case():
    fit = _fit(spoil=True)
    assert list(_sorted(fit, "None")["id"]) == list(fit.gene_names)


@pytest.mark.parametrize("unknown", ["pval", "p_value", "fdr", ""], ids=repr)
@pytest.mark.parametrize("ebayes", EBAYES)
def test_a_sort_by_it_does_not_know_sorts_by_p_value(ebayes, unknown):
    """As 0.2.1 does: no error and no warning."""
    fit = _fit(mixed=True, ebayes=ebayes, spoil=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = dp.get_results(fit, coef=TESTED, sort_by=unknown)
    pd.testing.assert_frame_equal(table, _sorted(fit, "p"))


def test_sort_by_b_without_ebayes_keeps_the_order_of_the_fit():
    """As 0.2.1 does: the table has no column "b" to sort by, and nothing says so."""
    fit = _fit(mixed=True, spoil=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = dp.get_results(fit, coef=TESTED, sort_by="b")
    assert list(table["id"]) == list(fit.gene_names)


@pytest.mark.parametrize("column", ["logfc", "t"])
def test_the_multi_assay_table_sorts_by_size_across_the_assays(column):
    values, _ = _finite_then_missing(_multi(_assays(), sort_by=column)[column])
    assert np.all(np.diff(np.abs(values)) <= 0)


@pytest.mark.parametrize("unknown", ["pval", ""], ids=repr)
def test_the_multi_assay_table_sorts_by_p_value_for_a_sort_by_it_does_not_know(unknown):
    fits = _assays()
    pd.testing.assert_frame_equal(_multi(fits, sort_by=unknown), _multi(fits, sort_by="p"))
