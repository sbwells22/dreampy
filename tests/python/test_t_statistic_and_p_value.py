"""
The one routine that makes a t-statistic and a p-value, and eBayes through it.

dreampy.ebayes.t_statistic_and_p_value(estimate, stdev_unscaled, variance, df)
returns, for every gene and tested column,

    se = stdev_unscaled * sqrt(variance)
    t  = estimate / se
    p  = 2 * P(T_df > |t|)

    1. On ordinary inputs it is that arithmetic, element by element.
    2. A standard error that is not a positive finite number gives NaN for t
       and for p. Each way of getting one is its own test, because 0 / 0 and
       x / 0 are different things to a computer and the same thing here:
       an estimate of zero over a standard error of zero; any other estimate
       over a standard error of zero; a negative, an infinite and a NaN
       standard error. An estimate of zero over a real standard error is a
       t of zero and a p of one.
    3. Degrees of freedom that are NaN, zero or negative leave t as it is and
       give NaN for p. Infinite degrees of freedom are the normal
       distribution. The p-value is not floored.
    4. The shapes it takes: a variance for each gene, or one that broadcasts;
       degrees of freedom as one number, one for each gene, or one for each
       gene and column.
    5. eBayes makes its t and p through the routine, and its statistics are
       what they were: t, p, z_std and the log-odds are compared with the
       formulas written out one element at a time, as the code before had
       them.
    6. Through eBayes, each of the cases of 2 gives NaN in that gene's column
       for t, p, z_std and the log-odds, and leaves the other genes and the
       other column with what they have without it.

Not covered here: the table of get_results, which does not use the routine
yet; the estimation of the prior; robust empirical Bayes.
"""

import numpy as np
import pytest
from scipy.stats import norm
from scipy.stats import t as t_dist

from dreampy.ebayes import eBayes

SEED = 11
N_GENES = 60
N_COLUMNS = 3


def _routine():
    # Imported where it is used, so that every test of this file is collected
    # and fails for itself while the routine does not exist.
    from dreampy.ebayes import t_statistic_and_p_value

    return t_statistic_and_p_value


# =============================================================================
# The inputs
# =============================================================================


def _inputs(n_genes=N_GENES, n_columns=N_COLUMNS):
    rng = np.random.default_rng(SEED)
    return {
        "estimate": rng.normal(0.0, 1.5, size=(n_genes, n_columns)),
        "stdev_unscaled": rng.uniform(0.1, 0.9, size=(n_genes, n_columns)),
        "variance": rng.uniform(0.3, 2.5, size=n_genes),
        "df": rng.uniform(4.0, 30.0, size=(n_genes, n_columns)),
    }


def _one_by_one(estimate, stdev_unscaled, variance, df):
    """t and p of every element, each computed alone."""
    t = np.empty_like(estimate)
    p = np.empty_like(estimate)
    for g in range(estimate.shape[0]):
        for j in range(estimate.shape[1]):
            se = float(np.sqrt(variance[g]) * stdev_unscaled[g, j])
            t[g, j] = float(estimate[g, j]) / se
            p[g, j] = 2.0 * t_dist.sf(abs(t[g, j]), df[g, j])
    return t, p


# =============================================================================
# 1. Ordinary inputs
# =============================================================================


def test_t_is_the_estimate_over_its_standard_error():
    inputs = _inputs()
    t, _p = _routine()(**inputs)
    np.testing.assert_array_equal(t, _one_by_one(**inputs)[0])


def test_p_is_the_two_sided_tail_of_t():
    inputs = _inputs()
    _t, p = _routine()(**inputs)
    np.testing.assert_array_equal(p, _one_by_one(**inputs)[1])


def test_both_have_the_shape_of_the_estimates():
    t, p = _routine()(**_inputs())
    assert t.shape == p.shape == (N_GENES, N_COLUMNS)


def test_the_inputs_are_not_changed():
    inputs = _inputs()
    before = {name: value.copy() for name, value in inputs.items()}
    _routine()(**inputs)
    for name, value in inputs.items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)


def test_a_negative_estimate_has_a_negative_t_and_the_same_p():
    inputs = _inputs()
    t, p = _routine()(**inputs)
    inputs["estimate"] = -inputs["estimate"]
    t_reversed, p_reversed = _routine()(**inputs)
    np.testing.assert_array_equal(t_reversed, -t)
    np.testing.assert_array_equal(p_reversed, p)


# =============================================================================
# 2. A standard error that is not a positive finite number
# =============================================================================

# name: the estimate and the unscaled standard deviation of the one bad entry
NO_STANDARD_ERROR = {
    "zero over zero": (0.0, 0.0),
    "an estimate over zero": (1.7, 0.0),
    "a negative estimate over zero": (-1.7, 0.0),
    "a negative standard deviation": (1.7, -0.4),
    "an infinite standard deviation": (1.7, np.inf),
    "a standard deviation that is NaN": (1.7, np.nan),
    "an estimate that is NaN": (np.nan, 0.4),
}
BAD = (5, 1)


def _with_one_bad_entry(case):
    inputs = _inputs()
    estimate, stdev = NO_STANDARD_ERROR[case]
    inputs["estimate"][BAD] = estimate
    inputs["stdev_unscaled"][BAD] = stdev
    return inputs


@pytest.mark.parametrize("case", list(NO_STANDARD_ERROR))
def test_without_a_standard_error_there_is_no_t(case):
    t, _p = _routine()(**_with_one_bad_entry(case))
    assert np.isnan(t[BAD])


@pytest.mark.parametrize("case", list(NO_STANDARD_ERROR))
def test_without_a_standard_error_there_is_no_p(case):
    _t, p = _routine()(**_with_one_bad_entry(case))
    assert np.isnan(p[BAD])


@pytest.mark.parametrize("case", list(NO_STANDARD_ERROR))
def test_without_a_standard_error_the_other_entries_are_as_they_were(case):
    clean_t, clean_p = _routine()(**_inputs())
    t, p = _routine()(**_with_one_bad_entry(case))
    others = np.ones(t.shape, dtype=bool)
    others[BAD] = False
    np.testing.assert_array_equal(t[others], clean_t[others])
    np.testing.assert_array_equal(p[others], clean_p[others])


@pytest.mark.parametrize("case", list(NO_STANDARD_ERROR))
def test_without_a_standard_error_nothing_is_warned_of(case):
    inputs = _with_one_bad_entry(case)
    with np.errstate(all="raise"):
        _routine()(**inputs)


@pytest.mark.parametrize("variance", [0.0, -1.0, np.nan, np.inf], ids=repr)
def test_a_variance_that_is_not_positive_and_finite_gives_no_statistic(variance):
    inputs = _inputs()
    inputs["variance"][BAD[0]] = variance
    t, p = _routine()(**inputs)
    assert np.isnan(t[BAD[0]]).all()
    assert np.isnan(p[BAD[0]]).all()


def test_an_estimate_of_zero_with_a_standard_error_has_a_t_of_zero():
    inputs = _inputs()
    inputs["estimate"][BAD] = 0.0
    t, _p = _routine()(**inputs)
    assert t[BAD] == 0.0


def test_an_estimate_of_zero_with_a_standard_error_has_a_p_of_one():
    inputs = _inputs()
    inputs["estimate"][BAD] = 0.0
    _t, p = _routine()(**inputs)
    assert p[BAD] == 1.0


# =============================================================================
# 3. The degrees of freedom
# =============================================================================


@pytest.mark.parametrize("df", [np.nan, 0.0, -3.0], ids=repr)
def test_without_degrees_of_freedom_there_is_a_t(df):
    inputs = _inputs()
    clean_t, _p = _routine()(**inputs)
    inputs["df"][BAD] = df
    t, _p = _routine()(**inputs)
    np.testing.assert_array_equal(t, clean_t)


@pytest.mark.parametrize("df", [np.nan, 0.0, -3.0], ids=repr)
def test_without_degrees_of_freedom_there_is_no_p(df):
    inputs = _inputs()
    inputs["df"][BAD] = df
    _t, p = _routine()(**inputs)
    expected = np.zeros(p.shape, dtype=bool)
    expected[BAD] = True
    np.testing.assert_array_equal(np.isnan(p), expected)


def test_infinite_degrees_of_freedom_are_the_normal_distribution():
    inputs = _inputs()
    inputs["df"] = np.full((N_GENES, N_COLUMNS), np.inf)
    t, p = _routine()(**inputs)
    np.testing.assert_allclose(p, 2.0 * norm.sf(np.abs(t)), rtol=1e-12)


def test_a_p_value_is_not_floored():
    # a t of 60 on 40 degrees of freedom has a p of about 1e-41
    t, p = _routine()(np.array([[60.0]]), np.array([[1.0]]), np.array([1.0]), np.array([[40.0]]))
    assert t[0, 0] == 60.0
    assert 0.0 < p[0, 0] < 1e-30
    assert p[0, 0] == 2.0 * t_dist.sf(60.0, 40.0)


def test_a_p_value_that_underflows_is_zero():
    _t, p = _routine()(np.array([[1e200]]), np.array([[1.0]]), np.array([1.0]), np.array([[1e6]]))
    assert p[0, 0] == 0.0


# =============================================================================
# 4. The shapes it takes
# =============================================================================


def test_degrees_of_freedom_may_be_one_number():
    inputs = _inputs()
    full = _routine()(**{**inputs, "df": np.full((N_GENES, N_COLUMNS), 12.5)})
    one = _routine()(**{**inputs, "df": 12.5})
    np.testing.assert_array_equal(one[0], full[0])
    np.testing.assert_array_equal(one[1], full[1])


def test_degrees_of_freedom_may_be_one_for_each_gene():
    inputs = _inputs()
    per_gene = inputs["df"][:, 0].copy()
    full = _routine()(**{**inputs, "df": np.repeat(per_gene[:, None], N_COLUMNS, axis=1)})
    short = _routine()(**{**inputs, "df": per_gene})
    np.testing.assert_array_equal(short[0], full[0])
    np.testing.assert_array_equal(short[1], full[1])


def test_the_variance_may_have_a_column_for_each_tested_column():
    inputs = _inputs()
    full = _routine()(**inputs)
    wide = _routine()(
        **{**inputs, "variance": np.repeat(inputs["variance"][:, None], N_COLUMNS, axis=1)}
    )
    np.testing.assert_array_equal(wide[0], full[0])
    np.testing.assert_array_equal(wide[1], full[1])


def test_one_column_is_taken():
    inputs = _inputs(n_columns=1)
    t, p = _routine()(**inputs)
    expected = _one_by_one(**inputs)
    np.testing.assert_array_equal(t, expected[0])
    np.testing.assert_array_equal(p, expected[1])


def test_lists_are_taken():
    t, p = _routine()([[2.0, -1.0]], [[0.5, 0.25]], [4.0], [[10.0, 20.0]])
    np.testing.assert_allclose(t, [[2.0, -2.0]])
    np.testing.assert_allclose(p, [[2 * t_dist.sf(2.0, 10.0), 2 * t_dist.sf(2.0, 20.0)]])


# =============================================================================
# 5. eBayes through the routine
# =============================================================================


def _ebayes_inputs(per_column_df=True):
    rng = np.random.default_rng(SEED + 1)
    df_resid = rng.uniform(8.0, 30.0, size=N_GENES)
    inputs = {
        "coefficients": rng.normal(0.0, 1.5, size=(N_GENES, N_COLUMNS)),
        "stdev_unscaled": rng.uniform(0.1, 0.9, size=(N_GENES, N_COLUMNS)),
        "sigma_sq": rng.uniform(0.3, 2.5, size=N_GENES),
        "df_resid": df_resid,
    }
    if per_column_df:
        inputs["df_resid_test"] = df_resid[:, None] - rng.uniform(0, 3, size=(N_GENES, N_COLUMNS))
    return inputs


def _ebayes_one_by_one(inputs, result):
    """
    t, p, z_std and the log-odds from the prior eBayes estimated, each
    element computed alone with the formulas of limma and variancePartition.
    """
    coefficients, stdev = inputs["coefficients"], inputs["stdev_unscaled"]
    df_resid = inputs["df_resid"]
    df_test = inputs.get("df_resid_test")
    pooled = np.nansum(df_resid)
    proportion = 0.01
    out = {name: np.full(coefficients.shape, np.nan) for name in ("t", "p_value", "z_std", "lods")}
    for g in range(coefficients.shape[0]):
        for j in range(coefficients.shape[1]):
            own = df_resid[g] if df_test is None else df_test[g, j]
            df_total = min(own + result.df_prior, pooled)
            se = float(np.sqrt(result.s2_post[g]) * stdev[g, j])
            if not (se > 0 and np.isfinite(se)):
                continue
            t = float(coefficients[g, j]) / se
            out["t"][g, j] = t
            if not df_total > 0:
                continue
            p = 2.0 * t_dist.sf(abs(t), df_total)
            out["p_value"][g, j] = p
            out["z_std"][g, j] = np.sign(t) * norm.isf(max(p, 1e-300) / 2.0)
            # the log-odds use the gene's residual degrees of freedom, not the column's
            df_lods = min(df_resid[g] + result.df_prior, pooled)
            r = (stdev[g, j] ** 2 + result.var_prior[j]) / stdev[g, j] ** 2
            if result.df_prior > 1e6:
                kernel = t**2 * (1 - 1 / r) / 2
            else:
                kernel = (1 + df_lods) / 2 * np.log((t**2 + df_lods) / (t**2 / r + df_lods))
            out["lods"][g, j] = np.log(proportion / (1 - proportion)) - np.log(r) / 2 + kernel
    return out


def test_ebayes_makes_its_statistics_through_the_routine(monkeypatch):
    import importlib

    module = importlib.import_module("dreampy.ebayes")
    real = module.t_statistic_and_p_value
    calls = []

    def recording(estimate, stdev_unscaled, variance, df):
        calls.append((np.shape(estimate), np.shape(df)))
        return real(estimate, stdev_unscaled, variance, df)

    monkeypatch.setattr(module, "t_statistic_and_p_value", recording)
    result = module.eBayes(**_ebayes_inputs())
    assert calls == [((N_GENES, N_COLUMNS), (N_GENES, N_COLUMNS))]
    assert np.isfinite(result.t).all()


@pytest.mark.parametrize("quantity", ["t", "p_value", "z_std", "lods"])
@pytest.mark.parametrize("per_column_df", [True, False], ids=["a df for each column", "one df"])
def test_ebayes_statistics_are_the_formulas_element_by_element(per_column_df, quantity):
    inputs = _ebayes_inputs(per_column_df)
    result = eBayes(**inputs)
    expected = _ebayes_one_by_one(inputs, result)[quantity]
    np.testing.assert_allclose(getattr(result, quantity), expected, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("quantity", ["t", "p_value", "z_std", "lods"])
def test_ebayes_statistics_with_a_prior_without_limit(quantity):
    # variances that are nearly equal, on the same residual degrees of
    # freedom: the prior has infinite degrees of freedom, and the log-odds
    # take their other form
    inputs = _ebayes_inputs()
    rng = np.random.default_rng(SEED + 2)
    inputs["sigma_sq"] = 1.3 * (1 + 1e-9 * rng.standard_normal(N_GENES))
    inputs["df_resid"] = np.full(N_GENES, 20.0)
    inputs["df_resid_test"] = 20.0 - rng.uniform(0, 3, size=(N_GENES, N_COLUMNS))
    result = eBayes(**inputs)
    assert np.isinf(result.df_prior)
    expected = _ebayes_one_by_one(inputs, result)[quantity]
    np.testing.assert_allclose(getattr(result, quantity), expected, rtol=1e-12, atol=1e-13)


# =============================================================================
# 6. The cases of 2, through eBayes
# =============================================================================


def _ebayes_with_one_bad_entry(case):
    inputs = _ebayes_inputs()
    estimate, stdev = NO_STANDARD_ERROR[case]
    inputs["coefficients"][BAD] = estimate
    inputs["stdev_unscaled"][BAD] = stdev
    return inputs, eBayes(**inputs)


@pytest.mark.parametrize("quantity", ["t", "p_value", "z_std", "lods"])
@pytest.mark.parametrize("case", list(NO_STANDARD_ERROR))
def test_through_ebayes_an_entry_without_a_standard_error_has_no_statistic(case, quantity):
    _inputs_used, result = _ebayes_with_one_bad_entry(case)
    assert np.isnan(getattr(result, quantity)[BAD])


@pytest.mark.parametrize("quantity", ["t", "p_value", "z_std"])
@pytest.mark.parametrize("case", list(NO_STANDARD_ERROR))
def test_through_ebayes_the_other_entries_are_as_they_were(case, quantity):
    # t, p and z_std of an entry depend on nothing of another entry. The
    # log-odds do: the prior variance of a column is estimated from every t
    # of that column, so they are compared in the other columns only, below.
    clean = eBayes(**_ebayes_inputs())
    _inputs_used, result = _ebayes_with_one_bad_entry(case)
    others = np.ones(clean.t.shape, dtype=bool)
    others[BAD] = False
    np.testing.assert_array_equal(
        getattr(result, quantity)[others], getattr(clean, quantity)[others]
    )


@pytest.mark.parametrize("case", list(NO_STANDARD_ERROR))
def test_through_ebayes_the_log_odds_of_the_other_columns_are_as_they_were(case):
    clean = eBayes(**_ebayes_inputs())
    _inputs_used, result = _ebayes_with_one_bad_entry(case)
    other_columns = [j for j in range(N_COLUMNS) if j != BAD[1]]
    np.testing.assert_array_equal(result.lods[:, other_columns], clean.lods[:, other_columns])


@pytest.mark.parametrize("case", list(NO_STANDARD_ERROR))
def test_through_ebayes_the_other_log_odds_of_that_column_are_finite(case):
    _inputs_used, result = _ebayes_with_one_bad_entry(case)
    others = [g for g in range(N_GENES) if g != BAD[0]]
    assert np.isfinite(result.lods[others, BAD[1]]).all()


@pytest.mark.parametrize("field", ["s2_prior", "df_prior", "s2_post"])
@pytest.mark.parametrize("case", list(NO_STANDARD_ERROR))
def test_through_ebayes_the_prior_does_not_depend_on_the_entry(case, field):
    clean = eBayes(**_ebayes_inputs())
    _inputs_used, result = _ebayes_with_one_bad_entry(case)
    np.testing.assert_array_equal(getattr(result, field), getattr(clean, field))


@pytest.mark.parametrize("df", [np.nan, -1e9], ids=["NaN", "a total below zero"])
def test_through_ebayes_a_column_without_degrees_of_freedom_has_a_t_and_no_p(df):
    # the total is the column's own degrees of freedom and the prior's
    inputs = _ebayes_inputs()
    inputs["df_resid_test"][BAD] = df
    result = eBayes(**inputs)
    assert np.isfinite(result.t[BAD])
    assert np.isnan(result.p_value[BAD])
    assert np.isnan(result.z_std[BAD])
