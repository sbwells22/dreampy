"""
A mixed-model fit with fewer than one residual degree of freedom gets no test
degrees of freedom computed.

Such a fit has the status LOW_DF in fit_models, and every statistic of it is
NaN there, its test degrees of freedom included. Computing them first is time
spent on a number that is thrown away: in an assay where a fifth of the fits
collapse, that is a fifth of the Satterthwaite or Kenward-Roger calculations.

The rules tested here:

    1. fit_lmm takes a private keyword, _skip_test_df_below_one_rdf, off by
       default. With it on, a fit below one residual degree of freedom, by
       the rule and the tolerance of LOW_DF, gets no Satterthwaite degrees of
       freedom and none of the four counts of that calculation. Every other
       fit gets them, the same numbers to the last bit as with the keyword
       off. Without the keyword, fit_lmm behaves as before.
    2. fit_gene passes the keyword. Under every ddf, a fit below one residual
       degree of freedom calls neither the Satterthwaite nor the Kenward-Roger
       calculation, nor the Kenward-Roger fall-back. Its result has low_df
       True, df_test None and ddf_method None, and keeps the numbers the
       fitter produced: masking them is the job of the fit object.
    3. A fit that did not converge is not marked low_df, whatever its
       residual degrees of freedom: it is a failed fit.
    4. fit_genes_parallel gives the same result, with one worker and with two.
    5. In fit_models the feature's status and statistics are as before; its
       four counts in fit.diagnostics are None.

Two ways of putting a fit below the line. A design of six samples in which a
donor effect and a batch effect can reproduce any response, so the fit
collapses for real, with no stand-in. And a stand-in for compute_rdf, which
fit_lmm calls before the Satterthwaite calculation, to put an ordinary fit at
a chosen number of residual degrees of freedom, either side of the tolerance.
Stand-ins exist in this process only, so those fits use one job.

Not covered here: the time saved, which is measured on the validation data.
"""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy import fitting

SEED = 11
KEYWORD = "_skip_test_df_below_one_rdf"
COUNTS = ("hessian_negative", "hessian_near_zero", "df_not_computed", "df_at_lower_limit")
DDF_ALL = ["Satterthwaite", "Kenward-Roger", "adaptive", None]
DDF_COMPUTED = ["Satterthwaite", "Kenward-Roger", "adaptive"]


def _quietly(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


# =============================================================================
# The data
# =============================================================================


def _six_samples():
    """
    Five donors, one of them sampled twice, and two batches. The donor and
    batch indicators together span all six samples, so the two random effects
    can reproduce any response.
    """
    return pd.DataFrame(
        {
            "donor": ["d1", "d1", "d2", "d3", "d4", "d5"],
            "batch": ["b1", "b2", "b1", "b1", "b2", "b2"],
        },
        index=[f"s{i}" for i in range(6)],
    )


def _collapsing():
    """The design of six samples and one response that collapses on it."""
    design = _quietly(dp.build_design, "~ (1|donor) + (1|batch)", _six_samples())
    donor = np.array([3.0, 3.0, -2.0, 1.0, -3.5, 2.5])
    batch = np.array([2.0, -2.0, 2.0, 2.0, -2.0, -2.0])
    return design, 6.0 + donor + batch


def _twelve_samples():
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], 6),
            "donor": np.repeat([f"d{i}" for i in range(6)], 2),
        },
        index=[f"s{i:02d}" for i in range(12)],
    )


def _ordinary():
    """Six donors of two samples, a condition, and a response with a donor effect."""
    design = _quietly(dp.build_design, "~ condition + (1|donor)", _twelve_samples())
    rng = np.random.default_rng(SEED)
    y = 5.0 + np.repeat(rng.normal(0.0, 0.5, size=6), 2) + rng.normal(0.0, 0.3, size=12)
    return design, y


def _matrices(design):
    return (
        np.array(design.X),
        np.array(design.Z),
        list(design.block_sizes),
        list(design.grouping_names),
    )


# =============================================================================
# The calls, and the stand-ins
# =============================================================================


def _fit_lmm(design, y, **settings):
    X, Z, block_sizes, names = _matrices(design)
    return _quietly(
        fitting.fit_lmm,
        y,
        X,
        Z,
        block_sizes,
        re_names=names,
        compute_satterthwaite=True,
        **settings,
    )


def _fit_gene(design, y, ddf, **settings):
    X, Z, block_sizes, names = _matrices(design)
    return _quietly(fitting.fit_gene, y, X, Z, block_sizes, re_names=names, ddf=ddf, **settings)


def _set_residual_df(patch, value):
    """Every fit in this process reports the chosen residual degrees of freedom."""
    patch.setattr(fitting, "compute_rdf", lambda **kwargs: float(value))


class _Calls:
    """How many times each degrees-of-freedom calculation was called."""

    NAMES = (
        "_satterthwaite_df_and_hessian_counts",
        "_satterthwaite_after_the_fit",
        "compute_vcov_beta_from_fit",
        "compute_kr_adjustment",
    )

    def __init__(self, patch):
        self.count = dict.fromkeys(self.NAMES, 0)
        for name in self.NAMES:
            patch.setattr(fitting, name, self._counting(name, getattr(fitting, name)))

    def _counting(self, name, real):
        def counted(*args, **kwargs):
            self.count[name] += 1
            return real(*args, **kwargs)

        return counted


BELOW_ONE = [
    pytest.param(0.0, id="zero"),
    pytest.param(0.2, id="a_fifth"),
    pytest.param(1.0 - 1e-5, id="outside_the_tolerance"),
]

AT_LEAST_ONE = [
    pytest.param(1.0 - 5e-7, id="inside_the_tolerance"),
    pytest.param(1.0, id="exactly_one"),
    pytest.param(1.00000007, id="one_as_computed"),
    pytest.param(3.5, id="ordinary"),
]


# =============================================================================
# 0. The fixtures are what they claim to be
# =============================================================================


def test_the_collapsing_fit_converges_below_one_residual_degree_of_freedom():
    design, y = _collapsing()
    result = _fit_lmm(design, y)

    assert result.converged
    assert np.isfinite(result.sigma_e) and result.sigma_e > 0
    assert result.df_resid < 1.0 - 1e-6


def test_the_ordinary_fit_converges_with_residual_degrees_of_freedom_to_spare():
    design, y = _ordinary()
    result = _fit_lmm(design, y)

    assert result.converged
    assert result.df_resid > 2.0
    assert np.all(result.theta > 0)


# =============================================================================
# 1. fit_lmm and its keyword
# =============================================================================


def test_without_the_keyword_a_collapsed_fit_still_gets_satterthwaite_df():
    """As before: fit_lmm called directly does what it did."""
    design, y = _collapsing()
    result = _fit_lmm(design, y)

    assert result.df_satterthwaite is not None


def test_the_keyword_is_off_by_default():
    design, y = _collapsing()
    default = _fit_lmm(design, y)
    off = _fit_lmm(design, y, **{KEYWORD: False})

    np.testing.assert_array_equal(off.df_satterthwaite, default.df_satterthwaite)


def test_with_the_keyword_a_collapsed_fit_has_no_satterthwaite_df():
    design, y = _collapsing()
    result = _fit_lmm(design, y, **{KEYWORD: True})

    assert result.df_satterthwaite is None


def test_with_the_keyword_a_collapsed_fit_does_not_call_the_calculation(monkeypatch):
    design, y = _collapsing()
    calls = _Calls(monkeypatch)
    _fit_lmm(design, y, **{KEYWORD: True})

    assert calls.count["_satterthwaite_df_and_hessian_counts"] == 0


@pytest.mark.parametrize("count", COUNTS)
def test_with_the_keyword_a_collapsed_fit_has_none_of_the_four_counts(count):
    design, y = _collapsing()
    result = _fit_lmm(design, y, **{KEYWORD: True})

    assert getattr(result.diagnostics, count) is None


@pytest.mark.parametrize("field", ["beta", "sigma_e", "theta", "df_resid", "stdev_unscaled"])
def test_the_keyword_changes_nothing_else_of_a_collapsed_fit(field):
    design, y = _collapsing()
    off = _fit_lmm(design, y)
    on = _fit_lmm(design, y, **{KEYWORD: True})

    np.testing.assert_array_equal(getattr(on, field), getattr(off, field))


@pytest.mark.parametrize("value", BELOW_ONE)
def test_below_the_line_the_keyword_skips_the_calculation(monkeypatch, value):
    design, y = _ordinary()
    _set_residual_df(monkeypatch, value)
    result = _fit_lmm(design, y, **{KEYWORD: True})

    assert result.df_satterthwaite is None


@pytest.mark.parametrize("value", AT_LEAST_ONE)
def test_at_or_above_the_line_the_keyword_computes_the_same_df(monkeypatch, value):
    design, y = _ordinary()
    _set_residual_df(monkeypatch, value)
    off = _fit_lmm(design, y)
    on = _fit_lmm(design, y, **{KEYWORD: True})

    assert on.df_satterthwaite is not None
    np.testing.assert_array_equal(on.df_satterthwaite, off.df_satterthwaite)


@pytest.mark.parametrize("count", COUNTS)
def test_an_ordinary_fit_has_the_same_four_counts_with_the_keyword(count):
    design, y = _ordinary()
    off = _fit_lmm(design, y)
    on = _fit_lmm(design, y, **{KEYWORD: True})

    assert getattr(on.diagnostics, count) is not None
    assert getattr(on.diagnostics, count) == getattr(off.diagnostics, count)


@pytest.mark.parametrize("field", ["beta", "sigma_e", "theta", "df_resid", "stdev_unscaled"])
def test_the_keyword_changes_nothing_of_an_ordinary_fit(field):
    design, y = _ordinary()
    off = _fit_lmm(design, y)
    on = _fit_lmm(design, y, **{KEYWORD: True})

    np.testing.assert_array_equal(getattr(on, field), getattr(off, field))


def test_an_ordinary_fit_with_the_keyword_calls_the_calculation_once(monkeypatch):
    design, y = _ordinary()
    calls = _Calls(monkeypatch)
    _fit_lmm(design, y, **{KEYWORD: True})

    assert calls.count["_satterthwaite_df_and_hessian_counts"] == 1


# =============================================================================
# 2. fit_gene
# =============================================================================


@pytest.mark.parametrize("ddf", DDF_ALL)
def test_a_collapsed_fit_from_fit_gene_has_low_df(ddf):
    design, y = _collapsing()
    result = _fit_gene(design, y, ddf)

    assert result.low_df is True


@pytest.mark.parametrize("ddf", DDF_COMPUTED)
def test_a_collapsed_fit_from_fit_gene_has_no_test_df(ddf):
    design, y = _collapsing()
    result = _fit_gene(design, y, ddf)

    assert result.df_test is None


@pytest.mark.parametrize("ddf", DDF_COMPUTED)
def test_a_collapsed_fit_from_fit_gene_has_no_ddf_method(ddf):
    design, y = _collapsing()
    result = _fit_gene(design, y, ddf)

    assert result.ddf_method is None


@pytest.mark.parametrize("ddf", DDF_ALL)
@pytest.mark.parametrize("name", _Calls.NAMES)
def test_a_collapsed_fit_from_fit_gene_calls_no_df_calculation(monkeypatch, ddf, name):
    design, y = _collapsing()
    calls = _Calls(monkeypatch)
    _fit_gene(design, y, ddf)

    assert calls.count[name] == 0


@pytest.mark.parametrize("ddf", DDF_ALL)
@pytest.mark.parametrize("count", COUNTS)
def test_a_collapsed_fit_from_fit_gene_has_none_of_the_four_counts(ddf, count):
    design, y = _collapsing()
    result = _fit_gene(design, y, ddf)

    assert getattr(result.diagnostics, count) is None


@pytest.mark.parametrize(
    ("field", "of_lmm"),
    [
        pytest.param("coefficients", "beta", id="coefficients"),
        pytest.param("stdev_unscaled", "stdev_unscaled", id="stdev_unscaled"),
        pytest.param("sigma", "sigma_e", id="sigma"),
        pytest.param("df_resid", "df_resid", id="df_resid"),
    ],
)
def test_a_collapsed_fit_from_fit_gene_keeps_the_numbers_of_the_fit(field, of_lmm):
    """Under Satterthwaite nothing is adjusted, so the numbers are fit_lmm's."""
    design, y = _collapsing()
    result = _fit_gene(design, y, "Satterthwaite")
    reference = _fit_lmm(design, y)

    np.testing.assert_array_equal(getattr(result, field), getattr(reference, of_lmm))


def test_a_collapsed_fit_from_fit_gene_keeps_its_theta():
    design, y = _collapsing()
    result = _fit_gene(design, y, "Satterthwaite")
    reference = _fit_lmm(design, y)

    np.testing.assert_array_equal(np.array(list(result.theta.values())), reference.theta)


@pytest.mark.parametrize("ddf", DDF_COMPUTED)
def test_with_contrasts_a_collapsed_fit_has_low_df_and_no_test_df(ddf):
    design, y = _collapsing()
    result = _fit_gene(design, y, ddf, contrasts=np.array([[2.0]]))

    assert result.low_df is True
    assert result.df_test is None


@pytest.mark.parametrize("ddf", DDF_COMPUTED)
def test_with_contrasts_a_collapsed_fit_keeps_an_entry_for_each_contrast(ddf):
    design, y = _collapsing()
    result = _fit_gene(design, y, ddf, contrasts=np.array([[2.0]]))

    assert len(result.coefficients) == 2


@pytest.mark.parametrize("value", BELOW_ONE)
def test_below_the_line_fit_gene_marks_the_fit(monkeypatch, value):
    design, y = _ordinary()
    _set_residual_df(monkeypatch, value)
    result = _fit_gene(design, y, "Satterthwaite")

    assert result.low_df is True
    assert result.df_test is None


@pytest.mark.parametrize("value", AT_LEAST_ONE)
def test_at_or_above_the_line_fit_gene_does_not(monkeypatch, value):
    design, y = _ordinary()
    _set_residual_df(monkeypatch, value)
    result = _fit_gene(design, y, "Satterthwaite")

    assert result.low_df is False
    assert result.df_test is not None
    assert result.ddf_method == "Satterthwaite"


@pytest.mark.parametrize("ddf", DDF_COMPUTED)
def test_an_ordinary_fit_from_fit_gene_has_test_df(ddf):
    design, y = _ordinary()
    result = _fit_gene(design, y, ddf)

    assert result.low_df is False
    assert result.df_test is not None


def test_an_ordinary_fit_under_satterthwaite_has_the_df_of_fit_lmm():
    """The weights are ones, so fit_gene's rescaling leaves them as they are."""
    design, y = _ordinary()
    result = _fit_gene(design, y, "Satterthwaite")
    reference = _fit_lmm(design, y)

    np.testing.assert_array_equal(result.df_test, reference.df_satterthwaite)


def test_a_fit_that_did_not_converge_is_not_marked_low_df(monkeypatch):
    """It is a failed fit, whatever its residual degrees of freedom."""
    design, y = _ordinary()
    real = fitting.fit_lmm

    def not_converging(*args, **kwargs):
        return dataclasses.replace(real(*args, **kwargs), converged=False, df_resid=0.2)

    monkeypatch.setattr(fitting, "fit_lmm", not_converging)
    result = _fit_gene(design, y, "Satterthwaite")

    assert result.low_df is False
    assert result.df_test is None


def test_the_keyword_cannot_be_passed_to_fit_gene():
    """fit_gene sets it itself."""
    design, y = _collapsing()
    X, Z, block_sizes, names = _matrices(design)

    with pytest.raises(TypeError, match=KEYWORD):
        fitting.fit_gene(y, X, Z, block_sizes, re_names=names, **{KEYWORD: False})


# =============================================================================
# 3. fit_genes_parallel
# =============================================================================


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_fit_genes_parallel_marks_a_collapsed_fit(n_jobs):
    design, y = _collapsing()
    X, Z, block_sizes, names = _matrices(design)
    results = _quietly(
        dp.fit_genes_parallel,
        np.vstack([y, y]),
        X,
        Z,
        block_sizes,
        re_names=names,
        ddf="Satterthwaite",
        n_jobs=n_jobs,
    )

    assert [result.low_df for result in results] == [True, True]
    assert [result.df_test for result in results] == [None, None]


# =============================================================================
# 4. fit_models
# =============================================================================


def _fit_models_collapsing(ddf):
    _, y = _collapsing()
    return _quietly(
        dp.fit_models,
        y[None, :],
        "~ (1|donor) + (1|batch)",
        _six_samples(),
        gene_names=np.array(["g0"]),
        ddf=ddf,
        n_jobs=1,
    )


@pytest.mark.parametrize("ddf", DDF_ALL)
def test_in_fit_models_the_feature_still_has_the_status_low_df(ddf):
    fit = _fit_models_collapsing(ddf)

    assert dp.FitStatus(int(np.asarray(fit.fit_status)[0])) == dp.FitStatus.LOW_DF


@pytest.mark.parametrize("ddf", DDF_ALL)
def test_in_fit_models_its_statistics_are_still_nan(ddf):
    fit = _fit_models_collapsing(ddf)

    assert np.all(np.isnan(np.asarray(fit.coefficients)[0]))
    assert np.all(np.isnan(np.asarray(fit.df_resid_test)[0]))


@pytest.mark.parametrize("ddf", DDF_ALL)
@pytest.mark.parametrize("count", COUNTS)
def test_in_fit_models_its_four_counts_are_none(ddf, count):
    fit = _fit_models_collapsing(ddf)

    assert getattr(fit.diagnostics["g0"], count) is None
