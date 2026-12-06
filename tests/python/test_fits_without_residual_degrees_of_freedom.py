"""
A mixed-model fit with fewer than one residual degree of freedom is not reported.

When the random effects of a model can reproduce a feature's values exactly,
the fit can collapse: the residual variance goes towards nothing, the variance
parameters grow without limit, and the residual degrees of freedom go to zero.
dreampy 0.1.2 reported such a fit as a success. Its ordinary standard error
looks like any other. After empirical Bayes it does not: with no residual
degrees of freedom the posterior variance is the prior, and that is multiplied
by an unscaled standard deviation that only made sense beside a residual
variance near zero. In the Perez 2022 plasmablast assay, 11 samples with two
random effects, about a fifth of the fits collapse this way.

dreamlet keeps only the genes with rdf >= 1, after the fit and before
empirical Bayes. dreampy keeps every feature's row, so it marks the fit, with
a status of its own, LOW_DF. The fit ran and nothing went wrong in it; the
model has no residual degrees of freedom for that feature. FAILED stays for a
fit that could not be made. In an assay like that one a fifth of the
features are LOW_DF, and counting them as failures would hide a real one.

The rules tested here:

    1. A mixed-model fit whose residual degrees of freedom are below 1 by more
       than 1e-6 has the status LOW_DF in fit_models, with a message that
       says why. The tolerance is there because a fit that sits exactly at 1
       is computed as 1.00000007 or so, and could as easily come out a little
       under.
    2. A LOW_DF feature is treated as a failed one everywhere but in its
       status: every fitted statistic is NaN, failed_genes() lists it, the
       other features are fitted as if it were not there, and it takes no
       part in empirical Bayes.
    3. A feature that could not be fitted keeps the status FAILED, in the same
       fit. The printed summary of the fit gives the two counts apart.
    4. estimate_weights is not changed by this rule: a first fit that
       collapses stays in the mean-variance trend and the feature gets its
       weights, as in variancePartition.
    5. A fixed-effects fit never gets this status. It has n - p residual
       degrees of freedom, and a design with none is refused before fitting.

Most tests replace the residual degrees of freedom of a real fit by a chosen
value, with a stand-in that exists in this process only, so fits use one job.
The last tests fit a design of six samples in which a donor effect and a batch
effect can reproduce any response. There the criterion falls all the way from
no variance to unlimited variance, checked on a grid when this was written,
and the residual degrees of freedom are below 1 from a variance ratio of about
1.5 on.

Not covered here: worker processes; which message a fit gets when its residual
variance is also at the level of rounding.
"""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import dreampy as dp
from dreampy import fitting
from dreampy.de_types import FitStatus
from dreampy.ebayes import ebayes

SEED = 11
N_GENES = 8
N_DONORS = 6
N_SAMPLES = 2 * N_DONORS

MIXED = "~ condition + (1|donor)"
COLLAPSED = 3
MESSAGE = "fewer than one residual degree of freedom"

RTOL = 1e-10


# =============================================================================
# The data
# =============================================================================


def _metadata():
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], N_DONORS),
            "donor": np.repeat([f"d{i}" for i in range(N_DONORS)], 2),
            "lib_size": np.full(N_SAMPLES, 1e6),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )


def _names(n_genes=N_GENES):
    return np.array([f"g{i:02d}" for i in range(n_genes)])


def _expression():
    """Log2 counts per million, genes by samples, with a donor effect and a spread of means."""
    rng = np.random.default_rng(SEED)
    donor_effect = np.repeat(rng.normal(0.0, 0.5, size=(N_GENES, N_DONORS)), 2, axis=1)
    noise = rng.normal(0.0, 0.3, size=(N_GENES, N_SAMPLES))
    return rng.uniform(2.0, 10.0, size=(N_GENES, 1)) + donor_effect + noise


def _anndata(Y):
    """Samples by genes, as the pipeline passes it."""
    return AnnData(
        X=np.asarray(Y, dtype=np.float64).T.copy(),
        obs=_metadata(),
        var=pd.DataFrame(index=_names(np.shape(Y)[0])),
    )


# =============================================================================
# The stand-in, and the calls
# =============================================================================


def _set_residual_df(patch, Y, gene, value):
    """Let the real fit run, then report the chosen residual degrees of freedom for one row of Y."""
    real = fitting.fit_lmm
    row = np.array(Y[gene], dtype=float)

    def reporting(*args, **kwargs):
        result = real(*args, **kwargs)
        if np.array_equal(kwargs["y"], row):
            result = dataclasses.replace(result, df_resid=float(value))
        return result

    patch.setattr(fitting, "fit_lmm", reporting)


def _fit_array(Y, formula=MIXED):
    return dp.fit_models(
        Y,
        formula,
        _metadata(),
        gene_names=_names(np.shape(Y)[0]),
        ddf=None,
        n_jobs=1,
        show_progress=False,
    )


def _fit_anndata(Y, formula=MIXED):
    return dp.fit_models(_anndata(Y), formula, ddf=None, n_jobs=1, show_progress=False)


FITS = [pytest.param(_fit_array, id="array"), pytest.param(_fit_anndata, id="anndata")]


def _quietly(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _status(fit, gene):
    return FitStatus(int(np.asarray(fit.fit_status)[gene]))


def _is_low_df(fit, gene):
    return _status(fit, gene) == FitStatus.LOW_DF


def _is_reported(fit, gene):
    """The fit has a result: a success, or a fit with a variance component at zero."""
    return _status(fit, gene) in (FitStatus.SUCCESS, FitStatus.BOUNDARY)


# =============================================================================
# 1. The rule
# =============================================================================

BELOW_ONE = [
    pytest.param(0.0, id="zero"),
    pytest.param(1.6e-5, id="collapsed"),
    pytest.param(0.2, id="a_fifth"),
    pytest.param(0.999, id="just_under"),
    pytest.param(1.0 - 1e-5, id="outside_the_tolerance"),
]

AT_LEAST_ONE = [
    pytest.param(1.0 - 5e-7, id="inside_the_tolerance"),
    pytest.param(1.0, id="exactly_one"),
    pytest.param(1.00000007, id="one_as_computed"),
    pytest.param(3.5, id="ordinary"),
]


@pytest.mark.parametrize("fit_models", FITS)
@pytest.mark.parametrize("value", BELOW_ONE)
def test_a_fit_below_one_residual_degree_of_freedom_has_the_status_low_df(
    monkeypatch, fit_models, value
):
    """0.1.2 reported it as a success."""
    Y = _expression()
    _set_residual_df(monkeypatch, Y, COLLAPSED, value)

    fit = _quietly(fit_models, Y)

    assert _status(fit, COLLAPSED) == FitStatus.LOW_DF
    assert MESSAGE in fit.fit_messages[_names()[COLLAPSED]]
    assert [gene for gene in range(N_GENES) if not _is_reported(fit, gene)] == [COLLAPSED]


@pytest.mark.parametrize("fit_models", FITS)
@pytest.mark.parametrize("value", AT_LEAST_ONE)
def test_a_fit_with_one_residual_degree_of_freedom_or_more_is_kept(monkeypatch, fit_models, value):
    Y = _expression()
    _set_residual_df(monkeypatch, Y, COLLAPSED, value)

    fit = _quietly(fit_models, Y)

    assert _is_reported(fit, COLLAPSED)
    assert np.all(np.isfinite(np.asarray(fit.coefficients)[COLLAPSED]))
    assert np.asarray(fit.df_resid_eb)[COLLAPSED] == pytest.approx(value, rel=1e-12)


def test_every_fitted_statistic_of_a_low_df_feature_is_nan_and_it_is_listed_as_failed(monkeypatch):
    Y = _expression()
    _set_residual_df(monkeypatch, Y, COLLAPSED, 0.2)

    fit = _quietly(_fit_array, Y)

    assert np.all(np.isnan(np.asarray(fit.coefficients)[COLLAPSED]))
    assert np.all(np.isnan(np.asarray(fit.stdev_unscaled)[COLLAPSED]))
    assert np.isnan(np.asarray(fit.sigma)[COLLAPSED])
    assert _names()[COLLAPSED] in list(fit.failed_genes())
    assert _names()[COLLAPSED] not in list(fit.successful_genes())


# =============================================================================
# 2. The other features, and empirical Bayes
# =============================================================================


def test_the_other_features_are_fitted_as_if_it_were_not_there(monkeypatch):
    Y = _expression()
    others = [gene for gene in range(N_GENES) if gene != COLLAPSED]
    reference = _quietly(_fit_array, Y[others])

    _set_residual_df(monkeypatch, Y, COLLAPSED, 0.2)
    fit = _quietly(_fit_array, Y)

    np.testing.assert_allclose(
        np.asarray(fit.coefficients)[others], reference.coefficients, rtol=RTOL
    )
    np.testing.assert_allclose(np.asarray(fit.sigma)[others], reference.sigma, rtol=RTOL)
    np.testing.assert_allclose(
        np.asarray(fit.df_resid_eb)[others], reference.df_resid_eb, rtol=RTOL
    )


def test_such_a_feature_takes_no_part_in_empirical_bayes(monkeypatch):
    """
    0.1.2 gave it the prior as its posterior variance, and left it in the
    estimate of the prior with its near-zero residual variance.
    """
    Y = _expression()
    others = [gene for gene in range(N_GENES) if gene != COLLAPSED]
    reference = _quietly(ebayes, _quietly(_fit_array, Y[others]))

    _set_residual_df(monkeypatch, Y, COLLAPSED, 0.2)
    moderated = _quietly(ebayes, _quietly(_fit_array, Y))

    assert moderated.s2_prior == pytest.approx(reference.s2_prior, rel=1e-10)
    assert moderated.df_prior == pytest.approx(reference.df_prior, rel=1e-10)


# =============================================================================
# 3. LOW_DF beside FAILED
# =============================================================================

NO_WEIGHTS = 6


def _fit_with_one_of_each(monkeypatch):
    """Gene 3 collapses; gene 6 has no weights and cannot be fitted at all."""
    Y = _expression()
    weights = np.ones((N_GENES, N_SAMPLES))
    weights[NO_WEIGHTS, :] = np.nan
    _set_residual_df(monkeypatch, Y, COLLAPSED, 0.2)
    return _quietly(
        dp.fit_models,
        Y,
        MIXED,
        _metadata(),
        weights=weights,
        gene_names=_names(),
        ddf=None,
        n_jobs=1,
        show_progress=False,
    )


def test_a_feature_that_could_not_be_fitted_keeps_the_status_failed(monkeypatch):
    fit = _fit_with_one_of_each(monkeypatch)

    assert _status(fit, COLLAPSED) == FitStatus.LOW_DF
    assert _status(fit, NO_WEIGHTS) == FitStatus.FAILED
    assert MESSAGE not in fit.fit_messages[_names()[NO_WEIGHTS]]


def test_failed_genes_lists_both_and_successful_genes_neither(monkeypatch):
    fit = _fit_with_one_of_each(monkeypatch)
    both = {_names()[COLLAPSED], _names()[NO_WEIGHTS]}

    assert set(fit.failed_genes()) == both
    assert both.isdisjoint(set(fit.successful_genes()))
    assert len(fit.failed_genes()) + len(fit.successful_genes()) == N_GENES


def test_the_summary_of_the_fit_gives_the_two_counts_apart(monkeypatch):
    summary = _fit_with_one_of_each(monkeypatch).summary()

    assert "1 failed" in summary
    assert "1 low df" in summary


def test_the_summary_does_not_mention_low_df_when_there_is_none():
    """Anchor: the line reads as it did."""
    summary = _quietly(_fit_array, _expression()).summary()

    assert "low df" not in summary
    assert "0 failed" in summary


def test_a_feature_without_weights_that_would_also_collapse_is_failed(monkeypatch):
    """It is never fitted, so there is no fit to call LOW_DF."""
    Y = _expression()
    weights = np.ones((N_GENES, N_SAMPLES))
    weights[COLLAPSED, :] = np.nan
    _set_residual_df(monkeypatch, Y, COLLAPSED, 0.2)

    fit = _quietly(
        dp.fit_models,
        Y,
        MIXED,
        _metadata(),
        weights=weights,
        gene_names=_names(),
        ddf=None,
        n_jobs=1,
        show_progress=False,
    )

    assert _status(fit, COLLAPSED) == FitStatus.FAILED


# =============================================================================
# 4. estimate_weights is not changed by the rule
# =============================================================================


def _weights(Y):
    weights, _info = dp.estimate_weights(
        Y, MIXED, _metadata(), np.full(N_SAMPLES, 1e6), span=0.5, n_jobs=1, quiet=True
    )
    return weights


def test_a_first_fit_that_collapses_keeps_its_weights(monkeypatch):
    """Anchor: as in 0.1.2 and in variancePartition, which keeps such a gene in the trend."""
    Y = _expression()
    reference = _quietly(_weights, Y)

    _set_residual_df(monkeypatch, Y, COLLAPSED, 0.2)
    weights = _quietly(_weights, Y)

    assert np.all(np.isfinite(weights[COLLAPSED]))
    np.testing.assert_allclose(weights, reference, rtol=RTOL)


# =============================================================================
# 5. A fixed-effects fit
# =============================================================================


def test_a_fixed_effects_fit_with_exactly_one_residual_degree_of_freedom_is_kept():
    """Anchor. Three samples and two coefficients."""
    metadata = pd.DataFrame({"dose": [0.0, 1.0, 2.0]}, index=["s0", "s1", "s2"])
    rng = np.random.default_rng(SEED)
    Y = 5.0 + rng.normal(0.0, 1.0, size=(4, 3))

    fit = _quietly(dp.fit_models, Y, "~ dose", metadata, n_jobs=1, show_progress=False)

    assert all(_is_reported(fit, gene) for gene in range(4))
    np.testing.assert_allclose(np.asarray(fit.df_resid_eb), 1.0)


# =============================================================================
# 6. A design in which the random effects can reproduce any response
# =============================================================================

REPRODUCING = "~ (1|donor) + (1|batch)"


def _six_samples():
    """
    Five donors, one of them sampled twice, and two batches. The donor and
    batch indicators together span all six samples, so the two random effects
    can reproduce any response, and the residual degrees of freedom go to zero
    as the variance parameters grow.
    """
    return pd.DataFrame(
        {
            "donor": ["d1", "d1", "d2", "d3", "d4", "d5"],
            "batch": ["b1", "b2", "b1", "b1", "b2", "b2"],
        },
        index=[f"s{i}" for i in range(6)],
    )


def _response_of_donor_and_batch():
    """One gene: a donor effect plus a batch effect and nothing else."""
    donor = np.array([3.0, 3.0, -2.0, 1.0, -3.5, 2.5])
    batch = np.array([2.0, -2.0, 2.0, 2.0, -2.0, -2.0])
    return (6.0 + donor + batch)[None, :]


def _fit_six_samples(**settings):
    return dp.fit_models(
        _response_of_donor_and_batch(),
        REPRODUCING,
        _six_samples(),
        gene_names=np.array(["g0"]),
        ddf=None,
        n_jobs=1,
        show_progress=False,
        **settings,
    )


def test_a_fit_that_collapses_on_real_matrices_has_the_status_low_df():
    """
    No stand-in. 0.1.2 reports a success, with a residual standard deviation
    a hundredth of the size of the effects.
    """
    fit = _quietly(_fit_six_samples)

    assert _is_low_df(fit, 0)
    assert MESSAGE in fit.fit_messages["g0"]
    assert np.all(np.isnan(np.asarray(fit.coefficients)[0]))


def test_it_has_that_status_with_an_upper_bound_on_theta_as_well():
    """The bound of 0.1.2 stops the variance parameters; the fit has collapsed all the same."""
    fit = _quietly(_fit_six_samples, theta_upper=100.0)

    assert _is_low_df(fit, 0)
    assert MESSAGE in fit.fit_messages["g0"]
