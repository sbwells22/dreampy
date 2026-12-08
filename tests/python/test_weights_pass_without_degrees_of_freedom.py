"""
The weights pass computes no test degrees of freedom.

estimate_weights fits every feature once, without weights, to get a residual
standard deviation and fitted values for the mean-variance trend. It reads no
degrees of freedom from those fits, so it asks for none: no Satterthwaite
calculation, and below 20 samples no Kenward-Roger adjustment.

The rules tested here:

    1. estimate_weights calls fit_genes_parallel with ddf=None, for a formula
       with a random effect and for one without, in both of its modes.
    2. fit_lmm is then told not to compute Satterthwaite degrees of freedom,
       for every feature, at 24 samples and at 16.
    3. At 16 samples, where the default method is Kenward-Roger, the
       Kenward-Roger adjustment is not run.
    4. Each feature's diagnostics from estimate_weights have no count of
       doubtful Hessian eigenvalues, because that Hessian was not computed.
    5. fit_models is not affected: with its default it still computes
       Satterthwaite degrees of freedom at 24 samples and runs Kenward-Roger
       at 16. These two tests also show that the recorders of rules 2 and 3
       record.

fit_genes_parallel, fit_lmm and the Kenward-Roger adjustment are wrapped, not
replaced: each wrapper records and then calls the real function. The wrappers
exist in this process only, so every call here fits with one job.

Not covered here: that the weights are unchanged, which is compared between
runs of the code before and after on the validation data; the time saved.
"""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import dreampy as dp
from dreampy import fitting
from dreampy.preprocessing import estimate_weights

SEED = 11
N_GENES = 12
FORMULA = "~ condition + (1|donor)"
FIXED_FORMULA = "~ condition"

# Donors, two samples each. From 20 samples the default method is
# Satterthwaite; below 20 it is Kenward-Roger.
DONORS_SATTERTHWAITE = 12
DONORS_KENWARD_ROGER = 8

_ABSENT = "not received"


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------


def _metadata(n_donors):
    n_samples = 2 * n_donors
    return pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], n_donors),
            "donor": np.repeat([f"d{i:02d}" for i in range(n_donors)], 2),
            "lib_size": np.full(n_samples, 1e6),
        },
        index=[f"s{i:02d}" for i in range(n_samples)],
    )


def _gene_names():
    return np.array([f"g{i:02d}" for i in range(N_GENES)])


def _expression(n_donors):
    """Log2 counts per million, genes by samples, with a spread of mean expression."""
    rng = np.random.default_rng(SEED)
    donor_effect = np.repeat(rng.normal(0.0, 0.5, size=(N_GENES, n_donors)), 2, axis=1)
    noise = rng.normal(0.0, 0.3, size=(N_GENES, 2 * n_donors))
    return rng.uniform(2.0, 10.0, size=(N_GENES, 1)) + donor_effect + noise


def _anndata(n_donors):
    """Samples by genes, as the pipeline passes it."""
    return AnnData(
        X=_expression(n_donors).T.astype(np.float64).copy(),
        obs=_metadata(n_donors),
        var=pd.DataFrame(index=_gene_names()),
    )


# ---------------------------------------------------------------------------
# The two modes of estimate_weights. Each returns the per-feature diagnostics.
# ---------------------------------------------------------------------------


def _weights_from_arrays(n_donors, formula=FORMULA):
    metadata = _metadata(n_donors)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _weights, info = estimate_weights(
            _expression(n_donors),
            formula,
            metadata,
            metadata["lib_size"].to_numpy(),
            span=0.5,
            n_jobs=1,
            quiet=True,
        )
    return info["gene_diagnostics"]


def _weights_from_anndata(n_donors, formula=FORMULA):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pb = estimate_weights(_anndata(n_donors), formula, span=0.5, n_jobs=1, quiet=True)
    return pb.uns["voom_info"]["gene_diagnostics"]


MODES = [
    pytest.param(_weights_from_arrays, id="arrays"),
    pytest.param(_weights_from_anndata, id="anndata"),
]

SIZES = [
    pytest.param(DONORS_SATTERTHWAITE, id="24_samples"),
    pytest.param(DONORS_KENWARD_ROGER, id="16_samples"),
]


def _fit_models(n_donors):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dp.fit_models(_anndata(n_donors), FORMULA, n_jobs=1, show_progress=False)


# ---------------------------------------------------------------------------
# The recorders
# ---------------------------------------------------------------------------


@pytest.fixture
def ddf_received(monkeypatch):
    """The ddf each call of fit_genes_parallel was given."""
    received = []
    real = fitting.fit_genes_parallel

    def recording(*args, **kwargs):
        received.append(kwargs.get("ddf", _ABSENT))
        return real(*args, **kwargs)

    monkeypatch.setattr(fitting, "fit_genes_parallel", recording)
    return received


@pytest.fixture
def satterthwaite_asked(monkeypatch):
    """For each call of fit_lmm, whether it was told to compute Satterthwaite."""
    asked = []
    real = fitting.fit_lmm
    default = inspect.signature(real).parameters["compute_satterthwaite"].default

    def recording(*args, **kwargs):
        asked.append(kwargs.get("compute_satterthwaite", default))
        return real(*args, **kwargs)

    monkeypatch.setattr(fitting, "fit_lmm", recording)
    return asked


@pytest.fixture
def kenward_roger_calls(monkeypatch):
    """One entry for each call of the Kenward-Roger adjustment."""
    if not fitting.KENWARD_ROGER_AVAILABLE:
        pytest.skip("the Kenward-Roger module is not available")
    calls = []
    real = fitting.compute_kr_adjustment

    def recording(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(fitting, "compute_kr_adjustment", recording)
    return calls


# ---------------------------------------------------------------------------
# 1. estimate_weights asks for no degrees of freedom
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_donors", SIZES)
@pytest.mark.parametrize("estimate", MODES)
def test_estimate_weights_asks_for_no_degrees_of_freedom(estimate, n_donors, ddf_received):
    estimate(n_donors)

    assert ddf_received == [None]


@pytest.mark.parametrize("estimate", MODES)
def test_estimate_weights_asks_for_none_under_a_fixed_effects_formula(estimate, ddf_received):
    estimate(DONORS_SATTERTHWAITE, FIXED_FORMULA)

    assert ddf_received == [None]


# ---------------------------------------------------------------------------
# 2. No Satterthwaite calculation in the weights pass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_donors", SIZES)
@pytest.mark.parametrize("estimate", MODES)
def test_no_feature_gets_a_satterthwaite_calculation(estimate, n_donors, satterthwaite_asked):
    estimate(n_donors)

    assert len(satterthwaite_asked) == N_GENES
    assert not any(satterthwaite_asked)


# ---------------------------------------------------------------------------
# 3. No Kenward-Roger adjustment in the weights pass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("estimate", MODES)
def test_kenward_roger_is_not_run_below_twenty_samples(estimate, kenward_roger_calls):
    estimate(DONORS_KENWARD_ROGER)

    assert kenward_roger_calls == []


# ---------------------------------------------------------------------------
# 4. The diagnostics have no Hessian counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_donors", SIZES)
@pytest.mark.parametrize("estimate", MODES)
def test_diagnostics_have_no_count_of_negative_eigenvalues(estimate, n_donors):
    diagnostics = estimate(n_donors)

    assert len(diagnostics) == N_GENES
    assert [record.hessian_negative for record in diagnostics] == [None] * N_GENES


@pytest.mark.parametrize("n_donors", SIZES)
@pytest.mark.parametrize("estimate", MODES)
def test_diagnostics_have_no_count_of_eigenvalues_near_zero(estimate, n_donors):
    diagnostics = estimate(n_donors)

    assert len(diagnostics) == N_GENES
    assert [record.hessian_near_zero for record in diagnostics] == [None] * N_GENES


# ---------------------------------------------------------------------------
# 5. fit_models is not affected
# ---------------------------------------------------------------------------


def test_fit_models_still_computes_satterthwaite(satterthwaite_asked):
    fit = _fit_models(DONORS_SATTERTHWAITE)

    assert satterthwaite_asked == [True] * N_GENES
    assert fit.ddf_method == "Satterthwaite"


def test_fit_models_still_runs_kenward_roger_below_twenty_samples(kenward_roger_calls):
    fit = _fit_models(DONORS_KENWARD_ROGER)

    assert len(kenward_roger_calls) == N_GENES
    assert fit.ddf_method == "Kenward-Roger"
