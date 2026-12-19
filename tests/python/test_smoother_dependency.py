"""
The automatic span of the mean-variance trend needs scikit-misc, and nothing
takes its place.

estimate_weights() smooths the trend with span="auto" by default, which
chooses the span as dreamlet does and needs the loess of scikit-misc.

    1. Without scikit-misc, lowess_smooth(span="auto") raises ImportError.
       No other span is used in its place and no warning stands in for the
       error. The message names the package and says that a number can be
       given for span.
    2. Without scikit-misc, estimate_weights() with span="auto" raises the
       same error before any feature is fitted, for a model with and without
       a random effect, from arrays and from an AnnData.
    3. A span given as a number does not need scikit-misc.
    4. With scikit-misc, span="auto" runs as before.

scikit-misc is made unavailable for a test by an entry of None in
sys.modules, which makes its import raise whether or not it is installed.
"""

import sys
import warnings

import anndata
import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy import fitting, preprocessing

SEED = 11
N_GENES = 30
N_DONORS = 8
N_SAMPLES = 2 * N_DONORS

FIXED = "~ condition"
MIXED = "~ condition + (1|donor)"

FORMULAS = [
    pytest.param(FIXED, id="fixed"),
    pytest.param(MIXED, id="mixed"),
]


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------


def _metadata():
    donors = [f"donor_{i:02d}" for i in range(N_DONORS)]
    return pd.DataFrame(
        {
            "donor": np.repeat(donors, 2),
            "condition": np.tile(["control", "treated"], N_DONORS),
        },
        index=[f"sample_{i:02d}" for i in range(N_SAMPLES)],
    )


def _log2cpm():
    """A (genes, samples) matrix with a donor effect and a spread of means."""
    rng = np.random.default_rng(SEED)
    means = rng.uniform(2.0, 10.0, size=N_GENES)
    donor = np.repeat(rng.normal(0.0, 0.5, size=(N_GENES, N_DONORS)), 2, axis=1)
    noise = rng.normal(0.0, 0.4, size=(N_GENES, N_SAMPLES))
    return means[:, np.newaxis] + donor + noise


def _lib_size():
    rng = np.random.default_rng(SEED + 1)
    return rng.uniform(8e5, 1.2e6, size=N_SAMPLES)


def _anndata():
    metadata = _metadata()
    metadata["lib_size"] = _lib_size()
    metadata["norm_factors"] = 1.0
    genes = pd.DataFrame(index=[f"gene_{i:03d}" for i in range(N_GENES)])
    return anndata.AnnData(X=_log2cpm().T.copy(), obs=metadata, var=genes)


def _weights_from_arrays(formula, **arguments):
    weights, _info = dp.estimate_weights(
        _log2cpm(), formula, _metadata(), _lib_size(), n_jobs=1, **arguments
    )
    return weights


def _weights_from_anndata(formula, **arguments):
    pb = dp.estimate_weights(_anndata(), formula, n_jobs=1, **arguments)
    return np.asarray(pb.layers["weights"]).T


MODES = [
    pytest.param(_weights_from_arrays, id="arrays"),
    pytest.param(_weights_from_anndata, id="anndata"),
]


def _trend():
    rng = np.random.default_rng(SEED + 2)
    x = np.sort(rng.uniform(0.0, 12.0, size=60))
    y = 1.0 / (1.0 + x) + rng.normal(0.0, 0.02, size=60)
    return x, y


def _without_scikit_misc(monkeypatch):
    monkeypatch.setitem(sys.modules, "skmisc", None)
    monkeypatch.setitem(sys.modules, "skmisc.loess", None)


# -----------------------------------------------------------------------------
# 1. lowess_smooth
# -----------------------------------------------------------------------------


def test_the_automatic_span_raises_without_scikit_misc(monkeypatch):
    _without_scikit_misc(monkeypatch)
    x, y = _trend()
    with pytest.raises(ImportError):
        preprocessing.lowess_smooth(x, y, span="auto")


def test_no_warning_stands_in_for_the_error(monkeypatch):
    _without_scikit_misc(monkeypatch)
    x, y = _trend()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ImportError):
            preprocessing.lowess_smooth(x, y, span="auto")


def test_the_message_names_the_package(monkeypatch):
    _without_scikit_misc(monkeypatch)
    x, y = _trend()
    with pytest.raises(ImportError, match="scikit-misc"):
        preprocessing.lowess_smooth(x, y, span="auto")


def test_the_message_says_that_a_number_can_be_given_for_span(monkeypatch):
    _without_scikit_misc(monkeypatch)
    x, y = _trend()
    with pytest.raises(ImportError, match="span"):
        preprocessing.lowess_smooth(x, y, span="auto")


# -----------------------------------------------------------------------------
# 2. estimate_weights
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("weights_from", MODES)
def test_estimate_weights_raises_without_scikit_misc(monkeypatch, weights_from, formula):
    _without_scikit_misc(monkeypatch)
    with pytest.raises(ImportError, match="scikit-misc"):
        weights_from(formula)


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("weights_from", MODES)
def test_estimate_weights_raises_when_auto_is_given_by_name(monkeypatch, weights_from, formula):
    _without_scikit_misc(monkeypatch)
    with pytest.raises(ImportError, match="scikit-misc"):
        weights_from(formula, span="auto")


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("weights_from", MODES)
def test_nothing_is_fitted_before_the_error(monkeypatch, weights_from, formula):
    _without_scikit_misc(monkeypatch)

    def fitted(*args, **kwargs):
        raise AssertionError("a feature was fitted before the missing package was reported")

    monkeypatch.setattr(fitting, "fit_genes_parallel", fitted)
    with pytest.raises(ImportError):
        weights_from(formula)


# -----------------------------------------------------------------------------
# 3. A span given as a number
# -----------------------------------------------------------------------------


def test_a_numeric_span_smooths_without_scikit_misc(monkeypatch):
    _without_scikit_misc(monkeypatch)
    x, y = _trend()
    x_smooth, y_smooth = preprocessing.lowess_smooth(x, y, span=0.5)
    assert len(x_smooth) == len(y_smooth)
    assert np.all(np.isfinite(y_smooth))


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("weights_from", MODES)
def test_estimate_weights_with_a_numeric_span_runs_without_scikit_misc(
    monkeypatch, weights_from, formula
):
    _without_scikit_misc(monkeypatch)
    weights = weights_from(formula, span=0.5)
    assert weights.shape == (N_GENES, N_SAMPLES)
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0)


# -----------------------------------------------------------------------------
# 4. With scikit-misc
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("weights_from", MODES)
def test_the_automatic_span_runs_with_scikit_misc(weights_from, formula):
    pytest.importorskip("skmisc.loess")
    weights = weights_from(formula)
    assert weights.shape == (N_GENES, N_SAMPLES)
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0)
