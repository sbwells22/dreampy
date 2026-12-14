"""
ebayes refuses a fit that has nothing to moderate, and says which array is at fault.

Four cases are tested: the unscaled standard deviations, or the residual degrees
of freedom, are empty or are NaN for every feature. fit_models does not return
such a fit; each is made here by replacing one array of a fit that it did return.

Until 0.2.0 each message ended with a reference to an entry of a list of
defects that was never published.
"""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

import dreampy as dp

SEED = 11
N_FEATURES = 5
N_SAMPLES = 12

MESSAGES = {
    ("stdev_unscaled", "empty"): "DEFit.stdev_unscaled is empty.",
    ("stdev_unscaled", "all NaN"): (
        "DEFit.stdev_unscaled is all NaN. Every feature may have failed to fit."
    ),
    ("df_resid_eb", "empty"): "DEFit.df_resid_eb is empty.",
    ("df_resid_eb", "all NaN"): (
        "DEFit.df_resid_eb is all NaN. Every feature may have failed to fit."
    ),
}


def _fit():
    rng = np.random.default_rng(SEED)
    metadata = pd.DataFrame(
        {"condition": ["control", "treated"] * (N_SAMPLES // 2)},
        index=[f"sample_{i}" for i in range(N_SAMPLES)],
    )
    expression = rng.normal(loc=5.0, size=(N_FEATURES, N_SAMPLES))
    return dp.fit_models(expression, "~ condition", metadata, n_jobs=1)


def _without(field, state):
    """The fit with one array emptied, or filled with NaN."""
    fit = _fit()
    values = np.asarray(getattr(fit, field), dtype=np.float64)
    replaced = values[:0] if state == "empty" else np.full_like(values, np.nan)
    return dataclasses.replace(fit, **{field: replaced})


def _error(field, state):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError) as error:
            dp.ebayes(_without(field, state))
    return str(error.value)


def test_the_fit_is_moderated_as_it_is_returned():
    """Anchor: nothing but the replaced array stands in the way."""
    moderated = dp.ebayes(_fit())
    assert np.all(np.isfinite(moderated.t))


@pytest.mark.parametrize("field, state", list(MESSAGES))
def test_ebayes_names_the_array_and_what_is_wrong_with_it(field, state):
    assert _error(field, state) == MESSAGES[(field, state)]
