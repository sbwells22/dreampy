"""
Progress messages, the verbose argument and the "dreampy" logger.

dreampy reports progress through the logger named "dreampy" at level INFO, and
problems through the warnings module. Nothing is written to standard output.
By default nothing is written to standard error either.

verbose=True on a function shows that function's progress messages on standard
error for the length of the call. If the caller has already installed a logging
handler that receives the messages, they go to that handler and are not written
a second time. A caller who has enabled INFO for the "dreampy" logger receives
the messages with or without verbose. The logger is left as it was found.

Seven functions take verbose: compute_tmm_factors, filter_by_expr,
filter_samples, log2cpm, estimate_weights, fit_models and fit_genes_parallel.

Until 0.2.0 the five preprocessing functions took quiet (default False, so they
printed), fit_models took show_progress (default True) and fit_genes_parallel
took verbose (default True); all of them printed to standard output.
"""

import contextlib
import inspect
import json
import logging
import re
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import dreampy as dp
from dreampy import fitting
from dreampy.design import build_model_matrices

SEED = 11
N_SAMPLES = 8
N_GENES = 30
FORMULA = "~ condition + (1|donor)"
LOGGER_NAME = "dreampy"


# =============================================================================
# Data
# =============================================================================


def _observations(assay, n_samples=N_SAMPLES):
    return pd.DataFrame(
        {
            "assays": assay,
            "donor": [f"donor_{i // 2}" for i in range(n_samples)],
            "condition": ["treated" if i % 2 else "control" for i in range(n_samples)],
            "n_cells": 50,
        },
        index=[f"{assay}_{i}" for i in range(n_samples)],
    )


def _pseudobulk(sizes=(("A", N_SAMPLES),)):
    """Counts as samples by genes, one block of samples for each assay."""
    rng = np.random.default_rng(SEED)
    obs = pd.concat([_observations(assay, n) for assay, n in sizes])
    counts = rng.negative_binomial(5, 0.02, size=(len(obs), N_GENES)).astype(np.float64)
    return AnnData(X=counts, obs=obs, var=pd.DataFrame(index=[f"gene_{j}" for j in range(N_GENES)]))


def _expression():
    """Genes by samples."""
    return np.random.default_rng(SEED).normal(loc=5.0, size=(N_GENES, N_SAMPLES))


def _metadata():
    return _observations("A")


def _matrices():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, _names, Z, block_sizes, re_names, _formula, _messages = build_model_matrices(
            FORMULA, _metadata()
        )
    return X, Z, block_sizes, re_names


# =============================================================================
# The seven functions, each called so that it has something to report
# =============================================================================


def _compute_tmm_factors(**settings):
    return dp.compute_tmm_factors(_pseudobulk(), assay_col=None, **settings)


def _filter_by_expr(**settings):
    return dp.filter_by_expr(_pseudobulk(), assay_col=None, **settings)


def _filter_samples(**settings):
    return dp.filter_samples(_pseudobulk(), min_cells=10, min_samples=4, **settings)


def _log2cpm(**settings):
    return dp.log2cpm(_pseudobulk(), **settings)


def _estimate_weights(**settings):
    return dp.estimate_weights(
        _expression(),
        "~ condition",
        _metadata(),
        np.full(N_SAMPLES, 1e6),
        span=0.5,
        n_jobs=1,
        **settings,
    )


def _fit_models(**settings):
    return dp.fit_models(_expression(), FORMULA, _metadata(), n_jobs=1, **settings)


def _fit_genes_parallel(**settings):
    X, Z, block_sizes, re_names = _matrices()
    return fitting.fit_genes_parallel(
        Y=_expression(),
        X=X,
        Z=Z,
        block_sizes=block_sizes,
        re_names=re_names,
        n_jobs=1,
        **settings,
    )


CALLS = {
    "compute_tmm_factors": _compute_tmm_factors,
    "filter_by_expr": _filter_by_expr,
    "filter_samples": _filter_samples,
    "log2cpm": _log2cpm,
    "estimate_weights": _estimate_weights,
    "fit_models": _fit_models,
    "fit_genes_parallel": _fit_genes_parallel,
}

PUBLIC = {
    "compute_tmm_factors": dp.compute_tmm_factors,
    "filter_by_expr": dp.filter_by_expr,
    "filter_samples": dp.filter_samples,
    "log2cpm": dp.log2cpm,
    "estimate_weights": dp.estimate_weights,
    "fit_models": dp.fit_models,
    "fit_genes_parallel": fitting.fit_genes_parallel,
}

each_function = pytest.mark.parametrize("name", list(CALLS))


# =============================================================================
# Helpers
# =============================================================================


class _Collector(logging.Handler):
    """A handler a caller might install: it keeps what it is given."""

    def __init__(self):
        super().__init__(level=logging.NOTSET)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    @property
    def messages(self):
        return [record.getMessage() for record in self.records]


def _state():
    """Everything about logging that a call must leave as it found it."""
    package, root = logging.getLogger(LOGGER_NAME), logging.getLogger()
    return {
        "level": package.level,
        "handlers": list(package.handlers),
        "propagate": package.propagate,
        "disabled": package.disabled,
        "root level": root.level,
        "root handlers": list(root.handlers),
    }


@pytest.fixture(autouse=True)
def logging_as_found():
    """Put the two loggers back after each test, whatever the test or the code did."""
    package, root = logging.getLogger(LOGGER_NAME), logging.getLogger()
    before = _state()
    filters = list(package.filters)
    yield
    package.setLevel(before["level"])
    package.handlers[:] = before["handlers"]
    package.propagate = before["propagate"]
    package.disabled = before["disabled"]
    package.filters[:] = filters
    root.setLevel(before["root level"])
    root.handlers[:] = before["root handlers"]


@pytest.fixture
def no_progress_bar(monkeypatch):
    """Without tqdm the fit reports the number of genes in a message instead of a bar."""
    monkeypatch.setattr(fitting, "TQDM_AVAILABLE", False)


@pytest.fixture
def collector():
    """A handler on the "dreampy" logger, as a caller who configured logging has."""
    handler = _Collector()
    logging.getLogger(LOGGER_NAME).addHandler(handler)
    return handler


@contextlib.contextmanager
def _outside_pytest():
    """Take the handlers pytest puts on the root logger away for a call.

    pytest captures logging through handlers of its own on the root logger. With
    them in place every call here would be a call by someone who has configured
    logging, and nothing would be written to standard error.
    """
    root = logging.getLogger()
    kept = list(root.handlers)
    root.handlers[:] = [h for h in kept if not type(h).__module__.startswith("_pytest")]
    added_before = list(root.handlers)
    try:
        yield
    finally:
        added = [h for h in root.handlers if h not in added_before]
        root.handlers[:] = kept + added


def _run(name, **settings):
    """Call one of the seven; warnings are not what these tests are about."""
    with _outside_pytest(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CALLS[name](**settings)


# =============================================================================
# The argument
# =============================================================================


@each_function
def test_verbose_is_off_by_default(name):
    assert inspect.signature(PUBLIC[name]).parameters["verbose"].default is False


# =============================================================================
# What is written
# =============================================================================


@each_function
def test_nothing_is_written_to_standard_output_by_default(name, capsys):
    _run(name)
    assert capsys.readouterr().out == ""


@each_function
def test_nothing_is_written_to_standard_error_by_default(name, capsys):
    _run(name)
    assert capsys.readouterr().err == ""


@each_function
def test_verbose_writes_nothing_to_standard_output(name, capsys):
    _run(name, verbose=True)
    assert capsys.readouterr().out == ""


@each_function
def test_verbose_writes_to_standard_error(name, capsys):
    _run(name, verbose=True)
    assert capsys.readouterr().err.strip() != ""


@each_function
def test_verbose_writes_the_messages_as_they_are_logged(name, capsys, no_progress_bar):
    """One line for each message, with nothing added to it and none repeated.
    estimate_weights and fit_models call fit_genes_parallel, which takes verbose too."""
    _run(name, verbose=True)
    written = capsys.readouterr().err.splitlines()

    handler = _Collector()
    package = logging.getLogger(LOGGER_NAME)
    package.addHandler(handler)
    package.setLevel(logging.INFO)
    _run(name)

    assert len(written) > 0
    assert written == handler.messages


# =============================================================================
# A caller who has configured logging
# =============================================================================


@each_function
def test_a_caller_who_enabled_info_receives_the_messages_without_verbose(
    name, collector, capsys, no_progress_bar
):
    logging.getLogger(LOGGER_NAME).setLevel(logging.INFO)
    _run(name)
    assert len(collector.records) > 0


@each_function
def test_a_caller_who_did_not_enable_info_receives_nothing_without_verbose(
    name, collector, no_progress_bar
):
    _run(name)
    assert collector.records == []


@each_function
def test_every_message_is_at_level_info(name, collector, no_progress_bar):
    logging.getLogger(LOGGER_NAME).setLevel(logging.DEBUG)
    _run(name)
    assert {record.levelno for record in collector.records} == {logging.INFO}


@each_function
def test_every_message_comes_from_the_package_logger(name, collector, no_progress_bar):
    logging.getLogger(LOGGER_NAME).setLevel(logging.DEBUG)
    _run(name)
    assert {record.name for record in collector.records} == {LOGGER_NAME}


@each_function
def test_verbose_reaches_a_handler_on_the_package_logger(name, collector, no_progress_bar):
    """The level was not INFO; verbose enables it for the call."""
    _run(name, verbose=True)
    assert len(collector.records) > 0


@each_function
def test_verbose_does_not_write_again_when_the_package_logger_has_a_handler(
    name, collector, capsys, no_progress_bar
):
    _run(name, verbose=True)
    assert capsys.readouterr().err == ""


@each_function
def test_verbose_reaches_a_handler_on_the_root_logger(name, no_progress_bar):
    """As after logging.basicConfig(): a handler on the root logger, root level WARNING."""
    handler = _Collector()
    logging.getLogger().addHandler(handler)
    _run(name, verbose=True)
    assert len(handler.records) > 0


@each_function
def test_verbose_does_not_write_again_when_the_root_logger_has_a_handler(
    name, capsys, no_progress_bar
):
    logging.getLogger().addHandler(_Collector())
    _run(name, verbose=True)
    assert capsys.readouterr().err == ""


@each_function
def test_a_handler_receives_each_message_once_with_verbose(name, collector, no_progress_bar):
    """The same messages as without verbose, in the same order."""
    logging.getLogger(LOGGER_NAME).setLevel(logging.INFO)
    _run(name)
    without = collector.messages
    collector.records = []

    _run(name, verbose=True)

    assert len(without) > 0
    assert collector.messages == without


@each_function
def test_verbose_writes_when_the_only_handler_is_out_of_reach(name, capsys, no_progress_bar):
    """A caller who turned propagation off and installed nothing on the package logger
    has no handler that receives the messages, whatever the root logger has."""
    logging.getLogger().addHandler(_Collector())
    logging.getLogger(LOGGER_NAME).propagate = False
    _run(name, verbose=True)
    assert capsys.readouterr().err.strip() != ""


# =============================================================================
# The logger is left as it was found
# =============================================================================

LEVELS = {
    "not set": logging.NOTSET,
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}
QUANTITIES = ["level", "handlers", "propagate", "disabled", "root level", "root handlers"]


@each_function
@pytest.mark.parametrize("level", list(LEVELS))
@pytest.mark.parametrize("quantity", QUANTITIES)
def test_logging_is_left_as_it_was_found(name, level, quantity, no_progress_bar):
    logging.getLogger(LOGGER_NAME).setLevel(LEVELS[level])
    before = _state()
    _run(name, verbose=True)
    assert _state()[quantity] == before[quantity]


@each_function
@pytest.mark.parametrize("quantity", QUANTITIES)
def test_logging_is_left_as_it_was_found_when_a_caller_has_a_handler(
    name, quantity, collector, no_progress_bar
):
    before = _state()
    _run(name, verbose=True)
    assert _state()[quantity] == before[quantity]


class _Stop(Exception):
    """Raised from inside a call, at its first message."""


def _stop_at_the_first_message(record):
    raise _Stop(record.getMessage())


@each_function
@pytest.mark.parametrize("quantity", QUANTITIES)
def test_logging_is_left_as_it_was_found_after_an_error(name, quantity, no_progress_bar):
    """The error is raised while the messages are being shown."""
    package = logging.getLogger(LOGGER_NAME)
    package.addFilter(_stop_at_the_first_message)
    before = _state()
    with pytest.raises(_Stop):
        _run(name, verbose=True)
    assert _state()[quantity] == before[quantity]


# =============================================================================
# The package logger
# =============================================================================

AT_IMPORT = """
import json, logging
root = logging.getLogger()
before = [len(root.handlers), root.level]
import dreampy
package = logging.getLogger("dreampy")
print(json.dumps({
    "root handlers added": len(root.handlers) - before[0],
    "root level changed": root.level != before[1],
    "level": package.level,
    "propagate": package.propagate,
    "disabled": package.disabled,
    "null handlers": sum(isinstance(h, logging.NullHandler) for h in package.handlers),
    "other handlers": sum(not isinstance(h, logging.NullHandler) for h in package.handlers),
}))
"""

EXPECTED_AT_IMPORT = {
    "root handlers added": 0,
    "root level changed": False,
    "level": logging.NOTSET,
    "propagate": True,
    "disabled": False,
    "null handlers": 1,
    "other handlers": 0,
}


@pytest.fixture(scope="module")
def at_import():
    """The state of logging in a new interpreter that has only imported dreampy."""
    done = subprocess.run(
        [sys.executable, "-c", AT_IMPORT], capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("quantity", list(EXPECTED_AT_IMPORT))
def test_importing_the_package_configures_nothing_but_a_null_handler(at_import, quantity):
    assert at_import[quantity] == EXPECTED_AT_IMPORT[quantity]


# =============================================================================
# The progress bar
# =============================================================================

WITH_A_BAR = ["fit_models", "fit_genes_parallel", "estimate_weights"]


@pytest.fixture
def bars(monkeypatch):
    """Stand in for tqdm and keep the arguments each bar is made with."""
    made = []

    def bar(iterable, *args, **settings):
        made.append({"args": args, **settings})
        return iterable

    monkeypatch.setattr(fitting, "TQDM_AVAILABLE", True)
    monkeypatch.setattr(fitting, "tqdm", bar, raising=False)
    return made


@pytest.mark.parametrize("name", WITH_A_BAR)
def test_there_is_no_progress_bar_by_default(name, bars):
    _run(name)
    assert bars == []


@pytest.mark.parametrize("name", WITH_A_BAR)
def test_verbose_shows_one_progress_bar(name, bars, capsys):
    _run(name, verbose=True)
    assert len(bars) == 1


@pytest.mark.parametrize("name", WITH_A_BAR)
def test_the_progress_bar_is_written_to_standard_error(name, bars, capsys):
    """Given explicitly, so that the bar and the messages share one stream."""
    _run(name, verbose=True)
    assert [bar.get("file") for bar in bars] == [sys.stderr]


# =============================================================================
# filter_samples: an assay that is dropped
# =============================================================================

KEPT_AND_DROPPED = (("A", N_SAMPLES), ("B", 2), ("C", 3))
DROPPED = {"B": 2, "C": 3}


def _filter(sizes, **settings):
    """filter_samples and the warnings it issued.

    Warnings of the anndata package itself, and notices of deprecation from any
    package, are left out: they are not what these tests are about.
    """
    with _outside_pytest(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = dp.filter_samples(_pseudobulk(sizes), min_cells=10, min_samples=4, **settings)
    ours = [
        w
        for w in caught
        if not w.category.__module__.startswith("anndata")
        and not issubclass(w.category, (DeprecationWarning, FutureWarning))
    ]
    return result, ours


def _drop(**settings):
    """A keeps eight samples; B and C have two and three, fewer than min_samples."""
    return _filter(KEPT_AND_DROPPED, **settings)


verbose_or_not = pytest.mark.parametrize("settings", [{}, {"verbose": True}], ids=["", "verbose"])


@verbose_or_not
def test_a_dropped_assay_is_warned_about_once(settings, capsys):
    _result, caught = _drop(**settings)
    assert len(caught) == len(DROPPED)


@verbose_or_not
def test_the_warning_for_a_dropped_assay_is_a_user_warning(settings, capsys):
    _result, caught = _drop(**settings)
    assert len(caught) > 0
    assert {warning.category for warning in caught} == {UserWarning}


@verbose_or_not
@pytest.mark.parametrize("assay", list(DROPPED))
def test_the_warning_names_the_assay(settings, assay, capsys):
    _result, caught = _drop(**settings)
    naming = [w for w in caught if re.search(rf"'{assay}'", str(w.message))]
    assert len(naming) == 1


@verbose_or_not
@pytest.mark.parametrize("assay", list(DROPPED))
def test_the_warning_gives_the_number_of_samples(settings, assay, capsys):
    _result, caught = _drop(**settings)
    naming = [str(w.message) for w in caught if re.search(rf"'{assay}'", str(w.message))]
    assert len(naming) == 1
    assert re.search(rf"\b{DROPPED[assay]} samples\b", naming[0])


def test_the_warning_points_at_the_call():
    _result, caught = _drop()
    assert len(caught) > 0
    assert {warning.filename for warning in caught} == {__file__}


def test_the_dropped_assay_is_not_also_a_message(collector):
    logging.getLogger(LOGGER_NAME).setLevel(logging.INFO)
    _drop()
    assert len(collector.messages) > 0
    assert not any("DROPPED" in message for message in collector.messages)


def test_the_kept_assay_is_returned():
    result, _caught = _drop()
    assert sorted(set(result.obs["assays"])) == ["A"]


def test_no_warning_when_no_assay_is_dropped():
    _result, caught = _filter((("A", N_SAMPLES), ("B", 4)))
    assert caught == []


def test_every_assay_is_returned_when_none_is_dropped():
    result, _caught = _filter((("A", N_SAMPLES), ("B", 4)))
    assert sorted(set(result.obs["assays"])) == ["A", "B"]


# =============================================================================
# Warnings do not depend on verbose
# =============================================================================

REDUNDANT = "~ const + condition + (1|donor)"


def _design_warnings(function, **settings):
    """The DesignWarning messages a call issues, for a formula that is rewritten."""
    metadata = _metadata().assign(const=1.0)
    with _outside_pytest(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function(metadata, **settings)
    return [str(w.message) for w in caught if issubclass(w.category, dp.DesignWarning)]


def _fit_redundant(metadata, **settings):
    return dp.fit_models(_expression(), REDUNDANT, metadata, n_jobs=1, **settings)


def _weights_redundant(metadata, **settings):
    return dp.estimate_weights(
        _expression(), REDUNDANT, metadata, np.full(N_SAMPLES, 1e6), span=0.5, n_jobs=1, **settings
    )


@pytest.mark.parametrize("function", [_fit_redundant, _weights_redundant])
def test_the_same_warnings_are_issued_with_and_without_verbose(function, capsys):
    without = _design_warnings(function)
    assert len(without) == 1
    assert _design_warnings(function, verbose=True) == without


# =============================================================================
# Development only: arguments that were removed
#
# These tests check that something is gone. They are to be reviewed before
# release, with the other tests of this kind.
# =============================================================================

REMOVED = [
    ("compute_tmm_factors", "quiet"),
    ("filter_by_expr", "quiet"),
    ("filter_samples", "quiet"),
    ("log2cpm", "quiet"),
    ("estimate_weights", "quiet"),
    ("fit_models", "show_progress"),
]


@pytest.mark.parametrize("name, argument", REMOVED)
@pytest.mark.parametrize("value", [True, False])
def test_a_removed_argument_is_refused(name, argument, value):
    with pytest.raises(TypeError, match=argument):
        _run(name, **{argument: value})


@pytest.mark.parametrize("value", [True, False])
def test_build_model_matrices_has_no_verbose(value):
    """It always issues its warnings, as build_design does."""
    with pytest.raises(TypeError, match="verbose"):
        build_model_matrices("~ condition", _metadata(), verbose=value)
