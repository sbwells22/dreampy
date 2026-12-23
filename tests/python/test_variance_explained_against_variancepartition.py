"""
The variance-explained table against variancePartition, at R's own estimates.

Reference script  tests/R/generate_variance_explained_refs.R
Reference files   tests/data/variance_explained/variance_explained_*.csv
Environment       envs/r_reference_0_2_0.yml (variancePartition 1.40.2, lme4 2.0-6)

The reference has six runs of 50 simulated genes in 48 samples, each through
variancePartition's fitExtractVarPartModel and through fitVarPartModel with
calcVarPart, which agree exactly:

    mixed_{unweighted,weighted}_{reml,ml}   ~ age + score + (1|donor) + (1|batch)
    lm_{unweighted,weighted}                ~ cond + age

The rules tested here:

    1. The reference files are of the versions they claim.
    2. What R's fits were given, as the comparison below assumes it: the
       weights of an unweighted run are all one; those of a weighted run are
       the given weights divided by their mean; the residual degrees of
       freedom of a fixed-effects fit are n - p.
    3. Given R's coefficients, sigma, random-effect standard deviations and
       weights, dreampy's calculation gives R's components and fractions,
       each column of each run in a test of its own, within 1e-10 relative
       to max(1, |R's value|).
    4. A table of dreampy's has variancePartition's columns in its order.
    5. dreampy's own fit against R's fit: fit_models on the same response,
       metadata and given weights, with the run's REML or ML and ddf=None,
       then variance_explained. Every gene is fitted, as R fitted every gene.
       Each column of each run in a test of its own: fractions within 1e-4,
       components within 1e-4 relative to max(1, |R's value|). No gene is
       past either; a gene that comes to be is to be classified by the
       criterion at both points, not let through.

The weights given to the calculation are R's weights(fit), which have mean
one, with R's sigma: for a weighted fixed-effects fit R's sigma belongs to
those weights, and the calculation divides sigma^2 by the mean weight. An
unweighted run is given no weights.

R names the columns of the factor cond "condb" and "condc"; dreampy names
them "cond_b" and "cond_c". The table names the factor's term "cond" in both.

Not covered here: a mixed model with a categorical fixed effect, which
variancePartition refuses; tests/python/test_variance_explained.py computes
one by hand.
"""

import functools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy.variance_partition import _components

DATA = Path(__file__).parent.parent / "data" / "variance_explained"
PREFIX = "variance_explained_"
TOLERANCE = 1e-10

MIXED_FORMULA = "~ age + score + (1|donor) + (1|batch)"
FIXED_FORMULA = "~ cond + age"

# run: (mixed, weighted, reml)
RUNS = {
    "mixed_unweighted_reml": (True, False, True),
    "mixed_unweighted_ml": (True, False, False),
    "mixed_weighted_reml": (True, True, True),
    "mixed_weighted_ml": (True, True, False),
    "lm_unweighted": (False, False, None),
    "lm_weighted": (False, True, None),
}
MIXED_RUNS = [run for run, (mixed, _, _) in RUNS.items() if mixed]
FIXED_RUNS = [run for run, (mixed, _, _) in RUNS.items() if not mixed]
WEIGHTED_RUNS = [run for run, (_, weighted, _) in RUNS.items() if weighted]
UNWEIGHTED_RUNS = [run for run, (_, weighted, _) in RUNS.items() if not weighted]

GROUPINGS = ["batch", "donor"]  # the table's order, by code point
MIXED_COLUMNS = [*GROUPINGS, "age", "score", "Residuals"]
FIXED_COLUMNS = ["cond", "age", "Residuals"]

# The design in R's coding and order, by R's names of the coefficients.
MIXED_COEFFICIENTS = ["(Intercept)", "age", "score"]
FIXED_COEFFICIENTS = ["(Intercept)", "condb", "condc", "age"]
FIXED_TERMS = {"cond": [1, 2], "age": [3]}

# dreampy's name for each of R's.
DREAMPY_NAME = {"condb": "cond_b", "condc": "cond_c"}


def _columns(run):
    return MIXED_COLUMNS if RUNS[run][0] else FIXED_COLUMNS


# =============================================================================
# Reading the reference
# =============================================================================


@functools.cache
def _read(name):
    return pd.read_csv(DATA / f"{PREFIX}{name}.csv")


@functools.cache
def _metadata():
    return _read("metadata").set_index("sample")


@functools.cache
def _results():
    """R's values by (run, quantity, name), each a Series by gene."""
    frame = _read("results")
    return {
        key: group.set_index("gene")["value"].astype(float)
        for key, group in frame.groupby(["run", "quantity", "name"], sort=False)
    }


def _r(run, quantity, name):
    return _results()[(run, quantity, name)]


@functools.cache
def _genes():
    return tuple(_read("response")["gene"])


@functools.cache
def _given_weights():
    return _read("weights").set_index("gene")


@functools.cache
def _fit_weights():
    """R's weights(fit), by run, genes by samples."""
    frame = _read("fit_weights")
    return {run: group.drop(columns="run").set_index("gene") for run, group in frame.groupby("run")}


def _design(run):
    """The design matrix in R's coding: cond against its level a."""
    md = _metadata()
    intercept = np.ones(len(md))
    age = md["age"].to_numpy(dtype=float)
    if RUNS[run][0]:
        return np.column_stack([intercept, age, md["score"].to_numpy(dtype=float)])
    cond = md["cond"].astype(str).to_numpy()
    return np.column_stack(
        [intercept, (cond == "b").astype(float), (cond == "c").astype(float), age]
    )


@functools.cache
def _at_r_estimates(run):
    """dreampy's components and fractions from R's estimates: two frames, genes by column."""
    mixed, weighted, _ = RUNS[run]
    X = _design(run)
    names = MIXED_COEFFICIENTS if mixed else FIXED_COEFFICIENTS
    fixed_columns = [[1], [2]] if mixed else list(FIXED_TERMS.values())
    rows = []
    for gene in _genes():
        beta = np.array([_r(run, "fixef", name)[gene] for name in names])
        sigma = _r(run, "sigma", "sigma")[gene]
        sigma_u = [_r(run, "sd_random", name)[gene] for name in GROUPINGS] if mixed else []
        weights = _fit_weights()[run].loc[gene].to_numpy(dtype=float) if weighted else None
        rows.append(
            _components(
                X, beta, sigma, weights, mixed=mixed, fixed_columns=fixed_columns, sigma_u=sigma_u
            )
        )
    components = pd.DataFrame(rows, index=list(_genes()), columns=_columns(run))
    fractions = components.div(components.sum(axis=1), axis=0)
    return components, fractions


def _differences(dreampy, reference):
    """The genes whose values differ by more than the tolerance, with both values."""
    reference = reference.reindex(dreampy.index)
    limit = TOLERANCE * np.maximum(1.0, reference.abs())
    off = ~((dreampy - reference).abs() <= limit)
    return {gene: (dreampy[gene], reference[gene]) for gene in dreampy.index[off]}


CASES = [
    pytest.param(run, column, id=f"{run}-{column}") for run in RUNS for column in _columns(run)
]


# =============================================================================
# 1. The reference's versions
# =============================================================================


@pytest.mark.parametrize(
    ("key", "expected"),
    [("variancepartition_version", "1.40.2"), ("lme4_version", "2.0.6")],
)
def test_reference_version(key, expected):
    provenance = _read("provenance").set_index("key")["value"]
    assert provenance[key] == expected


# =============================================================================
# 2. What R's fits were given
# =============================================================================


def test_each_run_has_every_gene():
    for run in RUNS:
        assert set(_r(run, "sigma", "sigma").index) == set(_genes()), run


@pytest.mark.parametrize("run", UNWEIGHTED_RUNS)
def test_weights_of_an_unweighted_run_are_one(run):
    assert (_fit_weights()[run].to_numpy(dtype=float) == 1.0).all()


@pytest.mark.parametrize("run", WEIGHTED_RUNS)
def test_weights_of_a_weighted_run_are_the_given_weights_divided_by_their_mean(run):
    given = _given_weights().loc[list(_genes())].to_numpy(dtype=float)
    fitted = _fit_weights()[run].loc[list(_genes())].to_numpy(dtype=float)
    expected = given / given.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(fitted, expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("run", FIXED_RUNS)
def test_residual_degrees_of_freedom_of_a_fixed_effects_fit_are_n_minus_p(run):
    n, p = _design(run).shape
    assert (_r(run, "rdf", "rdf") == n - p).all()


def test_the_factor_has_the_reference_level_a():
    """R codes cond against its first level, a, as the design here does."""
    assert sorted(_metadata()["cond"].astype(str).unique()) == ["a", "b", "c"]


# =============================================================================
# 3. At R's own estimates
# =============================================================================


@pytest.mark.parametrize(("run", "column"), CASES)
def test_component_at_r_estimates(run, column):
    components, _ = _at_r_estimates(run)
    off = _differences(components[column], _r(run, "component", column))
    assert not off, f"{len(off)} genes differ from R (dreampy, R): {off}"


@pytest.mark.parametrize(("run", "column"), CASES)
def test_fraction_at_r_estimates(run, column):
    _, fractions = _at_r_estimates(run)
    off = _differences(fractions[column], _r(run, "fraction", column))
    assert not off, f"{len(off)} genes differ from R (dreampy, R): {off}"


# =============================================================================
# 4. The columns of a table of dreampy's
# =============================================================================


@functools.cache
def _dreampy_fit(run):
    mixed, weighted, reml = RUNS[run]
    response = _read("response").set_index("gene").loc[list(_genes())]
    weights = _given_weights().loc[list(_genes())].to_numpy(dtype=float) if weighted else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dp.fit_models(
            response.to_numpy(dtype=float),
            MIXED_FORMULA if mixed else FIXED_FORMULA,
            _metadata().loc[list(response.columns)],
            weights=weights,
            gene_names=np.array(_genes()),
            reml=True if reml is None else reml,
            ddf=None,
            n_jobs=1,
        )


@pytest.mark.parametrize("run", ["mixed_weighted_ml", "lm_weighted"])
def test_columns_in_variancepartition_order(run):
    """R's order of names for a gene, against a table of dreampy's."""
    frame = _read("results")
    rows = frame[(frame["run"] == run) & (frame["gene"] == _genes()[0])]
    r_order = list(rows[rows["quantity"] == "component"]["name"])
    table = dp.variance_explained(_dreampy_fit(run))
    assert list(table.columns[:-1]) == [DREAMPY_NAME.get(name, name) for name in r_order]


# =============================================================================
# 5. dreampy's fit against R's fit
# =============================================================================

FIT_FRACTION_TOLERANCE = 1e-4
FIT_COMPONENT_TOLERANCE = 1e-4


@functools.cache
def _dreampy_tables(run):
    fit = _dreampy_fit(run)
    return (
        dp.variance_explained(fit, fractions=False),
        dp.variance_explained(fit, fractions=True),
    )


def _past(dreampy, reference, tolerance, relative):
    reference = reference.reindex(dreampy.index)
    limit = tolerance * (np.maximum(1.0, reference.abs()) if relative else 1.0)
    off = ~((dreampy - reference).abs() <= limit)
    return {gene: (dreampy[gene], reference[gene]) for gene in dreampy.index[off]}


@pytest.mark.parametrize("run", list(RUNS))
def test_every_gene_is_fitted(run):
    usable = {int(dp.FitStatus.SUCCESS), int(dp.FitStatus.BOUNDARY)}
    status = pd.Series(_dreampy_fit(run).fit_status, index=list(_genes()))
    assert set(status) <= usable, status[~status.isin(usable)].to_dict()


@pytest.mark.parametrize(("run", "column"), CASES)
def test_component_of_the_fit(run, column):
    components, _ = _dreampy_tables(run)
    off = _past(
        components[column], _r(run, "component", column), FIT_COMPONENT_TOLERANCE, relative=True
    )
    assert not off, f"{len(off)} genes differ from R's fit (dreampy, R): {off}"


@pytest.mark.parametrize(("run", "column"), CASES)
def test_fraction_of_the_fit(run, column):
    _, fractions = _dreampy_tables(run)
    off = _past(
        fractions[column], _r(run, "fraction", column), FIT_FRACTION_TOLERANCE, relative=False
    )
    assert not off, f"{len(off)} genes differ from R's fit (dreampy, R): {off}"
