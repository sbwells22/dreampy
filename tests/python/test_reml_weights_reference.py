"""
The precision weights of a mixed model, against variancePartition, when the
first fit is made by restricted maximum likelihood (REML).

estimate_weights() fits a first model to each feature, takes the residual
standard deviation and the fitted values, and turns a trend between the two
into a weight for every observation. Its first fit is by REML unless
reml=False is passed. dreamlet makes that fit by maximum likelihood (ML), so
the other references for the weights were all made with ML. This one holds
both, on the same counts.

Reference script  tests/R/generate_reml_weights_refs.R
Reference files   tests/data/dream_reference/reml_weights_*.csv
Environment       envs/r_reference_0_2_0.yml (variancePartition 1.40.2,
                  lme4 2.0-6)
Provenance        tests/data/dream_reference/reml_weights_provenance.csv,
                  checked by a test here: another version of
                  variancePartition or of lme4 fails it

The reference simulates counts for 200 genes on 32 samples, 8 donors crossed
with 4 batches, and runs variancePartition::voomWithDreamWeights with
REML = TRUE and with REML = FALSE for two models:

    one   ~ condition + (1 | donor)
    two   ~ condition + (1 | donor) + (1 | batch)

dreampy is given the response, the library sizes and the normalisation
factors that R used, read from the files, so the comparison is of the weights
step alone.

The rules tested here:

    1. The reference is what this file takes it to be: the versions, the
       shapes, the response as the formula gives it from the counts, and
       weights that differ between R's two estimators.
    2. dreampy's weights agree with R's, for each model and each estimator.
    3. With reml left out, the weights are those of reml=True, which are R's
       REML weights and not R's ML weights.
    4. The first fits behind the weights agree with R's: the mean of the
       response and the residual standard deviation.
    5. For every gene, dreampy's first fit is at a point no worse than R's on
       dreampy's own criterion. Where the two stop at different variance
       parameters this is what is required, not equal parameters.
    6. A variance parameter that R puts at exactly zero is at zero in
       dreampy, and where dreampy is at zero R's is small.

How far apart the two were when this was written, with Py-BOBYQA: the weights
by 1.1e-5 of their size at most; the residual standard deviation by 3.5e-5;
dreampy's criterion never above R's by more than 1e-13, and R's above
dreampy's by up to 1.9e-7, in the model with two random effects, where lmer
stops a little short for some genes. Those genes are why the variance
parameters themselves are not compared at a tolerance.

Not covered here: AnnData input; precision weights given to the first fit; a
gene filter; span="auto"; the weights carried into fit_models().

No GitHub issue exists for this reference.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy import fitting

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "dream_reference"
EXPECTED_VARIANCEPARTITION = "1.40.2"
EXPECTED_LME4 = "2.0.6"
EXPECTED_ENVIRONMENT_FILE = "envs/r_reference_0_2_0.yml"

N_GENES = 200
N_SAMPLES = 32
SPAN = 0.5

FORMULAS = {
    "one": "~ condition + (1|donor)",
    "two": "~ condition + (1|donor) + (1|batch)",
}
GROUPINGS = {"one": ("donor",), "two": ("donor", "batch")}
REML_OF = {"REML": True, "ML": False}
RUNS = [(config, estimator) for config in FORMULAS for estimator in REML_OF]
THETAS = [
    (config, estimator, grouping) for config, estimator in RUNS for grouping in GROUPINGS[config]
]

# Relative tolerances. The weights have the tolerance of the other weights
# references. The residual standard deviation of the first fit has the same,
# because it depends on where each optimiser stops.
TOL_WEIGHTS = 1e-4
TOL_SIGMA = 1e-4
TOL_AMEAN = 1e-10
# dreampy's criterion may exceed R's by rounding only.
TOL_CRITERION = 1e-9
# R reports a variance parameter that the data put at zero as a small number.
SMALL_THETA = 1e-3


# ---------------------------------------------------------------------------
# The reference
# ---------------------------------------------------------------------------


def _read(name, **kwargs):
    return pd.read_csv(REFERENCE_DIR / f"reml_weights_{name}.csv", **kwargs)


@pytest.fixture(scope="module")
def reference():
    counts = _read("counts", index_col=0)
    log2cpm = _read("log2cpm", index_col=0)
    metadata = _read("metadata", index_col=0)
    weights = _read("weights")
    first_fit = _read("first_fit")
    genes = list(log2cpm.index)
    samples = list(log2cpm.columns)
    by_run = {}
    first_by_run = {}
    for config, estimator in RUNS:
        block = weights[(weights["config"] == config) & (weights["estimator"] == estimator)]
        block = block.set_index("gene").drop(columns=["config", "estimator"])
        by_run[(config, estimator)] = block.loc[genes, samples].to_numpy(dtype=float)
        rows = first_fit[(first_fit["config"] == config) & (first_fit["estimator"] == estimator)]
        first_by_run[(config, estimator)] = rows.set_index("gene").loc[genes]
    return {
        "counts": counts.loc[genes, samples].to_numpy(dtype=float),
        "log2cpm": log2cpm.to_numpy(dtype=float),
        "metadata": metadata.loc[samples],
        "genes": genes,
        "samples": samples,
        "weights": by_run,
        "first_fit": first_by_run,
        "provenance": dict(_read("provenance").to_numpy()),
        "scalars": dict(_read("scalars").to_numpy()),
    }


def _estimate(reference, config, **settings):
    metadata = reference["metadata"]
    return dp.estimate_weights(
        reference["log2cpm"],
        FORMULAS[config],
        metadata[["donor", "batch", "condition"]],
        metadata["lib_size"].to_numpy(dtype=float),
        norm_factors=metadata["norm_factors"].to_numpy(dtype=float),
        counts=reference["counts"],
        span=SPAN,
        n_jobs=1,
        quiet=True,
        **settings,
    )


@pytest.fixture(scope="module")
def estimated(reference):
    """dreampy's weights and first fits, for each model and each estimator."""
    return {
        (config, estimator): _estimate(reference, config, reml=REML_OF[estimator])
        for config, estimator in RUNS
    }


@pytest.fixture(scope="module")
def estimated_with_reml_left_out(reference):
    return {config: _estimate(reference, config) for config in FORMULAS}


def _largest_relative_difference(values, expected):
    return float(np.max(np.abs(values - expected) / np.abs(expected)))


# ---------------------------------------------------------------------------
# Rule 1: the reference
# ---------------------------------------------------------------------------


def test_reference_was_made_with_the_expected_variancepartition(reference):
    assert reference["provenance"]["variancepartition_version"] == EXPECTED_VARIANCEPARTITION


def test_reference_was_made_with_the_expected_lme4(reference):
    assert reference["provenance"]["lme4_version"] == EXPECTED_LME4


def test_reference_names_its_environment_file(reference):
    assert reference["provenance"]["environment_file"] == EXPECTED_ENVIRONMENT_FILE


def test_reference_has_the_expected_genes_and_samples(reference):
    assert reference["log2cpm"].shape == (N_GENES, N_SAMPLES)
    assert reference["counts"].shape == (N_GENES, N_SAMPLES)


def test_reference_span_is_the_one_used_here(reference):
    assert float(reference["provenance"]["span"]) == SPAN


def test_reference_response_is_log2_counts_per_million_of_the_counts(reference):
    """The response is what dreampy's own formula gives from R's counts."""
    metadata = reference["metadata"]
    effective = metadata["lib_size"].to_numpy(dtype=float) * metadata["norm_factors"].to_numpy(
        dtype=float
    )
    expected = np.log2((reference["counts"] + 0.5) / (effective + 1.0) * 1e6)
    np.testing.assert_allclose(reference["log2cpm"], expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize(("config", "estimator"), RUNS)
def test_reference_first_fits_are_of_the_estimator_named(reference, config, estimator):
    is_reml = reference["first_fit"][(config, estimator)]["is_reml"].to_numpy(dtype=bool)
    assert np.all(is_reml == REML_OF[estimator])


@pytest.mark.parametrize("config", list(FORMULAS))
def test_reference_weights_differ_between_the_two_estimators(reference, config):
    """Without this, agreeing with one set would say nothing about the other."""
    difference = _largest_relative_difference(
        reference["weights"][(config, "REML")], reference["weights"][(config, "ML")]
    )
    assert difference > 100 * TOL_WEIGHTS


# ---------------------------------------------------------------------------
# Rule 2: the weights
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("config", "estimator"), RUNS)
def test_every_gene_has_weights(estimated, config, estimator):
    weights, info = estimated[(config, estimator)]
    assert weights.shape == (N_GENES, N_SAMPLES)
    assert not np.any(info["no_weights"])
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0)


@pytest.mark.parametrize(("config", "estimator"), RUNS)
def test_every_first_fit_converged(estimated, config, estimator):
    _weights, info = estimated[(config, estimator)]
    assert np.all(info["converged"])


@pytest.mark.parametrize(("config", "estimator"), RUNS)
def test_weights_agree_with_r(reference, estimated, config, estimator):
    weights, _info = estimated[(config, estimator)]
    np.testing.assert_allclose(weights, reference["weights"][(config, estimator)], rtol=TOL_WEIGHTS)


@pytest.mark.parametrize("config", list(FORMULAS))
def test_weights_differ_between_the_two_estimators(estimated, config):
    reml_weights, _ = estimated[(config, "REML")]
    ml_weights, _ = estimated[(config, "ML")]
    assert _largest_relative_difference(reml_weights, ml_weights) > 100 * TOL_WEIGHTS


# ---------------------------------------------------------------------------
# Rule 3: the default
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("config", list(FORMULAS))
def test_reml_left_out_gives_the_weights_of_reml_true(
    estimated, estimated_with_reml_left_out, config
):
    left_out, _ = estimated_with_reml_left_out[config]
    as_reml, _ = estimated[(config, "REML")]
    np.testing.assert_array_equal(left_out, as_reml)


@pytest.mark.parametrize("config", list(FORMULAS))
def test_reml_left_out_agrees_with_r_under_reml(reference, estimated_with_reml_left_out, config):
    left_out, _ = estimated_with_reml_left_out[config]
    np.testing.assert_allclose(left_out, reference["weights"][(config, "REML")], rtol=TOL_WEIGHTS)


@pytest.mark.parametrize("config", list(FORMULAS))
def test_reml_left_out_does_not_agree_with_r_under_ml(
    reference, estimated_with_reml_left_out, config
):
    left_out, _ = estimated_with_reml_left_out[config]
    difference = _largest_relative_difference(left_out, reference["weights"][(config, "ML")])
    assert difference > 100 * TOL_WEIGHTS


# ---------------------------------------------------------------------------
# Rule 4: the first fits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("config", "estimator"), RUNS)
def test_mean_of_the_response_agrees_with_r(reference, estimated, config, estimator):
    _weights, info = estimated[(config, estimator)]
    expected = reference["first_fit"][(config, estimator)]["amean"].to_numpy(dtype=float)
    np.testing.assert_allclose(np.asarray(info["Amean"], dtype=float), expected, rtol=TOL_AMEAN)


@pytest.mark.parametrize(("config", "estimator"), RUNS)
def test_residual_standard_deviation_of_the_first_fit_agrees_with_r(
    reference, estimated, config, estimator
):
    _weights, info = estimated[(config, estimator)]
    expected = reference["first_fit"][(config, estimator)]["sigma"].to_numpy(dtype=float)
    np.testing.assert_allclose(np.asarray(info["sigma"], dtype=float), expected, rtol=TOL_SIGMA)


# ---------------------------------------------------------------------------
# Rule 5: dreampy's point is no worse than R's
# ---------------------------------------------------------------------------


def _thetas(reference, estimated, config, estimator):
    """The variance parameters of dreampy and of R, genes by grouping variables."""
    _weights, info = estimated[(config, estimator)]
    first = reference["first_fit"][(config, estimator)]
    ours = np.column_stack(
        [np.asarray(info["theta"][grouping], dtype=float) for grouping in GROUPINGS[config]]
    )
    theirs = np.column_stack(
        [first[f"theta_{grouping}"].to_numpy(dtype=float) for grouping in GROUPINGS[config]]
    )
    return ours, theirs


@pytest.mark.parametrize(("config", "estimator"), RUNS)
def test_first_fit_is_no_worse_than_r_on_the_criterion(reference, estimated, config, estimator):
    design = dp.build_design(
        FORMULAS[config], reference["metadata"][["donor", "batch", "condition"]]
    )
    assert tuple(design.grouping_names) == GROUPINGS[config]
    X = np.asarray(design.X, dtype=float)
    Z = np.asarray(design.Z, dtype=float)
    blocks = list(design.block_sizes)
    unit_weights = np.ones(N_SAMPLES)
    ours, theirs = _thetas(reference, estimated, config, estimator)
    assert np.all(np.isfinite(ours))
    assert np.all(np.isfinite(theirs))

    def criterion(theta, gene):
        return fitting.profile_loglik(
            theta, reference["log2cpm"][gene], X, Z, unit_weights, blocks, reml=REML_OF[estimator]
        ).deviance

    excess = np.array(
        [criterion(ours[gene], gene) - criterion(theirs[gene], gene) for gene in range(N_GENES)]
    )
    worst = int(np.argmax(excess))
    assert excess[worst] <= TOL_CRITERION, (
        f"{reference['genes'][worst]}: dreampy's criterion is {excess[worst]:.3e} above R's"
    )


# ---------------------------------------------------------------------------
# Rule 6: the boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("config", "estimator", "grouping"), THETAS)
def test_reference_has_genes_at_zero_and_genes_away_from_it(reference, config, estimator, grouping):
    """Both tests below need genes of each kind to say anything."""
    theirs = reference["first_fit"][(config, estimator)][f"theta_{grouping}"].to_numpy(dtype=float)
    assert np.sum(theirs == 0) >= 10
    assert np.sum(theirs > SMALL_THETA) >= 10


@pytest.mark.parametrize(("config", "estimator", "grouping"), THETAS)
def test_a_variance_parameter_r_puts_at_zero_is_at_zero(
    reference, estimated, config, estimator, grouping
):
    ours, theirs = _thetas(reference, estimated, config, estimator)
    column = GROUPINGS[config].index(grouping)
    at_zero_in_r = theirs[:, column] == 0
    np.testing.assert_array_equal(ours[at_zero_in_r, column], 0.0)


@pytest.mark.parametrize(("config", "estimator", "grouping"), THETAS)
def test_where_dreampy_is_at_zero_r_is_small(reference, estimated, config, estimator, grouping):
    ours, theirs = _thetas(reference, estimated, config, estimator)
    column = GROUPINGS[config].index(grouping)
    at_zero = ours[:, column] == 0
    assert np.all(theirs[at_zero, column] < SMALL_THETA)


@pytest.mark.parametrize(("config", "estimator", "grouping"), THETAS)
def test_where_r_is_away_from_zero_so_is_dreampy(reference, estimated, config, estimator, grouping):
    ours, theirs = _thetas(reference, estimated, config, estimator)
    column = GROUPINGS[config].index(grouping)
    away_in_r = theirs[:, column] > SMALL_THETA
    assert np.all(ours[away_in_r, column] > 0)
