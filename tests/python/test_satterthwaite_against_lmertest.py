"""
Satterthwaite degrees of freedom compared with lmerTest, at R's own estimates.

The other reference tests fit each gene with dreampy and compare the result
with R. A difference there can come from the fit, which stops where the
optimiser stops, or from the degrees-of-freedom calculation. This file takes
the fit out of the comparison. For each gene of two references it gives
dreampy's Satterthwaite function the variance parameters that R estimated,
theta and sigma, and compares the degrees of freedom with R's. What is left
is the calculation alone.

The calculation is

    df = 2 V^2 / (g' A g)

for each coefficient, with V the variance of the coefficient, g its gradient
in the variance parameters, and A twice the inverse of the Hessian of the
deviance in those parameters. lmerTest takes g and the Hessian numerically,
with numDeriv's Richardson extrapolation: a central difference at four step
sizes, each half the last, combined so that the leading error terms cancel.
dreampy 0.1.2 took a single central difference with a step of 1e-4. On most
genes the two agree to about 1e-6, which is the rounding noise of the single
difference. On a gene whose deviance is nearly flat in a variance parameter
they do not: the single difference is 0.3% and 0.8% from R on the one such
gene here.

The references, both simulated in R and unweighted, 60 genes and 36 samples,
fitted by REML:

    d11   ~ age + (1|donor)                 tests/R/generate_d11_refs.R
    d14   ~ age + (1|donor) + (1|cohort)    tests/R/generate_d14_refs.R

Their provenance, R 4.5.2 with lmerTest 3.2-1 and numDeriv 2016.8-1.1, is
checked by the tests that own them.

Two tolerances, each stated with what was measured when this was written.
With Richardson extrapolation the largest difference from R over the genes
that are not flat is 4e-8, and the result moves by up to 1.4e-8 when the
samples are reordered; the tolerance is 2e-7. The flat gene, gene_052 of
d14, is 1.2e-5 and 3.6e-5 from R and moves by 2.4e-6; its tolerance is 1e-4,
and it has tests of its own so that it cannot hide among the others or be
hidden by them.

R applies no limit to the result, and for a gene with every variance
component at zero it returns n - p to about 1e-11, sometimes just above.
dreampy stops at n - p. That difference is far inside the tolerance.

Not covered here: weighted fits and more than 36 samples, for which there is
no reference at R's estimates; the fit itself, which the other reference
tests cover.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy.fitting import compute_satterthwaite_df_from_matrices

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "dream_reference"

REFERENCES = {
    "d11": "~ age + (1|donor)",
    "d14": "~ age + (1|donor) + (1|cohort)",
}
COEFS = ["(Intercept)", "age"]

# The gene of d14 whose deviance is nearly flat in the cohort variance
# parameter. Compared on its own.
FLAT_GENES = {"d11": [], "d14": ["gene_052"]}

RTOL = 2e-7
RTOL_FLAT = 1e-4


def _read(name, index):
    return pd.read_csv(REFERENCE_DIR / name, index_col=index, float_precision="round_trip")


def _degrees_of_freedom(tag):
    """
    dreampy's degrees of freedom at R's estimates, and R's, for every gene.

    Returns two tables, genes by coefficients.
    """
    expression = _read(f"{tag}_expression.csv", "gene")
    metadata = _read(f"{tag}_metadata.csv", "sample")
    fit = _read(f"{tag}_fit.csv", "gene")
    assert list(expression.columns) == list(metadata.index)

    design = dp.build_design(REFERENCES[tag], metadata)
    assert list(design.coef_names) == COEFS
    X = np.asarray(design.X, dtype=float)
    Z = np.asarray(design.Z, dtype=float)
    block_sizes = list(design.block_sizes)
    weights = np.ones(X.shape[0])

    ours = {}
    for gene in fit.index:
        sigma = float(fit.loc[gene, "sigma"])
        # theta is the standard deviation of a random effect over sigma
        theta = np.array(
            [np.sqrt(fit.loc[gene, f"varcomp_{name}"]) / sigma for name in design.grouping_names]
        )
        ours[gene] = compute_satterthwaite_df_from_matrices(
            expression.loc[gene].to_numpy(dtype=float),
            X,
            Z,
            weights,
            block_sizes,
            theta,
            sigma,
            reml=True,
        )
    ours = pd.DataFrame.from_dict(ours, orient="index", columns=COEFS)
    theirs = fit[[f"df_residual_{coef}" for coef in COEFS]].set_axis(COEFS, axis=1)
    return ours, theirs


@pytest.fixture(scope="module", params=list(REFERENCES))
def comparison(request):
    """The relative difference from R, genes by coefficients, of one reference."""
    tag = request.param
    ours, theirs = _degrees_of_freedom(tag)
    return {"tag": tag, "relative": (ours / theirs - 1.0).abs(), "ours": ours, "theirs": theirs}


@pytest.fixture(scope="module")
def flat_gene():
    """The relative difference from R for the flat gene of d14."""
    ours, theirs = _degrees_of_freedom("d14")
    gene = FLAT_GENES["d14"][0]
    return (ours.loc[gene] / theirs.loc[gene] - 1.0).abs()


def test_reference_is_complete(comparison):
    """Sixty genes, a finite value from R and from dreampy for each."""
    assert comparison["relative"].shape == (60, len(COEFS))
    assert np.isfinite(comparison["theirs"].to_numpy()).all()
    assert np.isfinite(comparison["ours"].to_numpy()).all()


@pytest.mark.parametrize("coef", COEFS)
def test_degrees_of_freedom_agree_with_lmertest(comparison, coef):
    """Every gene that is not flat is within RTOL of R."""
    relative = comparison["relative"][coef].drop(FLAT_GENES[comparison["tag"]])
    beyond = relative[relative > RTOL].sort_values(ascending=False)
    assert beyond.empty, (
        f"{comparison['tag']}, {coef}: {len(beyond)} of {len(relative)} genes differ from "
        f"lmerTest by more than {RTOL:g}; the largest:\n{beyond.head(5).to_string()}"
    )


@pytest.mark.parametrize("coef", COEFS)
def test_flat_gene_agrees_with_lmertest(flat_gene, coef):
    """The gene on a nearly flat deviance is within RTOL_FLAT of R."""
    assert flat_gene[coef] <= RTOL_FLAT, (
        f"gene_052, {coef}: differs from lmerTest by {flat_gene[coef]:.2e}, more than {RTOL_FLAT:g}"
    )
