"""
Kenward-Roger fits with contrasts compared with dream: the five
Kenward-Roger configurations of the Design D reference.

The reference is written by tests/R/generate_design_d_refs.R. These
configurations are fitted to 18 of its 36 samples: 6 donors with one sample
at each of three stages, an age for each donor, and a batch crossed with
donor. Each is one call of dream with ddf = "Kenward-Roger" and contrasts,
and then eBayes.

    one_kr_unweighted    ~ stage + age + (1|donor)
    one_kr_weighted      ~ stage + age + (1|donor), with the weights
    two_kr_unweighted    ~ stage + age + (1|donor) + (1|batch)
    one_kr_months        ~ stage + age_months + (1|donor)
    one_kr_collinear     ~ age + age_shadow + (1|donor), 40 genes

The first four have the contrasts late_vs_early, disease_vs_control and
late_vs_ten_years (stagelate - 10 * age, or - 120 * age_months); the last
has age_sum and age_difference. R names a coefficient stageearly where
dreampy names it stage_early.

What R does, and where dreampy differs on purpose. dream leaves
Kenward-Roger for Satterthwaite when the adjusted covariance matrix, in the
units of the data, has kappa above 1e6 or an eigenvalue at or below 1e-8.
That depends on the units of a covariate. dreampy leaves it when the
correlation matrix of the adjusted covariance has a condition number above
1e6, which does not.

- For the first three configurations both keep Kenward-Roger for every
  gene, and everything is compared.
- one_kr_collinear: age_shadow is age plus a little noise. Both rules leave
  Kenward-Roger for all 40 genes (the reference records a condition number
  of the correlation matrix of 1.5e6 to 1.5e7), and both report the
  unadjusted standard errors and Satterthwaite degrees of freedom.
- one_kr_months is one_kr_unweighted with age in months. R keeps
  Kenward-Roger for all 200 genes in years and leaves it for all 200 in
  months. dreampy keeps it in both, so its fit in months is compared with
  R's fit in years, which is the same model, and not with R's in months.

Three kinds of comparison.

1. At R's own estimates: dreampy's functions are given the theta and sigma
   lmer estimated, so the fit has no part. The adjusted covariance matrix
   against pbkrtest's vcovAdj, entry by entry; the unscaled standard
   deviation and the degrees of freedom of the seven tested columns; the
   method each rule chooses. Measured when this was written: 6e-13 for the
   degrees of freedom, 3e-14 for the standard deviations. Tolerance 1e-9.
   For one_kr_collinear the unadjusted standard deviations agree to 8e-10
   and the Satterthwaite degrees of freedom to 2.3e-4: that design is
   ill-conditioned by construction, at about 1e7, and the Satterthwaite
   calculation differences a Hessian numerically. Tolerances 1e-7 and 1e-3.

2. Fit against fit, through fit_models and ebayes. The optimiser is part of
   this, and the tolerances are those of the other fit-against-fit
   references of the suite. A failure names the genes and gives R's theta
   for each.

   One number is past its tolerance and is named below: the prior degrees
   of freedom of one_kr_collinear, 40.690 in dreampy and 40.702 in R, which
   is 3.0e-4 apart where the tolerance is 1e-4. The fits are not the cause:
   given R's own residual variances and residual degrees of freedom,
   dreampy's squeezeVar returns 40.690. limma estimates the prior degrees
   of freedom d, where the residual degrees of freedom differ between
   genes, by a search over d / (2 + d) with R's optimize at its default
   tolerance, 1.2e-4 (fitFDistUnequalDF1, limma 3.66.0); dreampy searches
   to 1e-10. R's value is 1.4e-5 from dreampy's in that variable, inside
   its own tolerance, and the function being minimised is 1.0e-7 higher
   there. The same holds in the other configurations (1e-6 to 1.2e-5), but
   a miss in d / (2 + d) is a larger share of d the larger d is, and only
   here, with 40 genes much alike, is d as large as 40. It is left out of
   the comparison at 1e-4 and has tests of its own, as have all four
   configurations: that the two are within limma's tolerance of each other
   in the variable limma searches, and that dreampy's is not the worse
   point.

3. dreampy against itself: the fit in months against the fit in years.

Not compared: the p-value and log-odds of R's fit in months, which follow
from the method R chose there.
"""

import functools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import digamma, gammaln, polygamma

import dreampy as dp
from dreampy import fitting
from dreampy import kenward_roger as kr
from dreampy.ebayes import squeezeVar
from dreampy.fitting import compute_satterthwaite_df_from_matrices

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "dream_reference"

R_NAMES = {"stageearly": "stage_early", "stagelate": "stage_late"}

YEARS = {
    "late_vs_early": "stage_late - stage_early",
    "disease_vs_control": "(stage_early + stage_late) / 2",
    "late_vs_ten_years": "stage_late - 10 * age",
}
MONTHS = {**YEARS, "late_vs_ten_years": "stage_late - 120 * age_months"}
COLLINEAR = {"age_sum": "age + age_shadow", "age_difference": "age - age_shadow"}

# configuration: formula, weighted, contrasts, number of genes
CONFIGURATIONS = {
    "one_kr_unweighted": ("~ stage + age + (1|donor)", False, YEARS, 200),
    "one_kr_weighted": ("~ stage + age + (1|donor)", True, YEARS, 200),
    "two_kr_unweighted": ("~ stage + age + (1|donor) + (1|batch)", False, YEARS, 200),
    "one_kr_months": ("~ stage + age_months + (1|donor)", False, MONTHS, 200),
    "one_kr_collinear": ("~ age + age_shadow + (1|donor)", False, COLLINEAR, 40),
}
# both rules keep Kenward-Roger for every gene
KEPT = ["one_kr_unweighted", "one_kr_weighted", "two_kr_unweighted"]
# dreampy keeps Kenward-Roger for every gene
KEPT_BY_DREAMPY = [*KEPT, "one_kr_months"]

N_SAMPLES = 18
KINDS = ["contrast", "coefficient"]

ILL_CONDITIONED_LABEL = "Satterthwaite (KR fallback: ill-conditioned adjusted covariance)"

# reference column: field of the fit, for the per-column quantities
FIELDS = {
    "estimate": "coefficients",
    "stdev_unscaled": "stdev_unscaled",
    "df_residual": "df_resid_test",
    "df_total": "df_total",
    "t": "t",
    "p_value": "p_value",
    "lods": "lods",
}
PER_GENE = {"sigma": "sigma", "rdf": "df_resid_eb", "s2_post": "s2_post"}

# At R's estimates
RTOL_AT_R_ESTIMATES = 1e-9
RTOL_UNADJUSTED_WHERE_COLLINEAR = 1e-7
RTOL_SATTERTHWAITE_WHERE_COLLINEAR = 1e-3

# Fit against fit, as in test_design_d_against_dream.py
FIT_AGAINST_FIT = {
    "estimate": dict(rtol=5e-5, atol=2e-4),
    "stdev_unscaled": dict(rtol=1e-3),
    "df_residual": dict(rtol=5e-3),
    "df_total": dict(rtol=5e-3),
    "t": dict(rtol=5e-4, atol=1e-3),
    "p_value": dict(rtol=1e-3, atol=1e-6),
    "lods": dict(rtol=1.5e-3, atol=1e-3),
    "sigma": dict(rtol=5e-4),
    "rdf": dict(rtol=1e-4),
    "s2_post": dict(rtol=1e-3),
    "s2_prior": dict(rtol=1e-4),
    "df_prior": dict(rtol=1e-4),
}

# Where limma's search for the prior degrees of freedom stopped far enough
# from the optimum to pass the tolerance: see the head of this file.
LIMMA_STOPPED_SHORT = [("one_kr_collinear", "df_prior")]
# The default tolerance of R's optimize, in the variable limma searches
TOLERANCE_OF_OPTIMIZE_IN_R = float(np.finfo(float).eps ** 0.25)

needs_kenward_roger = pytest.mark.skipif(
    not fitting.KENWARD_ROGER_AVAILABLE, reason="the Kenward-Roger module is not available"
)
pytestmark = needs_kenward_roger


# =============================================================================
# The reference
# =============================================================================


@functools.cache
def _read(name, index=None):
    return pd.read_csv(
        REFERENCE_DIR / f"design_d_{name}.csv", index_col=index, float_precision="round_trip"
    )


def _quietly(function, *args, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **settings)


@functools.cache
def _small():
    """The metadata of the 18 samples, and the expression and weights on them."""
    metadata = _read("metadata", 0)
    metadata = metadata[metadata["in_small"].astype(bool)]
    samples = list(metadata.index)
    return _read("expression", 0)[samples], _read("weights", 0)[samples], metadata


def _genes(configuration):
    return list(_small()[0].index[: CONFIGURATIONS[configuration][3]])


def _per_gene(configuration):
    table = _read("gene")
    table = table[table["configuration"] == configuration].set_index("gene")
    return table.loc[_genes(configuration)]


def _scalar(configuration, key):
    scalars = _read("scalars")
    row = scalars[(scalars["configuration"] == configuration) & (scalars["key"] == key)]
    assert len(row) == 1, f"{configuration}, {key}: {len(row)} rows in the reference"
    return float(row["value"].iloc[0])


def _columns(configuration):
    """The tested columns of a configuration under dreampy's names: contrasts, coefficients."""
    formula, _weighted, contrasts, _n = CONFIGURATIONS[configuration]
    design = _quietly(dp.build_design, formula, _small()[2])
    return list(contrasts), list(design.coef_names)


def _reference(configuration, quantity, kind=None):
    """R's values of one quantity, genes by columns, under dreampy's names."""
    table = _read("fit")
    rows = table[table["configuration"] == configuration]
    if kind is not None:
        rows = rows[rows["kind"] == kind]
    wide = rows.pivot(index="gene", columns="column", values=quantity).rename(columns=R_NAMES)
    contrasts, coefficients = _columns(configuration)
    names = {"contrast": contrasts, "coefficient": coefficients, None: contrasts + coefficients}
    return wide.loc[_genes(configuration), names[kind]]


def _assert_close(ours, theirs, what, rtol, atol=0.0, configuration=None):
    """Every entry within atol + rtol * |R's|; a failure names the worst genes."""
    assert list(ours.columns) == list(theirs.columns), (
        f"{what}: columns {list(ours.columns)} against R's {list(theirs.columns)}"
    )
    theirs = theirs.loc[ours.index]
    a, b = ours.to_numpy(dtype=float), theirs.to_numpy(dtype=float)
    assert np.isfinite(b).all(), f"{what}: the reference is not finite"
    assert np.isfinite(a).all(), f"{what}: {int((~np.isfinite(a)).sum())} values are not finite"
    excess = pd.DataFrame(np.abs(a - b) - (atol + rtol * np.abs(b)), ours.index, ours.columns)
    beyond = excess.max(axis=1)
    beyond = beyond[beyond > 0].sort_values(ascending=False)
    if beyond.empty:
        return
    worst = pd.DataFrame(
        {
            "column": excess.loc[beyond.index].idxmax(axis=1),
            "dreampy": [ours.loc[g, excess.loc[g].idxmax()] for g in beyond.index],
            "R": [theirs.loc[g, excess.loc[g].idxmax()] for g in beyond.index],
        }
    )
    if configuration is not None:
        thetas = _per_gene(configuration)[["theta_donor", "theta_batch"]]
        worst = worst.join(thetas.loc[beyond.index].dropna(axis=1, how="all").add_prefix("R "))
    raise AssertionError(
        f"{what}: {len(beyond)} of {len(ours)} genes are beyond rtol {rtol:g}, atol {atol:g}; "
        f"the furthest:\n{worst.head(8).to_string()}"
    )


# =============================================================================
# The reference is the one this file was written against
# =============================================================================


@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_the_reference_has_every_tested_column_of_every_gene(configuration):
    contrasts, coefficients = _columns(configuration)
    theirs = _reference(configuration, "df_residual")
    assert theirs.shape == (CONFIGURATIONS[configuration][3], len(contrasts) + len(coefficients))
    assert np.isfinite(theirs.to_numpy()).all()


@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_the_reference_was_fitted_to_eighteen_samples(configuration):
    assert _scalar(configuration, "n_samples") == N_SAMPLES
    assert _small()[0].shape[1] == N_SAMPLES


@pytest.mark.parametrize("configuration", KEPT)
def test_dream_kept_kenward_roger_for_every_gene(configuration):
    assert set(_per_gene(configuration)["kr_matrix_dream_used"]) == {"adjusted"}


@pytest.mark.parametrize("configuration", ["one_kr_months", "one_kr_collinear"])
def test_dream_left_kenward_roger_for_every_gene(configuration):
    assert set(_per_gene(configuration)["kr_matrix_dream_used"]) == {"unadjusted"}


def test_in_months_dream_left_it_for_the_units_and_not_for_the_matrix():
    # the condition number of the correlation matrix is the same in both units
    months = _per_gene("one_kr_months")["kr_cond2_correlation"].to_numpy()
    years = _per_gene("one_kr_unweighted")["kr_cond2_correlation"].to_numpy()
    np.testing.assert_allclose(months, years, rtol=1e-6)
    assert months.max() < 100


def test_the_collinear_design_is_past_the_limit_of_dreampy_for_every_gene():
    assert _per_gene("one_kr_collinear")["kr_cond2_correlation"].min() > 1e6


# =============================================================================
# 1. At R's own estimates
# =============================================================================


@functools.cache
def _design(configuration):
    formula, weighted, contrasts, _n = CONFIGURATIONS[configuration]
    design = _quietly(dp.build_design, formula, _small()[2])
    frame = _quietly(dp.make_contrasts, design, contrasts=contrasts)
    assert list(frame.columns) == list(contrasts)
    X = np.asarray(design.X, dtype=float)
    Z = np.asarray(design.Z, dtype=float)
    Z_blocks, start = [], 0
    for size in design.block_sizes:
        Z_blocks.append(Z[:, start : start + size])
        start += size
    return {
        "X": X,
        "Z": Z,
        "Z_blocks": Z_blocks,
        "block_sizes": list(design.block_sizes),
        "grouping_names": list(design.grouping_names),
        "coef_names": list(design.coef_names),
        "rows": np.vstack([frame.to_numpy(dtype=float).T, np.eye(len(design.coef_names))]),
        "weighted": weighted,
    }


def _inputs(configuration, gene, estimates_of=None):
    """
    The weights as dream hands them to lmer, and lmer's theta and sigma: those
    of the configuration itself, or of another fit of the same genes.
    """
    design = _design(configuration)
    estimates = _per_gene(estimates_of or configuration)
    weights = np.ones(N_SAMPLES)
    if design["weighted"]:
        weights = _small()[1].loc[gene].to_numpy(dtype=float)
    theta = np.array([estimates.loc[gene, f"theta_{g}"] for g in design["grouping_names"]])
    return weights / weights.mean(), theta, float(estimates.loc[gene, "lmer_sigma"])


@functools.cache
def _at_r_estimates(configuration, gene, estimates_of=None):
    """The unadjusted covariance, the adjustment for the tested rows, and sigma."""
    design = _design(configuration)
    weights, theta, sigma = _inputs(configuration, gene, estimates_of)
    unadjusted = kr.compute_vcov_beta_from_fit(
        X=design["X"], Z_blocks=design["Z_blocks"], theta=theta, sigma_e=sigma, weights=weights
    )
    adjustment = kr.compute_kr_adjustment(
        theta=theta,
        sigma_e=sigma,
        vcov_beta=unadjusted,
        X=design["X"],
        Z_blocks=design["Z_blocks"],
        weights=weights,
        reml=True,
        hypotheses=design["rows"],
    )
    return unadjusted, adjustment, sigma


def _table(configuration, per_gene):
    """A table, genes by tested columns, of what per_gene returns for each gene."""
    contrasts, coefficients = _columns(configuration)
    values = {gene: per_gene(gene) for gene in _genes(configuration)}
    return pd.DataFrame.from_dict(values, orient="index", columns=contrasts + coefficients)


@functools.cache
def _df_at_r_estimates(configuration, estimates_of=None):
    return _table(
        configuration, lambda gene: _at_r_estimates(configuration, gene, estimates_of)[1].df
    )


@functools.cache
def _stdev_at_r_estimates(configuration, adjusted=True, estimates_of=None):
    rows = _design(configuration)["rows"]

    def stdev(gene):
        unadjusted, adjustment, sigma = _at_r_estimates(configuration, gene, estimates_of)
        matrix = adjustment.vcov_adj if adjusted else unadjusted
        return np.sqrt(np.einsum("ri,ij,rj->r", rows, matrix, rows)) / sigma

    return _table(configuration, stdev)


@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_at_r_estimates_dreampy_keeps_kenward_roger_where_its_rule_says(configuration):
    # for every gene of every configuration: kept where the condition number
    # of the correlation matrix that R recorded is within the limit
    recorded = _per_gene(configuration)["kr_cond2_correlation"]
    kept = pd.Series(
        {g: _at_r_estimates(configuration, g)[1].success for g in _genes(configuration)}
    )
    pd.testing.assert_series_equal(kept, recorded <= 1e6, check_names=False)


@pytest.mark.parametrize("configuration", KEPT_BY_DREAMPY)
def test_at_r_estimates_every_gene_keeps_the_adjustment(configuration):
    assert all(_at_r_estimates(configuration, g)[1].success for g in _genes(configuration))


def test_at_r_estimates_every_gene_of_the_collinear_design_falls_back():
    adjustments = [_at_r_estimates("one_kr_collinear", g)[1] for g in _genes("one_kr_collinear")]
    assert not any(a.success for a in adjustments)
    assert {a.fallback_reason for a in adjustments} == {"ill-conditioned adjusted covariance"}


@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_at_r_estimates_the_condition_number_is_the_one_r_recorded(configuration):
    # of the correlation matrix of pbkrtest's adjusted covariance, here
    # computed from dreampy's adjusted covariance before the rule is applied
    design = _design(configuration)
    ours = {}
    for gene in _genes(configuration):
        weights, theta, sigma = _inputs(configuration, gene)
        unadjusted = kr.compute_vcov_beta_from_fit(
            X=design["X"], Z_blocks=design["Z_blocks"], theta=theta, sigma_e=sigma, weights=weights
        )
        sigma_g = kr.get_sigma_g(design["Z_blocks"], theta, sigma, weights)
        adjusted = kr.vcov_adj(unadjusted, design["X"], sigma_g.Sigma, sigma_g.G)[0]
        ours[gene] = kr.condition_of_correlation(adjusted)
    recorded = _per_gene(configuration)["kr_cond2_correlation"]
    # an ill-conditioned matrix has an ill-determined condition number
    rtol = 1e-2 if configuration == "one_kr_collinear" else 1e-6
    np.testing.assert_allclose(pd.Series(ours).loc[recorded.index], recorded, rtol=rtol)


def _reference_covariance(configuration, kind):
    """R's covariance matrices: genes by 'a|b' entries of the upper triangle."""
    table = _read("cov")
    rows = table[(table["configuration"] == configuration) & (table["kind"] == kind)]
    return rows.set_index("gene").drop(columns=["configuration", "kind"]).dropna(axis=1, how="all")


@pytest.mark.parametrize("kind", ["vcov", "vcov_adj"])
@pytest.mark.parametrize("configuration", KEPT_BY_DREAMPY)
def test_at_r_estimates_the_covariance_matrix_is_that_of_r(configuration, kind):
    # vcov is lme4's, vcov_adj is pbkrtest's vcovAdj. Each entry is compared
    # on the scale of the two standard deviations it belongs to, so that an
    # entry that is zero in a balanced design is compared as well.
    theirs = _reference_covariance(configuration, kind)
    names = _design(configuration)["coef_names"]
    r_names = {v: k for k, v in R_NAMES.items()}
    position = {r_names.get(name, name): i for i, name in enumerate(names)}
    assert theirs.shape[1] == len(names) * (len(names) + 1) // 2
    worst = 0.0
    for gene in _genes(configuration):
        unadjusted, adjustment, _sigma = _at_r_estimates(configuration, gene)
        ours = adjustment.vcov_adj if kind == "vcov_adj" else unadjusted
        scale = np.sqrt(np.diag(ours))
        for entry, value in theirs.loc[gene].items():
            a, b = (position[name] for name in entry.split("|"))
            worst = max(worst, abs(ours[a, b] - value) / (scale[a] * scale[b]))
    assert worst < RTOL_AT_R_ESTIMATES, f"largest scaled difference {worst:.3g}"


def test_at_r_estimates_the_adjustment_changes_the_matrix_where_there_are_weights():
    # so that the comparison above is of an adjusted matrix
    largest = 0.0
    for gene in _genes("one_kr_weighted"):
        unadjusted, adjustment, _sigma = _at_r_estimates("one_kr_weighted", gene)
        largest = max(
            largest, np.max(np.abs(np.diag(adjustment.vcov_adj) / np.diag(unadjusted) - 1))
        )
    assert largest > 0.05


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("configuration", KEPT)
def test_at_r_estimates_the_degrees_of_freedom_agree_with_dream(configuration, kind):
    names = _reference(configuration, "df_residual", kind).columns
    _assert_close(
        _df_at_r_estimates(configuration)[names],
        _reference(configuration, "df_residual", kind),
        f"{configuration}, Kenward-Roger degrees of freedom of each {kind} at R's estimates",
        rtol=RTOL_AT_R_ESTIMATES,
        configuration=configuration,
    )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("configuration", KEPT)
def test_at_r_estimates_the_adjusted_standard_deviations_agree_with_dream(configuration, kind):
    names = _reference(configuration, "stdev_unscaled", kind).columns
    _assert_close(
        _stdev_at_r_estimates(configuration)[names],
        _reference(configuration, "stdev_unscaled", kind),
        f"{configuration}, adjusted standard deviation of each {kind} at R's estimates",
        rtol=RTOL_AT_R_ESTIMATES,
        configuration=configuration,
    )


def _years_as_months(table):
    """R's table for the fit in years, with the age column named as in months."""
    return table.rename(columns={"age": "age_months"})


# The design in months, at the theta and sigma of R's fit in years. lmer's
# two fits of this one model stop a little apart, by up to 8e-6 in theta, so
# R's own estimates in months would not reproduce R's numbers in years.
IN_YEARS = "one_kr_unweighted"


@pytest.mark.parametrize("kind", KINDS)
def test_at_r_estimates_in_months_the_degrees_of_freedom_are_those_of_r_in_years(kind):
    theirs = _years_as_months(_reference("one_kr_unweighted", "df_residual", kind))
    _assert_close(
        _df_at_r_estimates("one_kr_months", estimates_of=IN_YEARS)[theirs.columns],
        theirs,
        f"one_kr_months, Kenward-Roger degrees of freedom of each {kind} against R in years",
        rtol=RTOL_AT_R_ESTIMATES,
        configuration="one_kr_months",
    )


@pytest.mark.parametrize("kind", KINDS)
def test_at_r_estimates_in_months_the_standard_deviations_are_those_of_r_in_years(kind):
    # a month is a twelfth of a year, so the coefficient of age in months and
    # its standard deviation are a twelfth of those in years
    theirs = _years_as_months(_reference("one_kr_unweighted", "stdev_unscaled", kind))
    if kind == "coefficient":
        theirs = theirs.assign(age_months=theirs["age_months"] / 12.0)
    _assert_close(
        _stdev_at_r_estimates("one_kr_months", estimates_of=IN_YEARS)[theirs.columns],
        theirs,
        f"one_kr_months, adjusted standard deviation of each {kind} against R in years",
        rtol=RTOL_AT_R_ESTIMATES,
        configuration="one_kr_months",
    )


def test_r_in_months_has_other_degrees_of_freedom_than_r_in_years():
    # what dreampy does not follow: up to 10 apart for a coefficient
    months = _reference("one_kr_months", "df_residual").to_numpy()
    years = _reference("one_kr_unweighted", "df_residual").to_numpy()
    assert np.max(np.abs(months - years)) > 5


@pytest.mark.parametrize("kind", KINDS)
def test_at_r_estimates_the_collinear_design_has_the_unadjusted_standard_deviations(kind):
    names = _reference("one_kr_collinear", "stdev_unscaled", kind).columns
    _assert_close(
        _stdev_at_r_estimates("one_kr_collinear", adjusted=False)[names],
        _reference("one_kr_collinear", "stdev_unscaled", kind),
        f"one_kr_collinear, unadjusted standard deviation of each {kind} at R's estimates",
        rtol=RTOL_UNADJUSTED_WHERE_COLLINEAR,
        configuration="one_kr_collinear",
    )


@pytest.mark.parametrize("kind", KINDS)
def test_at_r_estimates_the_collinear_design_has_the_satterthwaite_degrees_of_freedom(kind):
    configuration = "one_kr_collinear"
    design = _design(configuration)
    expression = _small()[0]

    def satterthwaite(gene):
        weights, theta, sigma = _inputs(configuration, gene)
        return _quietly(
            compute_satterthwaite_df_from_matrices,
            expression.loc[gene].to_numpy(dtype=float),
            design["X"],
            design["Z"],
            weights,
            design["block_sizes"],
            theta,
            sigma,
            reml=True,
            hypotheses=design["rows"],
        )

    names = _reference(configuration, "df_residual", kind).columns
    _assert_close(
        _table(configuration, satterthwaite)[names],
        _reference(configuration, "df_residual", kind),
        f"{configuration}, Satterthwaite degrees of freedom of each {kind} at R's estimates",
        rtol=RTOL_SATTERTHWAITE_WHERE_COLLINEAR,
        configuration=configuration,
    )


# =============================================================================
# 2. Fit against fit
# =============================================================================


@functools.cache
def _fit(configuration):
    """dreampy's fit of a configuration with its contrasts, after ebayes."""
    formula, weighted, contrasts, _n = CONFIGURATIONS[configuration]
    expression, weights, metadata = _small()
    genes = _genes(configuration)
    fit = _quietly(
        dp.fit_models,
        expression.loc[genes].to_numpy(dtype=float),
        formula,
        metadata,
        weights=weights.loc[genes].to_numpy(dtype=float) if weighted else None,
        gene_names=np.array(genes),
        ddf="Kenward-Roger",
        show_progress=False,
        contrasts=contrasts,
    )
    return _quietly(dp.ebayes, fit)


def _ours(configuration, quantity, kind=None):
    """dreampy's values of one quantity, laid out as _reference lays out R's."""
    fit = _fit(configuration)
    names = {
        "contrast": list(fit.contrast_names),
        "coefficient": list(fit.coef_names),
        None: list(fit.test_names),
    }[kind]
    tested = list(fit.test_names)
    values = getattr(fit, FIELDS[quantity])[:, [tested.index(name) for name in names]]
    return pd.DataFrame(values, index=list(fit.gene_names), columns=names)


@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_the_tested_columns_are_the_contrasts_and_then_the_coefficients(configuration):
    contrasts, coefficients = _columns(configuration)
    assert list(_fit(configuration).test_names) == contrasts + coefficients


@pytest.mark.parametrize("configuration", KEPT_BY_DREAMPY)
def test_a_fit_keeps_kenward_roger_for_every_gene(configuration):
    fit = _fit(configuration)
    assert list(fit.ddf_method_used) == ["Kenward-Roger"] * len(fit.gene_names)


def test_a_fit_of_the_collinear_design_leaves_kenward_roger_for_every_gene_and_says_why():
    fit = _fit("one_kr_collinear")
    assert list(fit.ddf_method_used) == [ILL_CONDITIONED_LABEL] * 40


@pytest.mark.parametrize("quantity", list(FIELDS))
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("configuration", [*KEPT, "one_kr_collinear"])
def test_fits_agree_with_dream(configuration, kind, quantity):
    _assert_close(
        _ours(configuration, quantity, kind),
        _reference(configuration, quantity, kind),
        f"{configuration}, {quantity} of each {kind}",
        configuration=configuration,
        **FIT_AGAINST_FIT[quantity],
    )


@pytest.mark.parametrize("quantity", list(PER_GENE))
@pytest.mark.parametrize("configuration", [*KEPT, "one_kr_collinear"])
def test_per_gene_values_agree_with_dream(configuration, quantity):
    fit = _fit(configuration)
    ours = pd.DataFrame({quantity: getattr(fit, PER_GENE[quantity])}, index=list(fit.gene_names))
    _assert_close(
        ours,
        _per_gene(configuration)[[quantity]],
        f"{configuration}, {quantity}",
        configuration=configuration,
        **FIT_AGAINST_FIT[quantity],
    )


FITTED = [*KEPT, "one_kr_collinear"]
PRIORS = [
    (configuration, quantity)
    for configuration in FITTED
    for quantity in ("s2_prior", "df_prior")
    if (configuration, quantity) not in LIMMA_STOPPED_SHORT
]


@pytest.mark.parametrize("configuration, quantity", PRIORS)
def test_the_prior_agrees_with_dream(configuration, quantity):
    ours = float(getattr(_fit(configuration), quantity))
    np.testing.assert_allclose(ours, _scalar(configuration, quantity), **FIT_AGAINST_FIT[quantity])


def test_one_prior_is_left_to_the_tests_below():
    assert len(PRIORS) == 2 * len(FITTED) - 1


def _searched(df_prior):
    """The variable limma searches for prior degrees of freedom d: d / (2 + d)."""
    return df_prior / (2.0 + df_prior)


def _minus_twice_log_likelihood(variances, df_residual, df_prior):
    """
    What limma's fitFDistUnequalDF1 minimises over the prior degrees of
    freedom, with the prior variance profiled out, written from its source.
    """
    d1, d2 = df_residual / 2.0, df_prior / 2.0

    def log_minus_digamma(a):
        return np.log(a) - digamma(a)

    weights = 1.0 / polygamma(1, d1)
    e = np.log(variances) + log_minus_digamma(d1)
    d2_s20 = d2 * np.exp(np.sum(weights * e) / np.sum(weights) - log_minus_digamma(d2))
    terms = (
        -(d1 + d2) * np.log1p(d1 * variances / d2_s20)
        - d1 * np.log(d2_s20)
        + gammaln(d1 + d2)
        - gammaln(d2)
    )
    return -2.0 * float(np.sum(terms))


@pytest.mark.parametrize("configuration", FITTED)
def test_the_prior_degrees_of_freedom_are_within_the_tolerance_of_limmas_search(configuration):
    ours = _searched(float(_fit(configuration).df_prior))
    theirs = _searched(_scalar(configuration, "df_prior"))
    assert abs(ours - theirs) < TOLERANCE_OF_OPTIMIZE_IN_R, (
        f"{configuration}: d / (2 + d) is {ours:.7f} in dreampy and {theirs:.7f} in R"
    )


@pytest.mark.parametrize("configuration", FITTED)
def test_the_prior_degrees_of_freedom_are_not_at_a_worse_point_than_limmas(configuration):
    # on dreampy's own residual variances and residual degrees of freedom
    fit = _fit(configuration)
    variances, df_residual = np.asarray(fit.sigma) ** 2, np.asarray(fit.df_resid_eb)
    ours = _minus_twice_log_likelihood(variances, df_residual, float(fit.df_prior))
    theirs = _minus_twice_log_likelihood(variances, df_residual, _scalar(configuration, "df_prior"))
    assert ours <= theirs, f"{configuration}: {ours:.12f} at dreampy's, {theirs:.12f} at R's"


@pytest.mark.parametrize("configuration, quantity", LIMMA_STOPPED_SHORT)
def test_where_limma_stopped_short_the_fits_are_not_the_cause(configuration, quantity):
    # from R's own residual variances and residual degrees of freedom dreampy
    # estimates the prior it estimates from its own fits
    estimates = _per_gene(configuration)
    at_r_values = squeezeVar(
        estimates["sigma"].to_numpy(dtype=float) ** 2, estimates["rdf"].to_numpy(dtype=float)
    )[2]
    np.testing.assert_allclose(
        float(_fit(configuration).df_prior), at_r_values, **FIT_AGAINST_FIT[quantity]
    )


@pytest.mark.parametrize("configuration, quantity", LIMMA_STOPPED_SHORT)
def test_where_limma_stopped_short_r_is_at_the_higher_point_on_its_own_values(
    configuration, quantity
):
    # no fit of dreampy has a part in this: R's variances, R's degrees of
    # freedom, and the two estimates of the prior
    estimates = _per_gene(configuration)
    variances = estimates["sigma"].to_numpy(dtype=float) ** 2
    df_residual = estimates["rdf"].to_numpy(dtype=float)
    ours = squeezeVar(variances, df_residual)[2]
    theirs = _scalar(configuration, quantity)
    assert abs(_searched(ours) - _searched(theirs)) < TOLERANCE_OF_OPTIMIZE_IN_R
    assert _minus_twice_log_likelihood(variances, df_residual, ours) < (
        _minus_twice_log_likelihood(variances, df_residual, theirs)
    )


# In months dreampy keeps Kenward-Roger, so its fit is compared with R's fit
# in years. Of the coefficient of age, the estimate and the standard
# deviation are a twelfth; t, the degrees of freedom, p and the log-odds of
# every column are the same. The log-odds of that one coefficient are left
# out: they depend on the scale of the coefficient through the prior of
# limma's B-statistic.
def _r_in_years_as_months(quantity, kind):
    theirs = _years_as_months(_reference("one_kr_unweighted", quantity, kind))
    if kind == "coefficient" and quantity in ("estimate", "stdev_unscaled"):
        theirs = theirs.assign(age_months=theirs["age_months"] / 12.0)
    if kind == "coefficient" and quantity == "lods":
        theirs = theirs.drop(columns="age_months")
    return theirs


@pytest.mark.parametrize("quantity", list(FIELDS))
@pytest.mark.parametrize("kind", KINDS)
def test_the_fit_in_months_agrees_with_dream_in_years(kind, quantity):
    theirs = _r_in_years_as_months(quantity, kind)
    tolerance = dict(FIT_AGAINST_FIT[quantity])
    if quantity == "estimate":
        # the absolute part is for an estimate near zero; a twelfth of it
        # for a coefficient that is a twelfth
        tolerance["atol"] = tolerance["atol"] / 12.0
    _assert_close(
        _ours("one_kr_months", quantity, kind)[theirs.columns],
        theirs,
        f"one_kr_months, {quantity} of each {kind}, against R in years",
        configuration="one_kr_months",
        **tolerance,
    )


def test_the_fit_in_months_does_not_have_the_degrees_of_freedom_of_dream_in_months():
    ours = _ours("one_kr_months", "df_residual").to_numpy()
    theirs = _reference("one_kr_months", "df_residual").to_numpy()
    assert np.max(np.abs(ours - theirs)) > 5


# =============================================================================
# 3. The unit of a covariate changes neither the method nor the statistics
# =============================================================================


def test_in_months_and_in_years_every_gene_has_the_same_method():
    assert list(_fit("one_kr_months").ddf_method_used) == list(
        _fit("one_kr_unweighted").ddf_method_used
    )


@pytest.mark.parametrize("quantity", list(FIELDS))
@pytest.mark.parametrize("kind", KINDS)
def test_in_months_and_in_years_the_statistics_are_the_same(kind, quantity):
    # two fits of one model; the optimiser sees a column on another scale,
    # so they agree as two fits do, and not to rounding
    years = _years_as_months(_ours("one_kr_unweighted", quantity, kind))
    if kind == "coefficient" and quantity in ("estimate", "stdev_unscaled"):
        years = years.assign(age_months=years["age_months"] / 12.0)
    if kind == "coefficient" and quantity == "lods":
        years = years.drop(columns="age_months")
    tolerance = dict(FIT_AGAINST_FIT[quantity])
    if quantity == "estimate":
        tolerance["atol"] = tolerance["atol"] / 12.0
    _assert_close(
        _ours("one_kr_months", quantity, kind)[years.columns],
        years,
        f"{quantity} of each {kind}, the fit in months against the fit in years",
        **tolerance,
    )
