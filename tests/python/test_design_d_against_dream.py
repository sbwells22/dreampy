"""
Fits with contrasts compared with dream: the Design D reference.

The reference is written by tests/R/generate_design_d_refs.R: 200 simulated
genes on 36 samples, 12 donors with one sample at each of three stages
(control, early, late), an age for each donor, a batch crossed with donor,
and a table of precision weights. Each configuration is one call of dream
with three contrasts and then eBayes:

    late_vs_early        stagelate - stageearly
    disease_vs_control   (stageearly + stagelate) / 2
    late_vs_ten_years    stagelate - 10 * age

and, in the model without an intercept, the last two less stagecontrol. The
six configurations used here:

    fixed_unweighted     ~ stage + age
    fixed_weighted       ~ stage + age, with the weights
    fixed_no_intercept   ~ 0 + stage + age
    one_sat_unweighted   ~ stage + age + (1|donor)
    one_sat_weighted     ~ stage + age + (1|donor), with the weights
    two_sat_unweighted   ~ stage + age + (1|donor) + (1|batch)

R names a coefficient stageearly where dreampy names it stage_early; the
reference is read with R's names and compared under dreampy's.

Three comparisons.

1. Fixed-effects models. There is no optimiser, so dreampy and dream should
   agree to rounding, and each quantity is compared at 1e-9. Measured when
   this was written: 6e-11 at most.

   With weights there is one intended difference. limma's contrasts.fit
   takes the standard deviation of a contrast from one correlation matrix,
   that of the design without weights, for every gene, which is exact only
   when a gene's weights are equal. dreampy takes it from each gene's own
   weights. The R script computes the exact value beside dream's and records
   how far dream is from it: 1.2% at the median and 15.1% at most. The
   tests check that dreampy's value is the exact one, that it is from
   dream's by just the recorded amounts, and that t differs from dream's by
   the ratio of the two standard deviations and by nothing else. The p-value
   and log-odds of a weighted contrast are not compared with dream.

2. Mixed models, the degrees of freedom at R's own estimates. dreampy's
   Satterthwaite function is given theta and sigma as lmer estimated them,
   so the fit has no part in the comparison. Measured when this was written,
   over 200 genes and seven columns: 1.3e-7 at most without weights, 3e-8
   with them, 9e-8 with two random effects. The tolerance is 5e-7. R applies
   no upper limit and returns n - p to about 1e-11, sometimes just above;
   dreampy stops at n - p.

3. Mixed models, fit against fit. Here the optimiser is part of the
   comparison, and the tolerances are those of the other fit-against-fit
   references in this suite. The log-odds has an absolute part as well,
   since here it passes through zero. A failure of these tests names the
   genes and gives R's theta for each, because a gene whose two fits stopped
   at different variance parameters differs in everything that follows.

   One gene is such a gene. For gene_011 of two_sat_unweighted lmer stopped
   at theta of 0.576146 for donor and 2.0e-5 for batch. The REML criterion
   is 1.0e-6 lower at 0.575833 and 0, which two searches made when this was
   written both reach, and which is where dreampy stops. The 3e-4 in theta
   moves the residual degrees of freedom by 1.1e-4 of their value, just
   past their tolerance of 1e-4, and nothing else past its own. That gene
   is left out of the comparison of the residual degrees of freedom and has
   tests of its own: that it is within 5e-4 of R, and that dreampy's point
   is not a worse one than R's.

4. Mixed models, the residual degrees of freedom at R's own estimates, which
   again takes the fit out. Measured when this was written: 9e-16 at most
   over the three configurations, gene_011 included. The tolerance is 1e-10.

Not used here: the five Kenward-Roger configurations of the reference.
"""

import functools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy.fitting import (
    compute_rdf,
    compute_satterthwaite_df_from_matrices,
    precompute_weighted_products,
    profile_loglik,
)

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "dream_reference"

R_NAMES = {"stageearly": "stage_early", "stagelate": "stage_late", "stagecontrol": "stage_control"}

WITH_INTERCEPT = {
    "late_vs_early": "stage_late - stage_early",
    "disease_vs_control": "(stage_early + stage_late) / 2",
    "late_vs_ten_years": "stage_late - 10 * age",
}
WITHOUT_INTERCEPT = {
    "late_vs_early": "stage_late - stage_early",
    "disease_vs_control": "(stage_early + stage_late) / 2 - stage_control",
    "late_vs_ten_years": "stage_late - stage_control - 10 * age",
}
CONTRASTS = list(WITH_INTERCEPT)

# formula, weighted, contrasts, the name of the contrast matrix in the reference
CONFIGURATIONS = {
    "fixed_unweighted": ("~ stage + age", False, WITH_INTERCEPT, "intercept"),
    "fixed_weighted": ("~ stage + age", True, WITH_INTERCEPT, "intercept"),
    "fixed_no_intercept": ("~ 0 + stage + age", False, WITHOUT_INTERCEPT, "no_intercept"),
    "one_sat_unweighted": ("~ stage + age + (1|donor)", False, WITH_INTERCEPT, "intercept"),
    "one_sat_weighted": ("~ stage + age + (1|donor)", True, WITH_INTERCEPT, "intercept"),
    "two_sat_unweighted": (
        "~ stage + age + (1|donor) + (1|batch)",
        False,
        WITH_INTERCEPT,
        "intercept",
    ),
}
FIXED = ["fixed_unweighted", "fixed_weighted", "fixed_no_intercept"]
MIXED = ["one_sat_unweighted", "one_sat_weighted", "two_sat_unweighted"]
KINDS = ["contrast", "coefficient"]

# a column of the reference, and the field of the fit it is compared with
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

# 1. Fixed-effects models: rounding only
EXACT = dict(rtol=1e-9, atol=1e-12)
# What the R script recorded is read back to this
RECORDED = dict(rtol=1e-6)

# 2. Degrees of freedom at R's estimates
RTOL_AT_R_ESTIMATES = 5e-7

# 4. Residual degrees of freedom at R's estimates
RTOL_RDF_AT_R_ESTIMATES = 1e-10

# Genes for which lmer stopped short of the optimum, by enough to move the
# residual degrees of freedom past their tolerance. See the top of the file.
LMER_STOPPED_SHORT = {"two_sat_unweighted": ["gene_011"]}
RTOL_RDF_WHERE_LMER_STOPPED_SHORT = 5e-4
# A point near lmer's with a lower REML criterion than lmer's own
BETTER_THAN_LMER = {("two_sat_unweighted", "gene_011"): (0.575833, 0.0)}

# 3. Fit against fit
FIT_AGAINST_FIT = {
    "estimate": dict(rtol=5e-5, atol=2e-4),
    "stdev_unscaled": dict(rtol=1e-3, atol=0.0),
    "df_residual": dict(rtol=5e-3, atol=0.0),
    "df_total": dict(rtol=5e-3, atol=0.0),
    "t": dict(rtol=5e-4, atol=1e-3),
    "p_value": dict(rtol=1e-3, atol=1e-6),
    "lods": dict(rtol=1.5e-3, atol=1e-3),
    "sigma": dict(rtol=5e-4, atol=0.0),
    "rdf": dict(rtol=1e-4, atol=0.0),
    "s2_post": dict(rtol=1e-3, atol=0.0),
    "s2_prior": dict(rtol=1e-4, atol=0.0),
    "df_prior": dict(rtol=1e-4, atol=0.0),
}


# =============================================================================
# The reference
# =============================================================================


@functools.cache
def _read(name, index=None):
    return pd.read_csv(
        REFERENCE_DIR / f"design_d_{name}.csv", index_col=index, float_precision="round_trip"
    )


def _genes():
    return list(_read("expression", 0).index)


def _provenance():
    return _read("provenance").set_index("key")["value"]


def _scalar(configuration, key):
    scalars = _read("scalars")
    row = scalars[(scalars["configuration"] == configuration) & (scalars["key"] == key)]
    assert len(row) == 1, f"{configuration}, {key}: {len(row)} rows in the reference"
    return float(row["value"].iloc[0])


def _per_gene(configuration):
    table = _read("gene")
    return table[table["configuration"] == configuration].set_index("gene").loc[_genes()]


def _reference(configuration, quantity, kind):
    """R's values of one quantity, genes by columns, under dreampy's names."""
    table = _read("fit")
    rows = table[(table["configuration"] == configuration) & (table["kind"] == kind)]
    wide = rows.pivot(index="gene", columns="column", values=quantity).loc[_genes()]
    return wide.rename(columns=R_NAMES)


def _reference_contrast_matrix(model):
    table = _read("contrasts")
    rows = table[table["model"] == model]
    wide = rows.pivot(index="coefficient", columns="contrast", values="weight")
    return wide.rename(index=R_NAMES)


# =============================================================================
# dreampy's side
# =============================================================================


def _quietly(function, *args, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **settings)


@functools.cache
def _fit(configuration):
    """dreampy's fit of a configuration with its three contrasts, after ebayes."""
    formula, weighted, contrasts, _model = CONFIGURATIONS[configuration]
    expression, metadata = _read("expression", 0), _read("metadata", 0)
    assert list(expression.columns) == list(metadata.index)
    fit = _quietly(
        dp.fit_models,
        expression.to_numpy(dtype=float),
        formula,
        metadata,
        weights=_read("weights", 0).to_numpy(dtype=float) if weighted else None,
        gene_names=np.array(expression.index),
        ddf="Satterthwaite",
        show_progress=False,
        contrasts=contrasts,
    )
    return _quietly(dp.ebayes, fit)


def _ours(configuration, quantity, kind):
    """dreampy's values of one quantity, laid out as _reference lays out R's."""
    fit = _fit(configuration)
    names = list(fit.contrast_names) if kind == "contrast" else list(fit.coef_names)
    tested = list(fit.test_names)
    values = getattr(fit, FIELDS[quantity])[:, [tested.index(name) for name in names]]
    return pd.DataFrame(values, index=list(fit.gene_names), columns=names)


def _assert_close(ours, theirs, what, rtol, atol=0.0, configuration=None):
    """Every entry within atol + rtol * |R's|; a failure names the worst genes."""
    assert set(ours.columns) == set(theirs.columns), (
        f"{what}: columns {sorted(ours.columns)} against R's {sorted(theirs.columns)}"
    )
    theirs = theirs.loc[ours.index, ours.columns]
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
    if configuration in MIXED:
        thetas = _per_gene(configuration)[["theta_donor", "theta_batch"]]
        worst = worst.join(thetas.loc[beyond.index].dropna(axis=1, how="all").add_prefix("R "))
    raise AssertionError(
        f"{what}: {len(beyond)} of {len(ours)} genes are beyond rtol {rtol:g}, atol {atol:g}; "
        f"the furthest:\n{worst.head(8).to_string()}"
    )


# =============================================================================
# The reference is the one this file was written against
# =============================================================================


@pytest.mark.parametrize(
    "key, value",
    [
        ("variancepartition_version", "1.40.2"),
        ("lme4_version", "2.0.6"),
        ("lmertest_version", "3.2.1"),
        ("limma_version", "3.66.0"),
        ("r_version", "4.5.2"),
        ("reml", "TRUE"),
        ("seed", "11"),
        ("reference_stage", "control"),
        ("direct_fit_weights_rescaled_to_mean_one", "TRUE"),
    ],
)
def test_reference_provenance(key, value):
    assert str(_provenance()[key]) == value


@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_the_reference_has_the_configuration(configuration):
    assert configuration in _provenance()["configurations"].split(";")
    formula = CONFIGURATIONS[configuration][0]
    scalars = _read("scalars")
    recorded = scalars[(scalars["configuration"] == configuration) & (scalars["key"] == "formula")]
    assert recorded["value"].iloc[0].replace(" ", "") == formula.replace(" ", "")


@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
@pytest.mark.parametrize("kind, columns", [("contrast", 3), ("coefficient", 4)])
def test_the_reference_is_complete(configuration, kind, columns):
    for quantity in FIELDS:
        table = _reference(configuration, quantity, kind)
        assert table.shape == (200, columns)
        assert np.isfinite(table.to_numpy(dtype=float)).all()


# =============================================================================
# The contrasts are the ones R tested
# =============================================================================


@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_the_contrast_matrix_is_the_one_makecontrastsdream_made(configuration):
    fit = _fit(configuration)
    ours = pd.DataFrame(fit.contrast_matrix, index=fit.coef_names, columns=fit.contrast_names)
    theirs = _reference_contrast_matrix(CONFIGURATIONS[configuration][3])
    assert set(ours.index) == set(theirs.index)
    np.testing.assert_array_equal(
        ours.to_numpy(), theirs.loc[ours.index, ours.columns].to_numpy(dtype=float)
    )


@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_the_tested_columns_are_the_contrasts_and_then_the_coefficients(configuration):
    fit = _fit(configuration)
    assert list(fit.test_names) == [*CONTRASTS, *fit.coef_names]
    assert fit.coefficients.shape == (200, 7)


# =============================================================================
# 1. Fixed-effects models
# =============================================================================


def _is_approximate_in_limma(configuration, kind, quantity):
    return (
        configuration == "fixed_weighted"
        and kind == "contrast"
        and quantity in ("stdev_unscaled", "t", "p_value", "lods")
    )


COMPARED_WITH_DREAM = [
    (configuration, kind, quantity)
    for configuration in FIXED
    for kind in KINDS
    for quantity in FIELDS
    if not _is_approximate_in_limma(configuration, kind, quantity)
]


@pytest.mark.parametrize("configuration, kind, quantity", COMPARED_WITH_DREAM)
def test_fixed_effects_agree_with_dream(configuration, kind, quantity):
    _assert_close(
        _ours(configuration, quantity, kind),
        _reference(configuration, quantity, kind),
        f"{configuration}, {quantity} of each {kind}",
        **EXACT,
    )


def test_four_quantities_of_a_weighted_contrast_are_left_to_the_tests_below():
    assert len(COMPARED_WITH_DREAM) == 3 * 2 * 7 - 4


@pytest.mark.parametrize("quantity", list(PER_GENE))
@pytest.mark.parametrize("configuration", FIXED)
def test_fixed_effects_per_gene_values_agree_with_dream(configuration, quantity):
    ours = getattr(_fit(configuration), PER_GENE[quantity])
    np.testing.assert_allclose(ours, _per_gene(configuration)[quantity].to_numpy(), **EXACT)


@pytest.mark.parametrize("quantity", ["s2_prior", "df_prior"])
@pytest.mark.parametrize("configuration", FIXED)
def test_fixed_effects_prior_agrees_with_dream(configuration, quantity):
    ours = getattr(_fit(configuration), quantity)
    np.testing.assert_allclose(ours, _scalar(configuration, quantity), rtol=1e-9)


def _exact_weighted_stdev():
    """sqrt(l' (X' W_g X)^-1 l) for each gene and contrast, formed here."""
    fit = _fit("fixed_weighted")
    X, L = fit.design_matrix, fit.contrast_matrix
    weights = _read("weights", 0).loc[list(fit.gene_names)].to_numpy(dtype=float)
    exact = np.empty((len(weights), L.shape[1]))
    for g, w in enumerate(weights):
        exact[g] = np.sqrt(np.einsum("ik,ij,jk->k", L, np.linalg.inv(X.T @ (X * w[:, None])), L))
    return pd.DataFrame(exact, index=list(fit.gene_names), columns=list(fit.contrast_names))


def test_with_weights_the_standard_deviation_of_a_contrast_is_exact():
    _assert_close(
        _ours("fixed_weighted", "stdev_unscaled", "contrast"),
        _exact_weighted_stdev(),
        "fixed_weighted, standard deviation of each contrast against the exact value",
        rtol=1e-10,
    )


def _dream_from_dreampy():
    """|dream's - dreampy's| / dreampy's, for the standard deviation of each weighted contrast."""
    ours = _ours("fixed_weighted", "stdev_unscaled", "contrast")
    theirs = _reference("fixed_weighted", "stdev_unscaled", "contrast")[ours.columns]
    return ((theirs - ours).abs() / ours).to_numpy()


def test_with_weights_dream_is_from_dreampy_by_the_largest_amount_r_recorded():
    recorded = _scalar("fixed_weighted", "max_relative_contrast_stdev_minus_exact")
    assert recorded > 0.1
    np.testing.assert_allclose(_dream_from_dreampy().max(), recorded, **RECORDED)


def test_with_weights_dream_is_from_dreampy_by_the_median_amount_r_recorded():
    recorded = _scalar("fixed_weighted", "median_relative_contrast_stdev_minus_exact")
    assert recorded > 0.01
    np.testing.assert_allclose(np.median(_dream_from_dreampy()), recorded, **RECORDED)


def test_without_weights_r_recorded_no_difference_from_the_exact_value():
    assert _scalar("fixed_unweighted", "max_relative_contrast_stdev_minus_exact") < 1e-14


def test_with_weights_t_differs_from_dream_by_the_standard_deviation_alone():
    # t is the estimate over stdev_unscaled * sqrt(s2_post), and the estimate
    # and s2_post agree with dream, so t * stdev_unscaled is the same number.
    ours = _ours("fixed_weighted", "t", "contrast") * _ours(
        "fixed_weighted", "stdev_unscaled", "contrast"
    )
    theirs = _reference("fixed_weighted", "t", "contrast") * _reference(
        "fixed_weighted", "stdev_unscaled", "contrast"
    )
    _assert_close(ours, theirs, "fixed_weighted, t times stdev_unscaled", **EXACT)


@pytest.mark.parametrize("quantity", ["estimate", "stdev_unscaled", "t", "p_value"])
@pytest.mark.parametrize("contrast", ["late_vs_early", "disease_vs_control"])
def test_a_comparison_is_the_same_with_and_without_an_intercept(contrast, quantity):
    np.testing.assert_allclose(
        _ours("fixed_no_intercept", quantity, "contrast")[contrast].to_numpy(),
        _ours("fixed_unweighted", quantity, "contrast")[contrast].to_numpy(),
        rtol=1e-9,
        atol=1e-12,
    )


# =============================================================================
# 2. Mixed models: the degrees of freedom at R's own estimates
# =============================================================================


@functools.cache
def _df_at_r_estimates(configuration):
    """
    dreampy's Satterthwaite degrees of freedom of every tested column, at the
    theta and sigma lmer estimated, and R's. Two tables, genes by columns.
    """
    formula, weighted, contrasts, _model = CONFIGURATIONS[configuration]
    expression, metadata = _read("expression", 0), _read("metadata", 0)
    design = _quietly(dp.build_design, formula, metadata)
    frame = _quietly(dp.make_contrasts, design, contrasts=contrasts)
    names = [*frame.columns, *design.coef_names]
    hypotheses = np.vstack([frame.to_numpy(dtype=float).T, np.eye(len(design.coef_names))])
    X = np.asarray(design.X, dtype=float)
    Z = np.asarray(design.Z, dtype=float)
    estimates = _per_gene(configuration)
    all_weights = _read("weights", 0)

    ours = {}
    for gene in expression.index:
        # dream hands lmer weights with a mean of one
        weights = all_weights.loc[gene].to_numpy(dtype=float) if weighted else np.ones(len(X))
        theta = np.array([estimates.loc[gene, f"theta_{g}"] for g in design.grouping_names])
        ours[gene] = _quietly(
            compute_satterthwaite_df_from_matrices,
            expression.loc[gene].to_numpy(dtype=float),
            X,
            Z,
            weights / weights.mean(),
            list(design.block_sizes),
            theta,
            float(estimates.loc[gene, "lmer_sigma"]),
            reml=True,
            hypotheses=hypotheses,
        )
    ours = pd.DataFrame.from_dict(ours, orient="index", columns=names)
    theirs = pd.concat(
        [_reference(configuration, "df_residual", kind) for kind in KINDS], axis=1
    ).loc[ours.index, names]
    return ours, theirs


@pytest.mark.parametrize("configuration", MIXED)
def test_at_r_estimates_every_column_has_a_value(configuration):
    ours, theirs = _df_at_r_estimates(configuration)
    assert ours.shape == theirs.shape == (200, 7)
    assert np.isfinite(ours.to_numpy()).all()


@pytest.mark.parametrize("column", [*CONTRASTS, "(Intercept)", "stage_early", "stage_late", "age"])
@pytest.mark.parametrize("configuration", MIXED)
def test_at_r_estimates_the_degrees_of_freedom_agree_with_dream(configuration, column):
    ours, theirs = _df_at_r_estimates(configuration)
    _assert_close(
        ours[[column]],
        theirs[[column]],
        f"{configuration}, degrees of freedom of {column} at R's estimates",
        rtol=RTOL_AT_R_ESTIMATES,
        configuration=configuration,
    )


@pytest.mark.parametrize("configuration", MIXED)
def test_at_r_estimates_some_contrasts_have_fewer_degrees_of_freedom_than_n_minus_p(configuration):
    # so that the agreement above is not agreement at the upper limit
    ours, _theirs = _df_at_r_estimates(configuration)
    assert (ours[CONTRASTS].to_numpy() < 31.0).sum() > 100


# =============================================================================
# 3. Mixed models: fit against fit
# =============================================================================


@pytest.mark.parametrize("quantity", list(FIELDS))
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("configuration", MIXED)
def test_mixed_model_fits_agree_with_dream(configuration, kind, quantity):
    _assert_close(
        _ours(configuration, quantity, kind),
        _reference(configuration, quantity, kind),
        f"{configuration}, {quantity} of each {kind}",
        configuration=configuration,
        **FIT_AGAINST_FIT[quantity],
    )


@pytest.mark.parametrize("quantity", list(PER_GENE))
@pytest.mark.parametrize("configuration", MIXED)
def test_mixed_model_per_gene_values_agree_with_dream(configuration, quantity):
    fit = _fit(configuration)
    ours = pd.DataFrame({quantity: getattr(fit, PER_GENE[quantity])}, index=list(fit.gene_names))
    if quantity == "rdf":
        ours = ours.drop(index=LMER_STOPPED_SHORT.get(configuration, []))
    _assert_close(
        ours,
        _per_gene(configuration)[[quantity]],
        f"{configuration}, {quantity}",
        configuration=configuration,
        **FIT_AGAINST_FIT[quantity],
    )


STOPPED_SHORT = [(c, gene) for c, genes in LMER_STOPPED_SHORT.items() for gene in genes]


@pytest.mark.parametrize("configuration, gene", STOPPED_SHORT)
def test_where_lmer_stopped_short_the_residual_df_are_still_close(configuration, gene):
    fit = _fit(configuration)
    ours = fit.df_resid_eb[list(fit.gene_names).index(gene)]
    np.testing.assert_allclose(
        ours, _per_gene(configuration).loc[gene, "rdf"], rtol=RTOL_RDF_WHERE_LMER_STOPPED_SHORT
    )


@pytest.mark.parametrize("configuration, gene", STOPPED_SHORT)
def test_where_lmer_stopped_short_dreampy_is_not_at_a_worse_point(configuration, gene):
    # The REML criterion at dreampy's theta against the criterion at R's,
    # both evaluated here by the same function.
    fit = _fit(configuration)
    row = list(fit.gene_names).index(gene)
    ours = np.array([fit.theta[name][row] for name in _matrices(configuration)["grouping_names"]])
    theirs = _r_theta(configuration, gene)
    at_ours = _criterion(configuration, gene, ours)
    at_theirs = _criterion(configuration, gene, theirs)
    assert at_ours <= at_theirs + 1e-9, (
        f"{configuration}, {gene}: the criterion is {at_ours:.10f} at dreampy's theta {ours} "
        f"and {at_theirs:.10f} at R's {theirs}"
    )


@pytest.mark.parametrize("configuration, gene", STOPPED_SHORT)
def test_where_lmer_stopped_short_a_point_nearby_is_better_than_lmers(configuration, gene):
    # What makes the gene one of these. It does not depend on dreampy's fit.
    nearby = np.array(BETTER_THAN_LMER[(configuration, gene)])
    at_theirs = _criterion(configuration, gene, _r_theta(configuration, gene))
    assert _criterion(configuration, gene, nearby) < at_theirs - 5e-7


# =============================================================================
# 4. Mixed models: the residual degrees of freedom at R's own estimates
# =============================================================================


@functools.cache
def _matrices(configuration):
    formula, weighted, _contrasts, _model = CONFIGURATIONS[configuration]
    design = _quietly(dp.build_design, formula, _read("metadata", 0))
    return {
        "X": np.asarray(design.X, dtype=float),
        "Z": np.asarray(design.Z, dtype=float),
        "block_sizes": list(design.block_sizes),
        "grouping_names": list(design.grouping_names),
        "weighted": weighted,
    }


def _gene_data(configuration, gene):
    # The response of a gene, and its weights as dream hands them to lmer:
    # with a mean of one.
    y = _read("expression", 0).loc[gene].to_numpy(dtype=float)
    weights = np.ones(len(y))
    if _matrices(configuration)["weighted"]:
        weights = _read("weights", 0).loc[gene].to_numpy(dtype=float)
    return y, weights / weights.mean()


def _r_theta(configuration, gene):
    estimates = _per_gene(configuration)
    names = _matrices(configuration)["grouping_names"]
    return np.array([estimates.loc[gene, f"theta_{name}"] for name in names])


def _profile(configuration, gene, theta):
    matrices = _matrices(configuration)
    y, weights = _gene_data(configuration, gene)
    return profile_loglik(
        np.asarray(theta, dtype=float),
        y,
        matrices["X"],
        matrices["Z"],
        weights,
        matrices["block_sizes"],
        reml=True,
    )


def _criterion(configuration, gene, theta):
    return float(_profile(configuration, gene, theta).deviance)


@functools.cache
def _rdf_at_r_estimates(configuration):
    # dreampy's residual degrees of freedom at lmer's theta, for every gene
    matrices = _matrices(configuration)
    n, p = matrices["X"].shape
    ours = {}
    for gene in _genes():
        theta = _r_theta(configuration, gene)
        y, weights = _gene_data(configuration, gene)
        ours[gene] = compute_rdf(
            theta,
            _profile(configuration, gene, theta).factors,
            precompute_weighted_products(y, matrices["X"], matrices["Z"], weights),
            matrices["block_sizes"],
            n,
            p,
        )
    return pd.DataFrame({"rdf": pd.Series(ours)})


@pytest.mark.parametrize("configuration", MIXED)
def test_at_r_estimates_the_residual_degrees_of_freedom_agree_with_dream(configuration):
    _assert_close(
        _rdf_at_r_estimates(configuration),
        _per_gene(configuration)[["rdf"]],
        f"{configuration}, residual degrees of freedom at R's estimates",
        rtol=RTOL_RDF_AT_R_ESTIMATES,
        configuration=configuration,
    )


@pytest.mark.parametrize("configuration", MIXED)
def test_at_r_estimates_the_residual_degrees_of_freedom_vary_by_gene(configuration):
    # so that the agreement above is not agreement at n - p
    ours = _rdf_at_r_estimates(configuration)["rdf"].to_numpy()
    assert (ours < 31.0).sum() > 100


@pytest.mark.parametrize("quantity", ["s2_prior", "df_prior"])
@pytest.mark.parametrize("configuration", MIXED)
def test_mixed_model_prior_agrees_with_dream(configuration, quantity):
    ours = getattr(_fit(configuration), quantity)
    np.testing.assert_allclose(ours, _scalar(configuration, quantity), **FIT_AGAINST_FIT[quantity])
