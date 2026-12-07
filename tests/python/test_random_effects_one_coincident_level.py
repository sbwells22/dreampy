"""
Two random intercepts where one level of one grouping variable coincides with
one level of the other, compared with variancePartition::dream.

The design: donors nested in cohorts, and one cohort that holds a single donor.
The indicator column of that cohort equals the indicator column of its donor.
dreampy 0.1.2 compared such columns one by one, removed a whole random effect
when two were equal, and removed whichever was written second. Both variances
can be estimated from the other levels, and lme4 fits the model as written.

That the design keeps both random effects is tested without a fit in
test_formula_and_design_checks.py. This file tests what follows from it: the
fit of ~ age + (1|donor) + (1|cohort) agrees with dream, with the random
effects written in either order.

Reference files   tests/data/dream_reference/d14_*.csv
Written by        tests/R/generate_d14_refs.R
Environment       envs/r_reference_0_2_0.yml (R 4.5.2, variancePartition
                  1.40.2, lme4 2.0-6)
Provenance        tests/data/dream_reference/d14_provenance.csv, checked by a
                  test, and d14_session_info.txt, for people to read

The reference data is simulated in R: 12 donors with 3 samples each, 4 cohorts
of 4, 4, 3 and 1 donors, 60 genes, unweighted. Python reads the expression
matrix that R wrote, so both fit the same numbers.

Fits at zero. Many genes have a donor variance, a cohort variance or both
estimated at zero. An optimiser does not always stop at exactly 0: R's thetas
for such genes run from 0 up to 3e-5, and all of them are the same answer.
The next smallest theta in the reference is 0.06. So a variance is taken to be
at zero, in R and in dreampy alike, when its theta is below 1e-3, which lies
in that gap. dreampy's own label for a boundary fit uses 1e-5; it is checked
against dreampy's own thetas, not against R's.

What agreement with R means here. Where the data determine the answer,
dreampy agrees with R to the tolerances below. Where they do not, or where R
stopped a little short of the optimum, the standard is that dreampy's point is
at least as good as R's on dreampy's own criterion, and that is tested for
every gene. A gene that does not agree with R is a finding to look into, not a
reason to widen a tolerance: each comparison names the genes that differ, and
the few that have been looked into are listed in KNOWN_DIFFERENCES with what
was found. They are left out of the comparisons named there and of no other.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy.design import build_model_matrices
from dreampy.fitting import profile_loglik

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "dream_reference"

# The versions the reference files must come from. The R script has the same
# values and stops on any other. To move to a new version, change both in one
# commit and review every reference value that changes.
EXPECTED_VARIANCEPARTITION = "1.40.2"
EXPECTED_LME4 = "2.0.6"
EXPECTED_ENVIRONMENT_FILE = "envs/r_reference_0_2_0.yml"

REGENERATE = (
    "Generate the reference files from the repository root, with the R "
    "environment of envs/r_reference_0_2_0.yml active: "
    "Rscript tests/R/generate_d14_refs.R"
)

# The same model, with the random effects written in either order.
FORMULAS = {
    "donor_first": "~ age + (1|donor) + (1|cohort)",
    "cohort_first": "~ age + (1|cohort) + (1|donor)",
}
COEF_NAMES = ["(Intercept)", "age"]
GROUPINGS = ["donor", "cohort"]

# A theta below this is at zero, for R and for dreampy. The reference has no
# theta between 1e-4 and 1e-2, which a test checks.
ZERO_THETA = 1e-3
# dreampy's own threshold for labelling a fit as a boundary fit.
BOUNDARY_THETA = 1e-5

# Tolerances against R: those of test_random_effect_numeric_covariate.py.
TOL_COEF = dict(rtol=1e-5)
TOL_STDEV_UNSCALED = dict(rtol=1e-5)
TOL_SIGMA = dict(rtol=1e-5)
TOL_THETA = dict(atol=1e-4)
TOL_RDF = dict(rtol=1e-4)
TOL_SATT_DF = dict(rtol=1e-3)
TOL_S2_PRIOR = dict(rtol=1e-4)
TOL_DF_PRIOR = dict(rtol=1e-3)
TOL_S2_POST = dict(rtol=1e-4)
TOL_DF_TOTAL = dict(rtol=1e-4)
TOL_T = dict(rtol=1e-4)
TOL_P = dict(rtol=1e-3, atol=1e-6)
TOL_LODS = dict(rtol=1.5e-3)

# How far above R's criterion value dreampy's may be, in units of the REML
# deviance, which is between 50 and 100 for these genes. In this reference R's
# own points lie up to 1e-8 above the optimum.
CRITERION_SLACK = 1e-8

# Genes that differ from R for a reason that was looked into (7 Dec 2026), by
# the label of the comparison. Each was classified by evaluating dreampy's
# criterion at R's point and at an optimum located to twelve digits.
_R_SHORT = (
    "R stopped {gap} above the optimum of the criterion; dreampy's value agrees "
    "with the value at the optimum"
)
_FLAT = (
    "the criterion is flat in the cohort variance: R's point is 3e-10 above the optimum and "
    "dreampy's within 1e-12 of it. dreampy's cohort theta is 0.1201 and R's 0.1196, and the "
    "Satterthwaite degrees of freedom of this gene depend on where in the flat region the fit "
    "stops: 0.14% from R for age and 0.045% for the intercept (measured 7 Dec 2026, with the "
    "degrees of freedom taken by Richardson extrapolation). The intercept is inside the "
    "tolerance by a factor of two on the machine it was measured on, and is listed because "
    "another machine may stop elsewhere in the flat region"
)
KNOWN_DIFFERENCES = {
    "stdev_unscaled (Intercept)": {
        "gene_024": _R_SHORT.format(gap="1e-8"),
        "gene_022": _R_SHORT.format(gap="5e-9"),
    },
    "stdev_unscaled age": {
        "gene_024": _R_SHORT.format(gap="1e-8"),
        "gene_022": _R_SHORT.format(gap="5e-9"),
        "gene_032": _R_SHORT.format(gap="2e-9"),
        "gene_017": _R_SHORT.format(gap="3e-9"),
    },
    "theta cohort": {"gene_052": _FLAT},
    "df_residual (Intercept)": {"gene_052": _FLAT},
    "df_residual age": {"gene_052": _FLAT},
    "df_total (Intercept)": {"gene_052": _FLAT},
    "df_total age": {"gene_052": _FLAT},
}
# Until the degrees of freedom were taken by Richardson extrapolation, gene_052
# was also listed for the p-value of the intercept and for the degrees of
# freedom between the two orders of the random effects, which differed by up to
# 1.2%. They now agree to 3e-5 between the orders and the p-value to 5e-5
# against R, and those comparisons include the gene.


# =============================================================================
# Helpers
# =============================================================================


def _require(path):
    if not path.is_file():
        pytest.fail(f"Reference file not found: {path}. {REGENERATE}")
    return path


def _key_values(path):
    table = pd.read_csv(_require(path), dtype=str)
    assert list(table.columns) == ["key", "value"], f"{path.name}: {list(table.columns)}"
    assert not table["key"].duplicated().any(), f"{path.name} has a key twice"
    return dict(zip(table["key"], table["value"], strict=True))


def _compare(actual, expected, label, genes=None, rtol=0.0, atol=0.0, sides=("dreampy", "R")):
    """
    Require actual and expected to agree, and name the genes where they do not.

    Both sides must be finite and of one shape. The rule is that of
    numpy.testing.assert_allclose: |actual - expected| <= atol + rtol * |expected|.
    sides names the two, actual first, for the message. Genes listed in
    KNOWN_DIFFERENCES under this label are not compared; they must still be finite.
    """
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape, f"{label}: {actual.shape} against {expected.shape}"
    assert np.all(np.isfinite(expected)), f"{label}: {sides[1]} has values that are not finite"
    assert np.all(np.isfinite(actual)), f"{label}: {sides[0]} has values that are not finite"

    difference = np.abs(actual - expected)
    allowed = atol + rtol * np.abs(expected)
    differs = difference > allowed

    known = KNOWN_DIFFERENCES.get(label, {})
    if genes is None:
        assert not known, f"{label}: known differences are listed by gene, and no genes were given"
    else:
        genes = np.asarray(genes)
        assert genes.shape == actual.shape, f"{label}: {genes.shape} names for {actual.shape}"
        unknown_names = sorted(set(known) - set(genes.tolist()))
        assert not unknown_names, (
            f"{label}: KNOWN_DIFFERENCES names genes not in the data: {unknown_names}"
        )
        differs &= ~np.isin(genes, list(known))

    wrong = np.flatnonzero(differs)
    if wrong.size == 0:
        return
    names = [str(i) for i in wrong] if genes is None else [str(genes[i]) for i in wrong]
    worst_first = np.argsort(-(difference[wrong] / np.maximum(allowed[wrong], 1e-300)))
    lines = [
        f"  {names[j]}: {sides[0]} {actual[wrong[j]]:.10g}, {sides[1]} {expected[wrong[j]]:.10g}, "
        f"difference {difference[wrong[j]]:.3g}, allowed {allowed[wrong[j]]:.3g}"
        for j in worst_first[:20]
    ]
    more = "" if wrong.size <= 20 else f"\n  and {wrong.size - 20} more"
    pytest.fail(
        f"{label}: {wrong.size} of {actual.size} differ between {sides[0]} and {sides[1]} "
        f"(rtol={rtol:g}, atol={atol:g}), largest first:\n" + "\n".join(lines) + more
    )


def _r_theta(reference, grouping):
    """dream reports a variance; dreampy's theta is its square root over sigma."""
    ref = reference["fit"]
    variance = ref[f"varcomp_{grouping}"].to_numpy()
    assert np.all(variance >= 0), f"the reference has a negative {grouping} variance"
    return np.sqrt(variance) / ref["sigma"].to_numpy()


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture(scope="module")
def reference():
    """The inputs R fitted and the results it got."""
    expression = pd.read_csv(
        _require(REFERENCE_DIR / "d14_expression.csv"),
        index_col="gene",
        float_precision="round_trip",
    )
    metadata = pd.read_csv(
        _require(REFERENCE_DIR / "d14_metadata.csv"),
        index_col="sample",
        dtype={"donor": str, "cohort": str},
        float_precision="round_trip",
    )
    fit = pd.read_csv(
        _require(REFERENCE_DIR / "d14_fit.csv"),
        index_col="gene",
        float_precision="round_trip",
    )
    scalars = _key_values(REFERENCE_DIR / "d14_scalars.csv")
    provenance = _key_values(REFERENCE_DIR / "d14_provenance.csv")
    conditions = pd.read_csv(_require(REFERENCE_DIR / "d14_conditions.csv"), dtype=str)

    assert list(expression.columns) == list(metadata.index), "samples differ between files"
    assert list(fit.index) == list(expression.index), "genes differ between files"
    assert not expression.index.duplicated().any(), "a gene name is repeated"
    assert np.all(np.isfinite(expression.to_numpy())), (
        "the expression has values that are not finite"
    )
    assert not metadata[["donor", "cohort", "age"]].isna().any().any(), (
        "the metadata has missing values"
    )
    assert np.all(np.isfinite(fit.to_numpy(dtype=float))), (
        "the reference fit has values that are not finite"
    )

    return {
        "expression": expression,
        "metadata": metadata,
        "fit": fit,
        "genes": expression.index.to_numpy(),
        "scalars": scalars,
        "provenance": provenance,
        "conditions": conditions,
        "s2_prior": float(scalars["s2_prior"]),
        "df_prior": float(scalars["df_prior"]),
    }


def _fit_reference(reference, formula):
    """dreampy's fit of the reference data: (fit, fit after ebayes, warnings, formula)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = dp.fit_models(
            reference["expression"].to_numpy(),
            formula,
            reference["metadata"],
            gene_names=reference["genes"],
            reml=True,
            ddf="Satterthwaite",
            show_progress=False,
        )
        fit_eb = dp.ebayes(fit)
    return fit, fit_eb, list(caught), formula


@pytest.fixture(scope="module")
def fits_by_order(reference):
    """The fit under each order of the random effects: (fit, fit after ebayes, warnings, formula)."""
    return {order: _fit_reference(reference, formula) for order, formula in FORMULAS.items()}


@pytest.fixture(params=list(FORMULAS))
def fits(request, fits_by_order):
    """One order at a time: (fit, fit after ebayes, warnings, formula)."""
    return fits_by_order[request.param]


# =============================================================================
# The reference
# =============================================================================


def test_reference_files_come_from_the_expected_versions(reference):
    provenance = reference["provenance"]
    found = provenance.get("variancepartition_version")
    assert found == EXPECTED_VARIANCEPARTITION, (
        f"The reference files were written by variancePartition {found}; "
        f"{EXPECTED_VARIANCEPARTITION} is required. {REGENERATE}"
    )
    found = provenance.get("lme4_version")
    assert found == EXPECTED_LME4, (
        f"The reference files were written by lme4 {found}; {EXPECTED_LME4} is required. {REGENERATE}"
    )
    assert provenance.get("environment_file") == EXPECTED_ENVIRONMENT_FILE, provenance
    assert provenance.get("ddf") == "Satterthwaite", provenance
    assert provenance.get("reml") == "TRUE", provenance


def test_reference_design_has_exactly_one_coincident_pair_of_levels(reference):
    """The case under test: one cohort is one donor, and nothing else coincides."""
    metadata = reference["metadata"]
    provenance = reference["provenance"]

    cohorts_per_donor = metadata.groupby("donor")["cohort"].nunique()
    assert (cohorts_per_donor == 1).all(), "a donor is in more than one cohort"
    ages_per_donor = metadata.groupby("donor")["age"].nunique()
    assert (ages_per_donor == 1).all(), "age varies within a donor"

    coincident = [
        (donor, cohort)
        for donor in metadata["donor"].unique()
        for cohort in metadata["cohort"].unique()
        if ((metadata["donor"] == donor) == (metadata["cohort"] == cohort)).all()
    ]
    assert coincident == [(provenance["coincident_donor"], provenance["coincident_cohort"])], (
        coincident
    )

    # The two variables are different groupings, each with levels to spare.
    n_donors, n_cohorts = metadata["donor"].nunique(), metadata["cohort"].nunique()
    assert 2 < n_cohorts < n_donors < len(metadata)
    assert int(reference["scalars"]["n_donors"]) == n_donors
    assert int(reference["scalars"]["n_cohorts"]) == n_cohorts


def test_reference_fit_ran_without_a_warning_or_a_dropped_gene(reference):
    assert len(reference["conditions"]) == 0, reference["conditions"].to_dict("records")
    assert int(reference["scalars"]["n_genes"]) == len(reference["genes"])
    assert int(reference["scalars"]["n_not_finite"]) == 0
    assert int(reference["scalars"]["n_rdf_below_one"]) == 0


def test_reference_has_genes_at_zero_of_every_kind(reference):
    """Genes with neither variance at zero, with one, with the other, and with both."""
    donor_zero = _r_theta(reference, "donor") < ZERO_THETA
    cohort_zero = _r_theta(reference, "cohort") < ZERO_THETA
    counts = {
        "neither": int(np.sum(~donor_zero & ~cohort_zero)),
        "donor only": int(np.sum(donor_zero & ~cohort_zero)),
        "cohort only": int(np.sum(~donor_zero & cohort_zero)),
        "both": int(np.sum(donor_zero & cohort_zero)),
    }
    assert all(n > 0 for n in counts.values()), counts


def test_reference_thetas_are_either_at_zero_or_well_away_from_it(reference):
    """No reference theta lies within a factor of ten of ZERO_THETA, so nothing hangs on its value."""
    for grouping in GROUPINGS:
        theta = _r_theta(reference, grouping)
        near = (theta > ZERO_THETA / 10) & (theta < ZERO_THETA * 10)
        assert not near.any(), (grouping, reference["genes"][near].tolist(), theta[near].tolist())
        # Every theta at zero is within the tolerance used to compare thetas.
        assert np.all(theta[theta < ZERO_THETA] < TOL_THETA["atol"]), grouping


def test_reference_residual_variance_is_sigma_squared(reference):
    ref = reference["fit"]
    _compare(
        np.sqrt(ref["varcomp_resid"].to_numpy()),
        ref["sigma"],
        "reference: resid against sigma",
        genes=reference["genes"],
        rtol=1e-12,
    )


# =============================================================================
# The model dreampy fits
# =============================================================================


def test_dreampy_fits_the_model_as_written(reference, fits):
    """A mixed model with both random effects, in either order, and nothing removed."""
    fit, _fit_eb, caught, _formula = fits
    assert fit.method == "lmm"
    formula = fit.formula.replace(" ", "")
    assert "(1|donor)" in formula and "(1|cohort)" in formula, fit.formula
    assert list(fit.coef_names) == COEF_NAMES
    assert fit.theta is not None and sorted(fit.theta) == sorted(GROUPINGS), fit.theta
    for grouping in GROUPINGS:
        assert fit.theta[grouping].shape == (len(reference["genes"]),)

    design_messages = [str(w.message) for w in caught if issubclass(w.category, dp.DesignWarning)]
    assert not design_messages, design_messages


def test_every_gene_is_fitted(reference, fits):
    """No failed gene, and none set aside for too few residual degrees of freedom."""
    fit, _fit_eb, _caught, _formula = fits
    assert list(fit.gene_names) == list(reference["genes"])
    not_fitted = fit.failed_genes()
    messages = {str(g): fit.fit_messages.get(g) for g in not_fitted} if len(not_fitted) else {}
    assert len(not_fitted) == 0, messages
    assert not np.any(fit.fit_status == dp.FitStatus.LOW_DF)
    assert not np.any(fit.fit_status == dp.FitStatus.FAILED)


# =============================================================================
# The criterion: dreampy's point is at least as good as R's
# =============================================================================


def test_dreampy_point_is_no_worse_than_the_point_of_dream_on_the_criterion(reference, fits):
    """
    For every gene, the REML criterion at dreampy's thetas is not above its value at R's.

    This is what agreement means where a comparison of thetas cannot settle it:
    whichever way a gene differs from R, dreampy has not stopped at a poorer point.
    The criterion is dreampy's own function, evaluated here and not taken from the fit.
    """
    fit, _fit_eb, _caught, formula = fits
    genes = reference["genes"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, _coef, Z, block_sizes, grouping_names, _clean, _notes = build_model_matrices(
            formula, reference["metadata"], verbose=False
        )
    assert sorted(grouping_names) == sorted(GROUPINGS), grouping_names
    block_sizes = list(block_sizes)
    weights = np.ones(X.shape[0])
    expression = reference["expression"].to_numpy()

    theta_py = np.column_stack(
        [np.asarray(fit.theta[name], dtype=float) for name in grouping_names]
    )
    theta_r = np.column_stack([_r_theta(reference, name) for name in grouping_names])
    assert np.all(np.isfinite(theta_py)) and np.all(theta_py >= 0), (
        "dreampy has a theta that is not usable"
    )

    def criterion(theta, y):
        return profile_loglik(theta, y, X, Z, weights, block_sizes, reml=True).deviance

    worse = []
    for g, gene in enumerate(genes):
        at_py = criterion(theta_py[g], expression[g])
        at_r = criterion(theta_r[g], expression[g])
        assert np.isfinite(at_py) and np.isfinite(at_r), (gene, at_py, at_r)
        if at_py > at_r + CRITERION_SLACK:
            worse.append(
                f"  {gene}: criterion at dreampy's point {at_py:.12f}, at R's {at_r:.12f}, "
                f"dreampy above by {at_py - at_r:.3g}; thetas {dict(zip(grouping_names, theta_py[g], strict=True))} "
                f"against {dict(zip(grouping_names, theta_r[g], strict=True))}"
            )
    assert not worse, (
        f"{len(worse)} of {len(genes)} genes: dreampy stopped at a poorer point than R "
        f"(allowed {CRITERION_SLACK:g}):\n" + "\n".join(worse)
    )


# =============================================================================
# Agreement with dream: the fit
# =============================================================================


@pytest.mark.parametrize("coef", COEF_NAMES)
def test_coefficients_match_dream(reference, fits, coef):
    fit, _fit_eb, _caught, _formula = fits
    i = COEF_NAMES.index(coef)
    _compare(
        fit.coefficients[:, i],
        reference["fit"][f"coef_{coef}"],
        f"coef {coef}",
        genes=reference["genes"],
        **TOL_COEF,
    )


@pytest.mark.parametrize("coef", COEF_NAMES)
def test_unscaled_standard_deviations_match_dream(reference, fits, coef):
    fit, _fit_eb, _caught, _formula = fits
    i = COEF_NAMES.index(coef)
    _compare(
        fit.stdev_unscaled[:, i],
        reference["fit"][f"stdev_unscaled_{coef}"],
        f"stdev_unscaled {coef}",
        genes=reference["genes"],
        **TOL_STDEV_UNSCALED,
    )


def test_residual_standard_deviation_matches_dream(reference, fits):
    fit, _fit_eb, _caught, _formula = fits
    _compare(fit.sigma, reference["fit"]["sigma"], "sigma", genes=reference["genes"], **TOL_SIGMA)


@pytest.mark.parametrize("grouping", GROUPINGS)
def test_variance_component_matches_dream(reference, fits, grouping):
    fit, _fit_eb, _caught, _formula = fits
    _compare(
        fit.theta[grouping],
        _r_theta(reference, grouping),
        f"theta {grouping}",
        genes=reference["genes"],
        **TOL_THETA,
    )


@pytest.mark.parametrize("grouping", GROUPINGS)
def test_genes_at_zero_are_the_same_as_in_dream(reference, fits, grouping):
    """A gene dream fits with no variance for a grouping has none in dreampy, and no other gene."""
    fit, _fit_eb, _caught, _formula = fits
    r_at_zero = _r_theta(reference, grouping) < ZERO_THETA
    py_at_zero = np.asarray(fit.theta[grouping]) < ZERO_THETA
    genes = reference["genes"]
    only_r = genes[r_at_zero & ~py_at_zero].tolist()
    only_py = genes[py_at_zero & ~r_at_zero].tolist()
    assert not only_r and not only_py, (
        f"{grouping}: at zero in R only: {only_r}; in dreampy only: {only_py}"
    )


def test_fit_status_is_success_or_boundary_and_follows_theta(reference, fits):
    """
    BOUNDARY where one of dreampy's own thetas is below its threshold, SUCCESS
    elsewhere; and a gene with both variances away from zero in R is a SUCCESS.
    """
    fit, _fit_eb, _caught, _formula = fits
    genes = reference["genes"]
    found = np.asarray(fit.fit_status).astype(int)

    own_boundary = np.zeros(len(genes), dtype=bool)
    for grouping in GROUPINGS:
        own_boundary |= np.asarray(fit.theta[grouping]) < BOUNDARY_THETA
    expected = np.where(own_boundary, int(dp.FitStatus.BOUNDARY), int(dp.FitStatus.SUCCESS))
    wrong = found != expected
    assert not wrong.any(), {
        str(g): (int(f), int(e))
        for g, f, e in zip(genes[wrong], found[wrong], expected[wrong], strict=True)
    }

    r_away = (_r_theta(reference, "donor") > ZERO_THETA) & (
        _r_theta(reference, "cohort") > ZERO_THETA
    )
    assert r_away.any()
    not_success = r_away & (found != int(dp.FitStatus.SUCCESS))
    assert not not_success.any(), genes[not_success].tolist()


def test_residual_degrees_of_freedom_match_dream(reference, fits):
    fit, _fit_eb, _caught, _formula = fits
    _compare(fit.df_resid_eb, reference["fit"]["rdf"], "rdf", genes=reference["genes"], **TOL_RDF)


@pytest.mark.parametrize("coef", COEF_NAMES)
def test_satterthwaite_degrees_of_freedom_match_dream(reference, fits, coef):
    fit, _fit_eb, _caught, _formula = fits
    i = COEF_NAMES.index(coef)
    _compare(
        fit.df_resid_test[:, i],
        reference["fit"][f"df_residual_{coef}"],
        f"df_residual {coef}",
        genes=reference["genes"],
        **TOL_SATT_DF,
    )


# =============================================================================
# Agreement with dream: empirical Bayes
# =============================================================================


def test_prior_variance_matches_dream(reference, fits):
    _fit, fit_eb, _caught, _formula = fits
    _compare([fit_eb.s2_prior], [reference["s2_prior"]], "s2_prior", **TOL_S2_PRIOR)


def test_prior_degrees_of_freedom_match_dream(reference, fits):
    _fit, fit_eb, _caught, _formula = fits
    _compare([fit_eb.df_prior], [reference["df_prior"]], "df_prior", **TOL_DF_PRIOR)


def test_posterior_variance_matches_dream(reference, fits):
    _fit, fit_eb, _caught, _formula = fits
    _compare(
        fit_eb.s2_post,
        reference["fit"]["s2_post"],
        "s2_post",
        genes=reference["genes"],
        **TOL_S2_POST,
    )


@pytest.mark.parametrize("coef", COEF_NAMES)
def test_total_degrees_of_freedom_match_dream(reference, fits, coef):
    """
    The total is the Satterthwaite value plus the prior degrees of freedom, so
    it carries the prior's difference from R, which is allowed at TOL_DF_PRIOR:
    R's search for the prior stops short of its optimum.
    """
    _fit, fit_eb, _caught, _formula = fits
    i = COEF_NAMES.index(coef)
    _compare(
        fit_eb.df_total[:, i],
        reference["fit"][f"df_total_{coef}"],
        f"df_total {coef}",
        genes=reference["genes"],
        atol=TOL_DF_PRIOR["rtol"] * reference["df_prior"],
        **TOL_DF_TOTAL,
    )


@pytest.mark.parametrize("coef", COEF_NAMES)
def test_moderated_t_matches_dream(reference, fits, coef):
    _fit, fit_eb, _caught, _formula = fits
    i = COEF_NAMES.index(coef)
    _compare(
        fit_eb.t[:, i], reference["fit"][f"t_{coef}"], f"t {coef}", reference["genes"], **TOL_T
    )


@pytest.mark.parametrize("coef", COEF_NAMES)
def test_moderated_p_value_matches_dream(reference, fits, coef):
    _fit, fit_eb, _caught, _formula = fits
    i = COEF_NAMES.index(coef)
    _compare(
        fit_eb.p_value[:, i],
        reference["fit"][f"p_{coef}"],
        f"p {coef}",
        reference["genes"],
        **TOL_P,
    )


@pytest.mark.parametrize("coef", COEF_NAMES)
def test_log_odds_match_dream(reference, fits, coef):
    _fit, fit_eb, _caught, _formula = fits
    i = COEF_NAMES.index(coef)
    _compare(
        fit_eb.lods[:, i],
        reference["fit"][f"lods_{coef}"],
        f"lods {coef}",
        reference["genes"],
        **TOL_LODS,
    )


# =============================================================================
# The order of the random effects
# =============================================================================

# What is compared between the two orders: label, where it is, tolerance.
_PER_COEFFICIENT = {
    "coef": ("fit", "coefficients", TOL_COEF),
    "stdev_unscaled": ("fit", "stdev_unscaled", TOL_STDEV_UNSCALED),
    "df_residual": ("fit", "df_resid_test", TOL_SATT_DF),
    "t": ("eb", "t", TOL_T),
}
_ORDER_SIDES = ("cohort first", "donor first")


@pytest.mark.parametrize("coef", COEF_NAMES)
@pytest.mark.parametrize("quantity", list(_PER_COEFFICIENT))
def test_the_order_of_the_random_effects_does_not_change_a_coefficient_statistic(
    reference, fits_by_order, quantity, coef
):
    """The two orders give one fit, to the tolerances used against R."""
    first, first_eb, _, _ = fits_by_order["donor_first"]
    second, second_eb, _, _ = fits_by_order["cohort_first"]
    assert list(first.coef_names) == list(second.coef_names) == COEF_NAMES
    which, field, tolerance = _PER_COEFFICIENT[quantity]
    i = COEF_NAMES.index(coef)
    a = getattr(second if which == "fit" else second_eb, field)[:, i]
    b = getattr(first if which == "fit" else first_eb, field)[:, i]
    _compare(a, b, f"order: {quantity} {coef}", reference["genes"], sides=_ORDER_SIDES, **tolerance)


def test_the_order_of_the_random_effects_does_not_change_the_variances(reference, fits_by_order):
    first, _first_eb, _, _ = fits_by_order["donor_first"]
    second, _second_eb, _, _ = fits_by_order["cohort_first"]
    genes = reference["genes"]
    _compare(second.sigma, first.sigma, "order: sigma", genes, sides=_ORDER_SIDES, **TOL_SIGMA)
    for grouping in GROUPINGS:
        _compare(
            second.theta[grouping],
            first.theta[grouping],
            f"order: theta {grouping}",
            genes,
            sides=_ORDER_SIDES,
            **TOL_THETA,
        )
    np.testing.assert_array_equal(np.asarray(second.fit_status), np.asarray(first.fit_status))
