"""
A random intercept beside a numeric covariate (item D11).

Design cleaning compares each grouping variable with each fixed term and drops
the grouping variable when the two map one-to-one onto each other. That is
right when the fixed term is a factor: its indicator columns span the same
space as the groups, and the variance component cannot be told apart from the
fixed effects. It is wrong for a numeric covariate, which adds a single column.
With k groups the group indicators span k - 1 dimensions beyond the intercept,
so the two coincide only when k is 2.

dreampy 0.1.1 applied the rule to numeric covariates too. A formula such as
~ age + (1|donor), with a different age for every donor, lost its donor term
with the message "collinear with fixed effect 'age'" and was fitted as a
fixed-effects model, treating repeated samples from one donor as independent.
When two donors happened to share an age, the term survived.

Rules tested here:

    1. A numeric covariate with more than two distinct values never causes a
       grouping variable to be dropped.
    2. A factor that matches the groups one-to-one still does, with the same
       warning as before.
    3. A numeric covariate with exactly two distinct values, one per group,
       still does. Such a column spans the same space as the two groups. A
       boolean column is numeric to the design builder and is covered by this.
    4. fit_models and estimate_weights both build their design through
       build_model_matrices, so both keep the term.
    5. The fit of ~ age + (1|donor) agrees with variancePartition::dream.

dreamlet has no check of a grouping variable against a fixed term at all; its
dropRedundantTerms compares fixed-effect columns only. Rules 2 and 3 are
dreampy's own.

Reference files   tests/data/dream_reference/d11_*.csv
Written by        tests/R/generate_d11_refs.R
Environment       envs/r_reference_0_1_2.yml (R 4.5.2, variancePartition 1.40.2)
Provenance        tests/data/dream_reference/d11_provenance.csv, checked by a
                  test, and d11_session_info.txt, for people to read

The reference data is simulated in R: 12 donors with 3 samples each, every
donor a different age, 60 genes, unweighted. Python reads the expression matrix
that R wrote, so both fit the same numbers.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy.design import build_model_matrices
from dreampy.preprocessing import estimate_weights

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "dream_reference"

# The variancePartition version the reference files must come from. The R
# script has the same value and stops on any other. To move to a new version,
# change both in one commit and review every reference value that changes.
EXPECTED_VARIANCEPARTITION = "1.40.2"

REGENERATE = (
    "Generate the reference files from the repository root, with the R "
    "environment of envs/r_reference_0_1_2.yml active: "
    "Rscript tests/R/generate_d11_refs.R"
)

FORMULA = "~ age + (1|donor)"
COEF_NAMES = ["(Intercept)", "age"]

# Tolerances against R. These are the values the Design B test uses for the
# same quantities, except the prior degrees of freedom, where R's search stops
# within about 1.2e-4 of its optimum (see test_ebayes_limma_reference.py).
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


# =============================================================================
# Helpers
# =============================================================================


def _repeated_measures(values_by_donor, per_donor=2, covariate="age"):
    """Metadata with one row per sample: a donor column and one donor-level covariate."""
    n_donors = len(values_by_donor)
    donors = [f"d{i:02d}" for i in range(n_donors)]
    n_samples = n_donors * per_donor
    return pd.DataFrame(
        {
            "donor": np.repeat(donors, per_donor),
            covariate: np.repeat(np.asarray(values_by_donor), per_donor),
        },
        index=[f"s{i:02d}" for i in range(n_samples)],
    )


def _build(formula, metadata):
    """Run build_model_matrices quietly and return its seven results."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_model_matrices(formula, metadata, verbose=False)


def _assert_donor_kept(formula, metadata):
    n_donors = metadata["donor"].nunique()
    _X, _coef, Z, block_sizes, re_names, formula_clean, notes = _build(formula, metadata)
    dropped = [note for note in notes if "random effect" in note and "Dropped" in note]
    assert not dropped, f"The donor term was dropped: {dropped}"
    assert "(1|donor)" in formula_clean.replace(" ", ""), formula_clean
    assert re_names == ["donor"]
    assert block_sizes == [n_donors]
    assert Z is not None and Z.shape == (len(metadata), n_donors)
    # One indicator per sample: each sample belongs to exactly one donor.
    np.testing.assert_array_equal(Z.sum(axis=1), np.ones(len(metadata)))


def _assert_donor_dropped(formula, metadata, fixed_term):
    X, coef_names, Z, block_sizes, re_names, formula_clean, notes = _build(formula, metadata)
    assert Z is None and block_sizes is None and re_names is None
    assert "donor" not in formula_clean, formula_clean
    expected = f"collinear with fixed effect '{fixed_term}'"
    assert any("(1|donor)" in note and expected in note for note in notes), notes
    # The fixed term itself stays in the design.
    assert X.shape[0] == len(metadata)
    assert any(name.startswith(fixed_term) for name in coef_names), coef_names


# =============================================================================
# 1. A numeric covariate does not cause the grouping variable to be dropped
# =============================================================================

DIFFERENT_AGES = [31, 44, 52, 60, 67, 73]


def test_donor_term_is_kept_when_every_donor_has_a_different_age():
    """The case that 0.1.1 got wrong: six donors, six different ages."""
    metadata = _repeated_measures(DIFFERENT_AGES)
    _assert_donor_kept(FORMULA, metadata)


def test_no_collinearity_warning_when_every_donor_has_a_different_age():
    metadata = _repeated_measures(DIFFERENT_AGES)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_model_matrices(FORMULA, metadata, verbose=True)
    messages = [str(w.message) for w in caught]
    assert not any("collinear" in m for m in messages), messages


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([0.5, 1.5, 2.5], id="three_groups_float"),
        pytest.param([1, 2, 3], id="three_groups_integer"),
        pytest.param([10, 20, 30, 40, 50, 60, 70, 80], id="eight_groups"),
    ],
)
def test_donor_term_is_kept_for_any_numeric_covariate_with_more_than_two_values(values):
    """Three groups are enough: one numeric column cannot span two dimensions."""
    metadata = _repeated_measures(values, covariate="x")
    _assert_donor_kept("~ x + (1|donor)", metadata)


def test_donor_term_is_kept_when_every_sample_has_a_different_value():
    """A covariate that varies within donors is not one-to-one with them. Anchor."""
    metadata = _repeated_measures(DIFFERENT_AGES)
    metadata["x"] = np.linspace(0.0, 1.0, len(metadata))
    _assert_donor_kept("~ x + (1|donor)", metadata)


# =============================================================================
# Anchors: designs in which the term was already kept
# =============================================================================


def test_donor_term_is_kept_when_two_donors_share_an_age():
    metadata = _repeated_measures([31, 44, 44, 60, 67, 73])
    _assert_donor_kept(FORMULA, metadata)


def test_donor_term_is_kept_beside_a_donor_level_factor():
    metadata = _repeated_measures(["m", "f", "m", "f", "m", "f"], covariate="sex")
    _assert_donor_kept("~ sex + (1|donor)", metadata)


# =============================================================================
# 2. A factor that matches the groups one-to-one still drops the term
# =============================================================================


@pytest.mark.parametrize("as_category", [False, True], ids=["text", "categorical"])
def test_donor_term_is_dropped_for_a_factor_that_matches_the_donors(as_category):
    metadata = _repeated_measures(["a", "b", "c", "d", "e", "f"], covariate="clinic")
    if as_category:
        metadata["clinic"] = metadata["clinic"].astype("category")
    _assert_donor_dropped("~ clinic + (1|donor)", metadata, "clinic")


# =============================================================================
# 3. Two groups and a two-valued numeric covariate still drops the term
# =============================================================================


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([0, 1], id="integer"),
        pytest.param([0.25, 4.0], id="float"),
        pytest.param([False, True], id="boolean"),
    ],
)
def test_donor_term_is_dropped_for_two_donors_and_a_two_valued_covariate(values):
    metadata = _repeated_measures(values, per_donor=4, covariate="x")
    _assert_donor_dropped("~ x + (1|donor)", metadata, "x")


# =============================================================================
# 4. The same through fit_models and estimate_weights
# =============================================================================


def _simulated_expression(metadata, n_genes, seed):
    """Expression with a donor effect, so the donor component is not at zero."""
    rng = np.random.default_rng(seed)
    codes = pd.factorize(metadata["donor"])[0]
    n_donors = codes.max() + 1
    donor_effect = rng.normal(0.0, 1.0, size=(n_genes, n_donors))
    noise = rng.normal(0.0, 0.5, size=(n_genes, len(metadata)))
    return 8.0 + donor_effect[:, codes] + noise


def test_fit_models_fits_a_mixed_model_when_every_donor_has_a_different_age():
    metadata = _repeated_measures(DIFFERENT_AGES, per_donor=3)
    n_genes = 8
    expression = _simulated_expression(metadata, n_genes, seed=5)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = dp.fit_models(expression, FORMULA, metadata, ddf="Satterthwaite", show_progress=False)

    assert fit.method == "lmm"
    assert "(1|donor)" in fit.formula.replace(" ", ""), fit.formula
    assert list(fit.coef_names) == COEF_NAMES
    assert fit.theta is not None and list(fit.theta) == ["donor"]
    assert fit.theta["donor"].shape == (n_genes,)
    assert np.all(np.isfinite(fit.theta["donor"]))
    # The data has a donor effect twice the size of the noise; a fit that
    # ignored the donors could not report one.
    assert np.median(fit.theta["donor"]) > 0.5


def test_estimate_weights_keeps_the_donor_term_when_every_donor_has_a_different_age():
    metadata = _repeated_measures(DIFFERENT_AGES, per_donor=3)
    n_genes, n_samples = 40, len(metadata)
    rng = np.random.default_rng(6)
    log2_cpm = _simulated_expression(metadata, n_genes, seed=7) + rng.uniform(
        -3.0, 3.0, size=(n_genes, 1)
    )
    lib_size = np.full(n_samples, 1.0e6)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weights, info = estimate_weights(
            log2_cpm, FORMULA, metadata, lib_size, span=0.5, quiet=True
        )

    assert weights.shape == (n_genes, n_samples)
    assert "(1|donor)" in info["formula_clean"].replace(" ", ""), info["formula_clean"]
    assert info["theta"] is not None and list(info["theta"]) == ["donor"]


# =============================================================================
# 5. Agreement with variancePartition::dream
# =============================================================================


def _require(path):
    if not path.is_file():
        pytest.fail(f"Reference file not found: {path}. {REGENERATE}")
    return path


def _key_values(path):
    table = pd.read_csv(_require(path), dtype=str)
    return dict(zip(table["key"], table["value"], strict=True))


@pytest.fixture(scope="module")
def reference():
    """The inputs R fitted and the results it got."""
    expression = pd.read_csv(
        _require(REFERENCE_DIR / "d11_expression.csv"),
        index_col="gene",
        float_precision="round_trip",
    )
    metadata = pd.read_csv(
        _require(REFERENCE_DIR / "d11_metadata.csv"),
        index_col="sample",
        dtype={"donor": str},
        float_precision="round_trip",
    )
    fit = pd.read_csv(
        _require(REFERENCE_DIR / "d11_fit.csv"),
        index_col="gene",
        float_precision="round_trip",
    )
    scalars = _key_values(REFERENCE_DIR / "d11_scalars.csv")

    assert list(expression.columns) == list(metadata.index), "samples differ between files"
    assert list(fit.index) == list(expression.index), "genes differ between files"
    assert np.all(np.isfinite(expression.to_numpy()))
    # The condition this item is about: every donor has a different age.
    ages = metadata.groupby("donor")["age"].unique()
    assert all(len(a) == 1 for a in ages), "age varies within a donor"
    assert metadata["age"].nunique() == metadata["donor"].nunique()
    assert metadata["donor"].nunique() > 2

    return {
        "expression": expression,
        "metadata": metadata,
        "fit": fit,
        "s2_prior": float(scalars["s2_prior"]),
        "df_prior": float(scalars["df_prior"]),
    }


@pytest.fixture(scope="module")
def fits(reference):
    """dreampy's fit of the same data, before and after empirical Bayes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = dp.fit_models(
            reference["expression"].to_numpy(),
            FORMULA,
            reference["metadata"],
            gene_names=reference["expression"].index.to_numpy(),
            reml=True,
            ddf="Satterthwaite",
            show_progress=False,
        )
        fit_eb = dp.ebayes(fit)
    return fit, fit_eb


def _compare(actual, expected, label, **tolerance):
    """assert_allclose that first requires every value on both sides to be finite."""
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape, f"{label}: {actual.shape} against {expected.shape}"
    assert np.all(np.isfinite(expected)), f"{label}: the reference has values that are not finite"
    assert np.all(np.isfinite(actual)), f"{label}: dreampy has values that are not finite"
    np.testing.assert_allclose(actual, expected, err_msg=label, **tolerance)


def test_reference_files_come_from_the_expected_variancepartition():
    provenance = _key_values(REFERENCE_DIR / "d11_provenance.csv")
    found = provenance.get("variancepartition_version")
    assert found == EXPECTED_VARIANCEPARTITION, (
        f"The reference files were written by variancePartition {found}; "
        f"{EXPECTED_VARIANCEPARTITION} is required. {REGENERATE}"
    )


def test_dreampy_fits_the_reference_data_as_a_mixed_model(fits):
    fit, _fit_eb = fits
    assert fit.method == "lmm"
    assert "(1|donor)" in fit.formula.replace(" ", ""), fit.formula
    assert list(fit.coef_names) == COEF_NAMES
    assert len(fit.failed_genes()) == 0, fit.fit_messages


def test_coefficients_match_dream(reference, fits):
    fit, _fit_eb = fits
    for i, name in enumerate(COEF_NAMES):
        _compare(
            fit.coefficients[:, i], reference["fit"][f"coef_{name}"], f"coef {name}", **TOL_COEF
        )


def test_unscaled_standard_deviations_match_dream(reference, fits):
    fit, _fit_eb = fits
    for i, name in enumerate(COEF_NAMES):
        _compare(
            fit.stdev_unscaled[:, i],
            reference["fit"][f"stdev_unscaled_{name}"],
            f"stdev_unscaled {name}",
            **TOL_STDEV_UNSCALED,
        )


def test_residual_standard_deviation_matches_dream(reference, fits):
    fit, _fit_eb = fits
    _compare(fit.sigma, reference["fit"]["sigma"], "sigma", **TOL_SIGMA)


def test_donor_variance_component_matches_dream(reference, fits):
    """dream reports the donor variance; dreampy's theta is its square root over sigma."""
    fit, _fit_eb = fits
    ref = reference["fit"]
    r_theta = np.sqrt(ref["varcomp_donor"].to_numpy()) / ref["sigma"].to_numpy()
    _compare(fit.theta["donor"], r_theta, "theta donor", **TOL_THETA)
    _compare(
        np.sqrt(ref["varcomp_resid"].to_numpy()),
        ref["sigma"],
        "reference: resid against sigma",
        rtol=1e-12,
    )


def test_boundary_genes_are_the_same_as_in_dream(reference, fits):
    """A gene dream fits with no donor variance is at the boundary in dreampy, and no other."""
    fit, _fit_eb = fits
    r_at_zero = reference["fit"]["varcomp_donor"].to_numpy() == 0
    py_at_zero = fit.theta["donor"] < 1e-5
    assert r_at_zero.any(), (
        "the reference has no boundary gene; the simulation was meant to give some"
    )
    np.testing.assert_array_equal(py_at_zero, r_at_zero)


def test_residual_degrees_of_freedom_match_dream(reference, fits):
    fit, _fit_eb = fits
    _compare(fit.df_resid_eb, reference["fit"]["rdf"], "rdf", **TOL_RDF)


def test_satterthwaite_degrees_of_freedom_match_dream(reference, fits):
    fit, _fit_eb = fits
    for i, name in enumerate(COEF_NAMES):
        _compare(
            fit.df_resid_test[:, i],
            reference["fit"][f"df_residual_{name}"],
            f"df_residual {name}",
            **TOL_SATT_DF,
        )


def test_prior_matches_dream(reference, fits):
    _fit, fit_eb = fits
    _compare([fit_eb.s2_prior], [reference["s2_prior"]], "s2_prior", **TOL_S2_PRIOR)
    _compare([fit_eb.df_prior], [reference["df_prior"]], "df_prior", **TOL_DF_PRIOR)


def test_posterior_variance_matches_dream(reference, fits):
    _fit, fit_eb = fits
    _compare(fit_eb.s2_post, reference["fit"]["s2_post"], "s2_post", **TOL_S2_POST)


def test_moderated_statistics_match_dream(reference, fits):
    _fit, fit_eb = fits
    ref = reference["fit"]
    for i, name in enumerate(COEF_NAMES):
        _compare(fit_eb.df_total[:, i], ref[f"df_total_{name}"], f"df_total {name}", **TOL_DF_TOTAL)
        _compare(fit_eb.t[:, i], ref[f"t_{name}"], f"t {name}", **TOL_T)
        _compare(fit_eb.p_value[:, i], ref[f"p_{name}"], f"p {name}", **TOL_P)
        _compare(fit_eb.lods[:, i], ref[f"lods_{name}"], f"lods {name}", **TOL_LODS)
