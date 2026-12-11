"""
The Kenward-Roger degrees of freedom, compared with pbkrtest.

dreampy's lb_ddf is pbkrtest's Lb_ddf: the denominator degrees of freedom of
the test of one row of weights on the coefficients. This file compares it
with R on the Kenward-Roger configurations of the Design D reference
(tests/R/generate_design_d_refs.R), which are fitted to 18 of the 36
samples: 6 donors, each with one sample at each of three stages, and an age
for each donor.

    one_kr_unweighted    ~ stage + age + (1|donor)
    one_kr_weighted      ~ stage + age + (1|donor), with the weights
    two_kr_unweighted    ~ stage + age + (1|donor) + (1|batch)

dream falls back to Satterthwaite for no gene of these three, so the degrees
of freedom the reference holds are pbkrtest's. Seven rows are compared for
each gene: the three contrasts of the reference and the four coefficients.

What the file is for. In one_kr_unweighted the degrees of freedom of age are
exactly 4 for every gene: age varies between the 6 donors only, the design
is balanced, and 6 less the intercept and age leaves 4. One term of
pbkrtest's formula is then exactly zero, the formula divides by it, and the
result is 4 + 3 / infinity. A function that stops at that zero and reports
"no limit" gives a p-value from the normal distribution where the
t-distribution with 4 degrees of freedom is the right one.

Four comparisons.

1. At R's own estimates. lb_ddf is given the theta and sigma that lmer
   estimated, so the fit has no part in the comparison. Measured when this
   was written, with the function as pbkrtest has it: 6e-13 at most over the
   three configurations, 200 genes and seven rows. The tolerance is 1e-9.

2. A fit by fit_models with ddf="Kenward-Roger" on one_kr_unweighted,
   against dream: the degrees of freedom of age, and after ebayes its total
   degrees of freedom and p-value. The optimiser is part of this comparison,
   and the tolerances are those of the other fit-against-fit references in
   this suite.

3. A balanced design made here, 6 donors with 3 visits each and a group of 3
   donors against 3, where the answers are known without R: 4 for the group
   and 11 for the visit (18 less 6 donors less 1), whatever the variance of
   the donors.

4. What is returned when the degrees of freedom cannot be computed: NaN and
   no exception, for that row only. A value below zero is one that cannot
   be computed: the approximation has failed, and NaN says so. A value from
   zero to one is reported as 1; that limit is dreampy's own and not
   pbkrtest's.

Not compared here: tests of more than one row at once, which nothing in
dreampy asks for; the two configurations of the reference where dream falls
back to Satterthwaite; contrasts in a fit, which fit_models does not yet
take with Kenward-Roger.
"""

import functools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy import fitting
from dreampy.kenward_roger import (
    compute_kr_adjustment,
    compute_kr_ddf_for_all_coefficients,
    compute_vcov_beta_from_fit,
    lb_ddf,
)

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "dream_reference"

R_NAMES = {"stageearly": "stage_early", "stagelate": "stage_late"}

CONTRASTS = {
    "late_vs_early": "stage_late - stage_early",
    "disease_vs_control": "(stage_early + stage_late) / 2",
    "late_vs_ten_years": "stage_late - 10 * age",
}
COEFFICIENTS = ["(Intercept)", "stage_early", "stage_late", "age"]
ROWS = [*CONTRASTS, *COEFFICIENTS]

# configuration: formula, weighted
CONFIGURATIONS = {
    "one_kr_unweighted": ("~ stage + age + (1|donor)", False),
    "one_kr_weighted": ("~ stage + age + (1|donor)", True),
    "two_kr_unweighted": ("~ stage + age + (1|donor) + (1|batch)", False),
}

N_GENES = 200
N_SAMPLES = 18

# lb_ddf at R's estimates against R; 6e-13 at most when this was written
RTOL_AT_R_ESTIMATES = 1e-9

# Fit against fit, as in the other references of this suite
RTOL_DF_FIT_AGAINST_FIT = 5e-3
P_VALUE_FIT_AGAINST_FIT = dict(rtol=1e-3, atol=1e-6)

# The answers known without R, to the rounding of the arithmetic
ATOL_KNOWN_ANSWER = 1e-8

needs_kenward_roger = pytest.mark.skipif(
    not fitting.KENWARD_ROGER_AVAILABLE, reason="the Kenward-Roger module is not available"
)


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
    """The expression and the metadata of the 18 samples, and all the weights."""
    metadata = _read("metadata", 0)
    metadata = metadata[metadata["in_small"].astype(bool)]
    expression = _read("expression", 0)[list(metadata.index)]
    weights = _read("weights", 0)[list(metadata.index)]
    return expression, metadata, weights


def _per_gene(configuration):
    table = _read("gene")
    return table[table["configuration"] == configuration].set_index("gene")


def _reference(configuration, quantity):
    """R's values of one quantity, genes by the seven rows, under dreampy's names."""
    table = _read("fit")
    rows = table[table["configuration"] == configuration]
    wide = rows.pivot(index="gene", columns="column", values=quantity)
    return wide.rename(columns=R_NAMES).loc[list(_small()[0].index), ROWS]


def _assert_close(ours, theirs, what, rtol, atol=0.0):
    """Every entry within atol + rtol * |R's|; a failure names the worst genes."""
    theirs = theirs.loc[ours.index, ours.columns]
    a, b = ours.to_numpy(dtype=float), theirs.to_numpy(dtype=float)
    assert np.isfinite(b).all(), f"{what}: the reference is not finite"
    not_finite = ~np.isfinite(a)
    assert not not_finite.any(), (
        f"{what}: {int(not_finite.sum())} of {a.size} values are not finite; "
        f"the first: {a[not_finite][:3]} where R has {b[not_finite][:3]}"
    )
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
    raise AssertionError(
        f"{what}: {len(beyond)} of {len(ours)} genes are beyond rtol {rtol:g}, atol {atol:g}; "
        f"the furthest:\n{worst.head(8).to_string()}"
    )


# =============================================================================
# The reference is the one this file was written against
# =============================================================================


@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_the_reference_has_seven_rows_for_every_gene(configuration):
    theirs = _reference(configuration, "df_residual")
    assert theirs.shape == (N_GENES, len(ROWS))
    assert np.isfinite(theirs.to_numpy()).all()


@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_the_reference_was_fitted_to_eighteen_samples(configuration):
    table = _read("scalars")
    row = table[(table["configuration"] == configuration) & (table["key"] == "n_samples")]
    assert [float(v) for v in row["value"]] == [N_SAMPLES]
    assert _small()[0].shape == (N_GENES, N_SAMPLES)


@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_dream_kept_kenward_roger_for_every_gene_of_the_reference(configuration):
    # so the degrees of freedom of the reference are pbkrtest's
    estimates = _per_gene(configuration)
    assert not estimates["kr_fallback_by_rule"].astype(bool).any()
    assert set(estimates["kr_matrix_dream_used"]) == {"adjusted"}


def test_r_has_four_degrees_of_freedom_for_age_in_every_gene_without_weights():
    theirs = _reference("one_kr_unweighted", "df_residual")["age"]
    np.testing.assert_allclose(theirs.to_numpy(), 4.0, rtol=0, atol=1e-9)


def test_r_has_more_degrees_of_freedom_than_n_minus_p_for_some_rows_with_weights():
    # pbkrtest applies no upper limit, and neither does lb_ddf
    theirs = _reference("one_kr_weighted", "df_residual")
    assert theirs.to_numpy().max() > N_SAMPLES - len(COEFFICIENTS)


# =============================================================================
# 1. At R's own estimates
# =============================================================================


@functools.cache
def _design(configuration):
    formula, weighted = CONFIGURATIONS[configuration]
    _expression, metadata, _weights = _small()
    design = _quietly(dp.build_design, formula, metadata)
    assert list(design.coef_names) == COEFFICIENTS
    frame = _quietly(dp.make_contrasts, design, contrasts=CONTRASTS)
    assert list(frame.columns) == list(CONTRASTS)
    X = np.asarray(design.X, dtype=float)
    Z = np.asarray(design.Z, dtype=float)
    Z_blocks, start = [], 0
    for size in design.block_sizes:
        Z_blocks.append(Z[:, start : start + size])
        start += size
    return {
        "X": X,
        "Z_blocks": Z_blocks,
        "grouping_names": list(design.grouping_names),
        "rows": np.vstack([frame.to_numpy(dtype=float).T, np.eye(len(COEFFICIENTS))]),
        "weighted": weighted,
    }


@functools.cache
def _adjustment_at_r_estimates(configuration, gene):
    """The unadjusted covariance and the adjustment, at lmer's theta and sigma."""
    design = _design(configuration)
    estimates = _per_gene(configuration)
    # dream hands lmer weights with a mean of one
    weights = np.ones(N_SAMPLES)
    if design["weighted"]:
        weights = _small()[2].loc[gene].to_numpy(dtype=float)
    weights = weights / weights.mean()
    theta = np.array([estimates.loc[gene, f"theta_{g}"] for g in design["grouping_names"]])
    sigma = float(estimates.loc[gene, "lmer_sigma"])
    unadjusted = compute_vcov_beta_from_fit(
        X=design["X"], Z_blocks=design["Z_blocks"], theta=theta, sigma_e=sigma, weights=weights
    )
    adjustment = compute_kr_adjustment(
        theta=theta,
        sigma_e=sigma,
        vcov_beta=unadjusted,
        X=design["X"],
        Z_blocks=design["Z_blocks"],
        weights=weights,
        reml=True,
    )
    assert adjustment.success, f"{configuration}, {gene}: {adjustment.fallback_reason}"
    return unadjusted, adjustment


@functools.cache
def _lb_ddf_at_r_estimates(configuration):
    """lb_ddf of each of the seven rows, for every gene. Genes by rows."""
    rows = _design(configuration)["rows"]
    ours = {}
    for gene in _small()[0].index:
        unadjusted, adjustment = _adjustment_at_r_estimates(configuration, gene)
        ours[gene] = [
            _quietly(lb_ddf, row, unadjusted, adjustment.vcov_adj, adjustment.P, adjustment.W)
            for row in rows
        ]
    return pd.DataFrame.from_dict(ours, orient="index", columns=ROWS)


@functools.cache
def _adjustment_df_at_r_estimates(configuration):
    """The df the adjustment itself reports: the four coefficients. Genes by coefficients."""
    ours = {
        gene: _adjustment_at_r_estimates(configuration, gene)[1].df for gene in _small()[0].index
    }
    return pd.DataFrame.from_dict(ours, orient="index", columns=COEFFICIENTS)


@needs_kenward_roger
@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_at_r_estimates_no_row_is_without_limit(configuration):
    ours = _lb_ddf_at_r_estimates(configuration).to_numpy()
    assert not np.isinf(ours).any(), f"{int(np.isinf(ours).sum())} of {ours.size} are infinite"


@needs_kenward_roger
@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_at_r_estimates_the_degrees_of_freedom_agree_with_pbkrtest(configuration, row):
    _assert_close(
        _lb_ddf_at_r_estimates(configuration)[[row]],
        _reference(configuration, "df_residual")[[row]],
        f"{configuration}, Kenward-Roger degrees of freedom of {row} at R's estimates",
        rtol=RTOL_AT_R_ESTIMATES,
    )


@needs_kenward_roger
@pytest.mark.parametrize("coefficient", COEFFICIENTS)
@pytest.mark.parametrize("configuration", list(CONFIGURATIONS))
def test_at_r_estimates_the_adjustment_reports_the_degrees_of_freedom_of_pbkrtest(
    configuration, coefficient
):
    # the values fit_models takes: the df field of the adjustment
    _assert_close(
        _adjustment_df_at_r_estimates(configuration)[[coefficient]],
        _reference(configuration, "df_residual")[[coefficient]],
        f"{configuration}, df of the adjustment for {coefficient} at R's estimates",
        rtol=RTOL_AT_R_ESTIMATES,
    )


@needs_kenward_roger
def test_at_r_estimates_a_row_given_as_a_matrix_of_one_row_is_the_same():
    unadjusted, adjustment = _adjustment_at_r_estimates("one_kr_weighted", "gene_001")
    for row in _design("one_kr_weighted")["rows"]:
        as_vector = lb_ddf(row, unadjusted, adjustment.vcov_adj, adjustment.P, adjustment.W)
        as_matrix = lb_ddf(
            row.reshape(1, -1), unadjusted, adjustment.vcov_adj, adjustment.P, adjustment.W
        )
        assert as_vector == as_matrix


# =============================================================================
# 2. A fit against dream
# =============================================================================


@functools.cache
def _fit():
    """one_kr_unweighted fitted by fit_models, before and after ebayes."""
    expression, metadata, _weights = _small()
    fit = _quietly(
        dp.fit_models,
        expression.to_numpy(dtype=float),
        CONFIGURATIONS["one_kr_unweighted"][0],
        metadata,
        gene_names=np.array(expression.index),
        ddf="Kenward-Roger",
        show_progress=False,
    )
    return fit, _quietly(dp.ebayes, fit)


def _fitted(field, after_ebayes=False):
    fit = _fit()[1 if after_ebayes else 0]
    assert list(fit.test_names) == COEFFICIENTS
    return pd.DataFrame(getattr(fit, field), index=list(fit.gene_names), columns=COEFFICIENTS)


@needs_kenward_roger
def test_the_fit_used_kenward_roger_for_every_gene():
    assert list(_fit()[0].ddf_method_used) == ["Kenward-Roger"] * N_GENES


@needs_kenward_roger
def test_in_a_fit_no_coefficient_is_without_limit():
    ours = _fitted("df_resid_test").to_numpy()
    assert not np.isinf(ours).any(), f"{int(np.isinf(ours).sum())} of {ours.size} are infinite"


@needs_kenward_roger
def test_in_a_fit_the_degrees_of_freedom_of_age_agree_with_dream():
    _assert_close(
        _fitted("df_resid_test")[["age"]],
        _reference("one_kr_unweighted", "df_residual")[["age"]],
        "one_kr_unweighted, Kenward-Roger degrees of freedom of age in a fit",
        rtol=RTOL_DF_FIT_AGAINST_FIT,
    )


@needs_kenward_roger
def test_in_a_fit_the_degrees_of_freedom_of_age_are_four():
    np.testing.assert_allclose(
        _fitted("df_resid_test")["age"].to_numpy(), 4.0, rtol=0, atol=ATOL_KNOWN_ANSWER
    )


@needs_kenward_roger
def test_in_a_fit_the_total_degrees_of_freedom_of_age_agree_with_dream():
    _assert_close(
        _fitted("df_total", after_ebayes=True)[["age"]],
        _reference("one_kr_unweighted", "df_total")[["age"]],
        "one_kr_unweighted, total degrees of freedom of age after ebayes",
        rtol=RTOL_DF_FIT_AGAINST_FIT,
    )


@needs_kenward_roger
def test_in_a_fit_the_p_value_of_age_agrees_with_dream():
    _assert_close(
        _fitted("p_value", after_ebayes=True)[["age"]],
        _reference("one_kr_unweighted", "p_value")[["age"]],
        "one_kr_unweighted, p-value of age after ebayes",
        **P_VALUE_FIT_AGAINST_FIT,
    )


# =============================================================================
# 3. A balanced design where the answers are known
# =============================================================================

N_DONORS = 6
N_VISITS = 3
DONOR_THETAS = [0.0, 0.001, 0.3, 1.0, 2.5, 50.0]


@functools.cache
def _balanced(theta, sigma=0.7):
    """
    6 donors with 3 visits each; 3 donors are cases. The unadjusted
    covariance and the adjustment where the donor standard deviation is
    theta times sigma.
    """
    donor = np.repeat(np.arange(N_DONORS), N_VISITS)
    X = np.column_stack(
        [
            np.ones(N_DONORS * N_VISITS),
            (donor >= N_DONORS // 2).astype(float),
            np.tile(np.arange(N_VISITS, dtype=float), N_DONORS),
        ]
    )
    Z = (donor[:, None] == np.arange(N_DONORS)[None, :]).astype(float)
    weights = np.ones(len(X))
    unadjusted = compute_vcov_beta_from_fit(
        X=X, Z_blocks=[Z], theta=np.array([theta]), sigma_e=sigma, weights=weights
    )
    adjustment = compute_kr_adjustment(
        theta=np.array([theta]),
        sigma_e=sigma,
        vcov_beta=unadjusted,
        X=X,
        Z_blocks=[Z],
        weights=weights,
        reml=True,
    )
    assert adjustment.success, adjustment.fallback_reason
    return unadjusted, adjustment


def _balanced_lb_ddf(theta, column):
    unadjusted, adjustment = _balanced(theta)
    row = np.zeros(3)
    row[column] = 1.0
    return lb_ddf(row, unadjusted, adjustment.vcov_adj, adjustment.P, adjustment.W)


@needs_kenward_roger
@pytest.mark.parametrize("theta", DONOR_THETAS)
def test_a_group_of_three_donors_against_three_has_four_degrees_of_freedom(theta):
    # 6 donors less the intercept and the group
    assert _balanced_lb_ddf(theta, column=1) == pytest.approx(4.0, rel=0, abs=ATOL_KNOWN_ANSWER)


@needs_kenward_roger
@pytest.mark.parametrize("theta", DONOR_THETAS)
def test_a_visit_within_donors_has_eleven_degrees_of_freedom(theta):
    # 18 samples less 6 donors less the visit
    assert _balanced_lb_ddf(theta, column=2) == pytest.approx(11.0, rel=0, abs=ATOL_KNOWN_ANSWER)


@needs_kenward_roger
@pytest.mark.parametrize("theta", DONOR_THETAS)
def test_the_adjustment_reports_four_and_eleven(theta):
    df = _balanced(theta)[1].df
    np.testing.assert_allclose(df[1:], [4.0, 11.0], rtol=0, atol=ATOL_KNOWN_ANSWER)


# =============================================================================
# 4. Where the degrees of freedom cannot be computed, and the lower limit
# =============================================================================


def _unit(column):
    row = np.zeros(3)
    row[column] = 1.0
    return row


@needs_kenward_roger
def test_a_row_of_zeros_has_no_degrees_of_freedom_and_does_not_raise():
    # L V0 L' is zero and cannot be inverted
    unadjusted, adjustment = _balanced(1.0)
    df = lb_ddf(np.zeros(3), unadjusted, adjustment.vcov_adj, adjustment.P, adjustment.W)
    assert np.isnan(df)


@needs_kenward_roger
@pytest.mark.parametrize("column", [0, 1, 2])
def test_no_uncertainty_in_the_variance_parameters_gives_nan_and_not_infinity(column):
    # W of zeros: the formula is 0 / 0. The answer is not "no limit": it is
    # that there is no answer.
    unadjusted, adjustment = _balanced(1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # and no warning of a division by zero
        df = lb_ddf(
            _unit(column),
            unadjusted,
            adjustment.vcov_adj,
            adjustment.P,
            np.zeros_like(adjustment.W),
        )
    assert np.isnan(df)


@needs_kenward_roger
def test_no_variance_parameters_at_all_gives_nan():
    unadjusted, adjustment = _balanced(1.0)
    df = lb_ddf(_unit(1), unadjusted, adjustment.vcov_adj, [], np.zeros((0, 0)))
    assert np.isnan(df)


def _one_coefficient_without_variance():
    """The balanced case with the row and column of the group set to zero."""
    unadjusted, adjustment = _balanced(1.0)
    degenerate = unadjusted.copy()
    degenerate[1, :] = 0.0
    degenerate[:, 1] = 0.0
    return degenerate, adjustment


@needs_kenward_roger
def test_a_coefficient_that_cannot_be_computed_is_nan_among_the_coefficients():
    degenerate, adjustment = _one_coefficient_without_variance()
    df = compute_kr_ddf_for_all_coefficients(
        degenerate, adjustment.vcov_adj, adjustment.P, adjustment.W
    )
    assert np.isnan(df[1])


@needs_kenward_roger
def test_a_coefficient_that_cannot_be_computed_leaves_the_others_as_they_are():
    degenerate, adjustment = _one_coefficient_without_variance()
    df = compute_kr_ddf_for_all_coefficients(
        degenerate, adjustment.vcov_adj, adjustment.P, adjustment.W
    )
    alone = [
        lb_ddf(_unit(column), degenerate, adjustment.vcov_adj, adjustment.P, adjustment.W)
        for column in (0, 2)
    ]
    assert np.isfinite(alone).all()
    assert [df[0], df[2]] == alone


@needs_kenward_roger
@pytest.mark.parametrize("column", [0, 1, 2])
def test_a_value_below_one_is_reported_as_one(column):
    # Ten times the uncertainty in the variance parameters: pbkrtest's
    # formula gives 0.56, 0.4 and 1.1. The limit is dreampy's own.
    unadjusted, adjustment = _balanced(1.0)
    df = lb_ddf(_unit(column), unadjusted, adjustment.vcov_adj, adjustment.P, 10.0 * adjustment.W)
    expected = [1.0, 1.0, 1.1][column]
    assert df == pytest.approx(expected, rel=0, abs=ATOL_KNOWN_ANSWER)


@needs_kenward_roger
@pytest.mark.parametrize("column", [0, 1, 2])
def test_a_value_below_zero_is_nan_and_not_one(column):
    # The covariance of the variance parameters with its sign turned:
    # pbkrtest's formula gives -5.6, -4 and -11. Degrees of freedom below
    # zero mean nothing, and the lower limit is not to hide them.
    unadjusted, adjustment = _balanced(1.0)
    df = lb_ddf(_unit(column), unadjusted, adjustment.vcov_adj, adjustment.P, -adjustment.W)
    assert np.isnan(df)
