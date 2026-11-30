"""
Variance shrinkage compared with limma on constructed inputs.

Each test calls squeezeVar or eBayes directly and compares the result with
limma::squeezeVar or limma::eBayes run on the same input. The inputs, limma's
results and limma's warnings are all read from the reference files, so Python
and R are given exactly the same numbers.

Reference files   tests/data/limma_reference/d6_*.csv
Written by        tests/R/generate_d6_refs.R
Environment       envs/r_reference_0_1_2.yml (R 4.5.2, limma 3.66.0)
Provenance        tests/data/limma_reference/d6_provenance.csv, checked by a test,
                  and d6_session_info.txt, for people to read

The cases, by identifier in the reference files:

    c01  variances with low spread             infinite prior, equal to the mean
    c02  six identical variances               infinite prior
    c03  c01 through eBayes                    t, p and B-statistic
    c04  an ordinary input                     anchor: must not move
    c05  one very small variance               floored at 1e-5 times the median
    c06  one exact zero                        kept and floored, with a warning
    c07  one exact zero, unequal df            kept and floored, no warning
    c08  more than half zero                   second warning, absolute floor
    c09  every variance zero                   second warning, prior of 1e-5
    c10  two variances                         not shrunk
    c11  one gene with df 0                    left out of the prior, gets the prior
    c12  one gene with df 0, variance missing  as c11
    c13  one gene with a missing variance      left out, its posterior is missing
    c14 to c16  as c11 to c13, unequal df
    c17  c01 plus a gene with df 0             that gene gets the prior too
    c18  one gene with missing df              left out, its posterior is missing
    c19  as c18, unequal df                    dreampy departs from limma; see its test

The inputs are constructed, not simulated. With simulated equal-variance genes
the infinite-prior case arises only about half the time.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from scipy.stats import t as t_dist

from dreampy.ebayes import eBayes, squeezeVar

REFERENCE_DIR = Path(__file__).parent.parent / "data" / "limma_reference"

# The limma version the reference files must come from. The R script has the
# same value and stops on any other. To move to a new limma, change both in
# one commit and review every reference value that changes.
EXPECTED_LIMMA = "3.66.0"

# Agreement with R where both sides compute a closed form.
RTOL = 1e-10

# Agreement with R where both sides run a one-dimensional search for the prior
# degrees of freedom. R's optimize stops within about 1.2e-4 of the optimum by
# default; dreampy's search runs to 1e-10. The largest difference seen in these
# cases is 1.8e-4, in c07, where the optimum lies on the lower limit of the
# search and R stops just short of it.
RTOL_SEARCH = 1e-3


def _load_reference():
    """Read the reference files into {case: {quantity: array}} and {case: [warnings]}."""
    values = pd.read_csv(
        REFERENCE_DIR / "d6_values.csv",
        dtype={"case": str, "quantity": str},
        float_precision="round_trip",
    )
    reference = {}
    for (case, quantity), rows in values.groupby(["case", "quantity"], sort=False):
        ordered = rows.sort_values("position")
        reference.setdefault(case, {})[quantity] = ordered["value"].to_numpy(dtype=float)

    conditions = pd.read_csv(REFERENCE_DIR / "d6_conditions.csv", dtype=str)
    errors = conditions[conditions["kind"] == "error"]
    assert errors.empty, f"limma raised an error in a reference case:\n{errors}"
    limma_warnings = {case: [] for case in reference}
    for row in conditions[conditions["kind"] == "warning"].itertuples():
        limma_warnings[row.case].append(row.message)
    return reference, limma_warnings


REFERENCE, LIMMA_WARNINGS = _load_reference()


def _squeeze(case):
    """Run squeezeVar on a case's inputs. Returns the result and any warning messages."""
    ref = REFERENCE[case]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        s2_post, s2_prior, df_prior = squeezeVar(ref["input_sigma_sq"], ref["input_df"])
    return s2_post, s2_prior, df_prior, [str(w.message) for w in record]


def _assert_same_warnings(case, messages):
    """dreampy warns exactly when limma does, and carries limma's wording."""
    expected = LIMMA_WARNINGS[case]
    assert len(messages) == len(expected), (
        f"{case}: limma gave {len(expected)} warning(s) {expected}, "
        f"dreampy gave {len(messages)}: {messages}"
    )
    for limma_message, message in zip(expected, messages, strict=True):
        assert limma_message in message, f"{case}: expected {limma_message!r} in {message!r}"


def test_reference_files_come_from_the_expected_limma_version():
    """
    The reference files were written by the limma version these tests assume.

    The R script refuses to run under another version. This catches reference
    files that were produced some other way, or after that check was changed.
    """
    path = REFERENCE_DIR / "d6_provenance.csv"
    how_to_fix = (
        f"Regenerate the reference files with limma {EXPECTED_LIMMA}: build the "
        "environment in envs/r_reference_0_1_2.yml and run "
        "'Rscript tests/R/generate_d6_refs.R' from the repository root."
    )
    assert path.exists(), f"{path} is missing. {how_to_fix}"

    provenance = pd.read_csv(path, dtype=str).set_index("key")["value"]
    assert "limma_version" in provenance.index, f"{path} has no limma_version row. {how_to_fix}"
    found = provenance["limma_version"]
    assert found == EXPECTED_LIMMA, (
        f"The reference files were written by limma {found}; these tests expect "
        f"{EXPECTED_LIMMA}. {how_to_fix}"
    )


# (case, tolerance). The tolerance is RTOL_SEARCH where the prior degrees of
# freedom come from a numerical search, which is the unequal-df path.
SQUEEZE_CASES = [
    pytest.param("c01", RTOL, id="c01-low_spread_gives_infinite_prior"),
    pytest.param("c02", RTOL, id="c02-identical_values_give_infinite_prior"),
    pytest.param("c04", RTOL, id="c04-ordinary_input_is_unchanged"),
    pytest.param("c05", RTOL, id="c05-small_value_is_floored"),
    pytest.param("c06", RTOL, id="c06-zero_is_kept_floored_and_warned"),
    pytest.param("c07", RTOL_SEARCH, id="c07-zero_with_unequal_df"),
    pytest.param("c08", RTOL, id="c08-more_than_half_zero"),
    pytest.param("c09", RTOL, id="c09-all_zero"),
    pytest.param("c11", RTOL, id="c11-zero_df_gene"),
    pytest.param("c12", RTOL, id="c12-zero_df_gene_missing_variance"),
    pytest.param("c13", RTOL, id="c13-missing_variance"),
    pytest.param("c14", RTOL_SEARCH, id="c14-zero_df_gene_unequal_df"),
    pytest.param("c15", RTOL_SEARCH, id="c15-zero_df_gene_missing_variance_unequal_df"),
    pytest.param("c16", RTOL_SEARCH, id="c16-missing_variance_unequal_df"),
    pytest.param("c17", RTOL, id="c17-zero_df_gene_under_infinite_prior"),
    pytest.param("c18", RTOL, id="c18-missing_df"),
]


@pytest.mark.parametrize("case, rtol", SQUEEZE_CASES)
def test_squeezevar_matches_limma(case, rtol):
    """
    squeezeVar gives limma's prior, limma's posterior variances and limma's warnings.

    An infinite prior has to be infinite in both, and a missing posterior
    variance has to be missing in both.
    """
    ref = REFERENCE[case]

    s2_post, s2_prior, df_prior, messages = _squeeze(case)

    _assert_same_warnings(case, messages)
    np.testing.assert_allclose(df_prior, ref["df_prior"][0], rtol=rtol, err_msg="df_prior")
    np.testing.assert_allclose(s2_prior, ref["s2_prior"][0], rtol=rtol, err_msg="s2_prior")
    np.testing.assert_allclose(s2_post, ref["s2_post"], rtol=rtol, err_msg="s2_post")


def test_ebayes_statistics_under_an_infinite_prior():
    """
    Moderated statistics under an infinite prior match limma::eBayes (case c03).

    The total degrees of freedom are capped at the pooled value, never
    infinite, and the B-statistic uses limma's separate formula for an
    infinite prior. dreampy used to give these genes their residual degrees of
    freedom and unmoderated t-statistics.
    """
    ref = REFERENCE["c03"]
    n_genes = len(ref["input_sigma_sq"])
    assert LIMMA_WARNINGS["c03"] == []

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = eBayes(
            ref["input_coefficients"].reshape(n_genes, 1),
            ref["input_stdev_unscaled"].reshape(n_genes, 1),
            ref["input_sigma_sq"],
            ref["input_df"],
        )

    assert np.isposinf(ref["df_prior"][0])
    np.testing.assert_allclose(result.df_prior, ref["df_prior"][0], rtol=RTOL)
    np.testing.assert_allclose(result.s2_prior, ref["s2_prior"][0], rtol=RTOL)
    np.testing.assert_allclose(result.s2_post, ref["s2_post"], rtol=RTOL)
    np.testing.assert_allclose(result.df_total.ravel(), ref["df_total"], rtol=RTOL)
    np.testing.assert_allclose(result.t.ravel(), ref["t"], rtol=RTOL, atol=1e-14)
    np.testing.assert_allclose(result.p_value.ravel(), ref["p_value"], rtol=RTOL)
    np.testing.assert_allclose(np.ravel(result.var_prior), ref["coef_var_prior"], rtol=RTOL)
    np.testing.assert_allclose(result.lods.ravel(), ref["lods"], rtol=RTOL)

    # z_std is not a limma quantity. It is the normal quantile with the same
    # two-sided p-value as t, keeping the sign of t.
    t = result.t.ravel()
    expected_z = np.sign(t) * norm.isf(t_dist.sf(np.abs(t), df=ref["df_total"]))
    assert np.all(np.isfinite(result.z_std))
    np.testing.assert_allclose(result.z_std.ravel(), expected_z, rtol=RTOL, atol=1e-14)


def test_zero_is_shrunk_from_its_own_value_not_from_the_floor():
    """
    The floor is used to estimate the prior, not to compute the gene's posterior.

    Cases c05 and c06 differ only in their first variance, 1e-9 and 0. Both are
    floored to the same value, so limma gives them the same prior. Their first
    posterior variances differ, because each is computed from the original
    value. This checks that the reference shows that, and that dreampy does it.
    """
    tiny, zero = REFERENCE["c05"], REFERENCE["c06"]
    assert tiny["s2_prior"][0] == zero["s2_prior"][0]
    assert tiny["s2_post"][0] != zero["s2_post"][0]

    s2_post, s2_prior, df_prior, _ = _squeeze("c06")

    expected = df_prior * s2_prior / (zero["input_df"][0] + df_prior)
    np.testing.assert_allclose(s2_post[0], expected, rtol=RTOL)
    np.testing.assert_allclose(s2_post[0], zero["s2_post"][0], rtol=RTOL)


def test_zero_with_unequal_df_equals_the_floored_input():
    """
    With unequal degrees of freedom a zero is floored at 1e-12 times the median
    of the positive values (case c07).

    This check needs no reference and so can be tight: the prior for the input
    with the zero is the prior for the same input with the zero replaced by
    that floor value. The comparison with limma itself is in
    test_squeezevar_matches_limma, at the looser tolerance a search allows.
    """
    ref = REFERENCE["c07"]
    sigma_sq, df = ref["input_sigma_sq"], ref["input_df"]
    assert sigma_sq[0] == 0.0

    _, s2_prior, df_prior, messages = _squeeze("c07")

    floored = sigma_sq.copy()
    floored[0] = 1e-12 * np.median(sigma_sq[sigma_sq > 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, s2_prior_floored, df_prior_floored = squeezeVar(floored, df)

    assert messages == []
    np.testing.assert_allclose(df_prior, df_prior_floored, rtol=RTOL)
    np.testing.assert_allclose(s2_prior, s2_prior_floored, rtol=RTOL)


def test_fewer_than_three_variances_are_not_shrunk():
    """
    One or two variances are returned as they are, with 0 prior degrees of
    freedom (case c10).

    limma returns the variances themselves as the prior variance. dreampy
    returns one number there, their median, which is the value limma's eBayes
    goes on to use. dreampy used to shrink two variances toward each other.
    """
    ref = REFERENCE["c10"]
    assert len(ref["s2_prior"]) == len(ref["input_sigma_sq"]) == 2

    s2_post, s2_prior, df_prior, messages = _squeeze("c10")

    _assert_same_warnings("c10", messages)
    assert df_prior == ref["df_prior"][0] == 0.0
    np.testing.assert_array_equal(s2_post, ref["s2_post"])
    np.testing.assert_allclose(s2_prior, np.median(ref["s2_prior"]), rtol=RTOL)


def test_missing_df_with_unequal_df_elsewhere_departs_from_limma():
    """
    A gene with missing degrees of freedom is ignored, whichever path the
    other genes take (case c19). Here dreampy departs from limma on purpose.

    limma never produces such a gene itself. Given one, it picks its method by
    comparing the smallest and largest degrees of freedom, both of which are
    then missing, so it treats the degrees of freedom as equal and uses the
    equal-df estimator although the other genes have 8 and 12. Its prior
    degrees of freedom are 5.518.

    dreampy uses missing degrees of freedom to mark a gene whose fit failed.
    It leaves that gene out and treats the others as it would without it:
    here, with the unequal-df estimator, giving about 5.587. The failed gene's
    posterior variance is missing, as it is in limma.
    """
    ref = REFERENCE["c19"]
    sigma_sq, df = ref["input_sigma_sq"], ref["input_df"]
    assert np.isnan(df[0]) and len(set(df[1:])) > 1

    s2_post, s2_prior, df_prior, messages = _squeeze("c19")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s2_post_rest, s2_prior_rest, df_prior_rest = squeezeVar(sigma_sq[1:], df[1:])

    assert messages == []
    assert np.isnan(s2_post[0]) and np.isnan(ref["s2_post"][0])
    np.testing.assert_allclose(df_prior, df_prior_rest, rtol=RTOL)
    np.testing.assert_allclose(s2_prior, s2_prior_rest, rtol=RTOL)
    np.testing.assert_allclose(s2_post[1:], s2_post_rest, rtol=RTOL)


def test_missing_df_gene_gets_no_variance_under_an_infinite_prior():
    """
    A gene with missing degrees of freedom gets a missing posterior variance
    even when the prior is infinite.

    Under an infinite prior every fitted gene receives the prior variance,
    including a gene with 0 degrees of freedom (case c17). A gene whose degrees
    of freedom are missing was not fitted, and must not be handed a number.
    This rule is dreampy's own; limma has no such gene.
    """
    ref = REFERENCE["c01"]
    sigma_sq = np.concatenate([ref["input_sigma_sq"], [np.nan]])
    df = np.concatenate([ref["input_df"], [np.nan]])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s2_post, s2_prior, df_prior = squeezeVar(sigma_sq, df)

    assert np.isposinf(df_prior)
    np.testing.assert_allclose(s2_prior, ref["s2_prior"][0], rtol=RTOL)
    np.testing.assert_allclose(s2_post[:-1], ref["s2_post"], rtol=RTOL)
    assert np.isnan(s2_post[-1])
