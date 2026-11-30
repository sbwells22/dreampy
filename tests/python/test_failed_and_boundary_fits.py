"""
What a failed fit and a boundary fit look like in the output.

A gene's fit has one of three statuses:

    SUCCESS   the fit converged, with every variance component above zero
    BOUNDARY  the fit converged, with at least one variance component
              estimated at zero. This is a valid result.
    FAILED    the fit raised an error, did not converge, or has a residual
              variance that is zero or not finite

The rules tested here:

    1. Every fitted statistic of a FAILED gene is NaN, whether or not the
       optimiser left numbers behind. Its status, its message and its average
       expression are kept.
    2. The message says which kind of failure it was.
    3. A FAILED gene takes no part in empirical Bayes: it gets no moderated
       statistics, and the other genes come out as if it were not there.
    4. ebayes() warns once per call, with the number of failed genes.
    5. failed_genes() lists FAILED genes only. successful_genes() lists SUCCESS
       and BOUNDARY genes.
    6. The multi-assay summary counts boundary fits as successes and reports
       how many there are in a column of their own.
    7. Variance-component arrays hold NaN, not 0, for a gene with no estimate.
       This includes the arrays estimate_weights() returns.

limma has no status. It gives a gene with a residual variance of exactly zero
a moderated t-statistic and warns the analyst to filter. dreampy gives that
gene NaN and warns. The difference is deliberate: a warning alone can be
ignored, and a missing value cannot be misread.

The fits are assembled from per-gene result dictionaries written out below,
of the kind the fitter returns, so no optimiser is run. Real data does not
supply failed genes to test with: in the Wells 2025 and Perez 2022 validation
runs of 30 Nov 2026, none of 151,799 gene fits failed.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from dreampy.de_types import DEResult, FitStatus, create_de_fit_from_results
from dreampy.ebayes import ebayes
from dreampy.preprocessing import estimate_weights

RTOL = 1e-12

COEF_NAMES = ["(Intercept)", "condition"]
RE_NAMES = ["donor", "batch"]
N_SAMPLES = 6
N_ORDINARY = 12

# The three ways a gene can fail.
NOT_CONVERGED = "not_converged"
ZERO_VARIANCE = "zero_variance"
RAISED_ERROR = "raised_error"
FAILURE_KINDS = [NOT_CONVERGED, ZERO_VARIANCE, RAISED_ERROR]
ERROR_TEXT = "LinAlgError: singular matrix"


def _fitted_gene(index, **overrides):
    """A per-gene result as the mixed-model fitter returns it, with every number present."""
    rng = np.random.default_rng([11, index])
    sigma = float(rng.uniform(0.4, 1.6))
    result = {
        "sigma": sigma,
        "Amean": 5.0 + 0.25 * index,
        "converged": True,
        "hit_lower_bound": False,
        "beta": rng.normal(0.0, 1.0, size=2),
        "stdev_unscaled": rng.uniform(0.2, 0.5, size=2),
        "df_resid": float(rng.uniform(8.0, 12.0)),
        "df_satterthwaite": rng.uniform(6.0, 10.0, size=2),
        "ddf_method": "Satterthwaite",
        "sigma_u": {"donor": 0.4, "batch": 0.2},
        "theta": {"donor": 0.4 / sigma, "batch": 0.2 / sigma},
    }
    result.update(overrides)
    return result


def _error_gene():
    """A result for a gene whose fit raised an error. Mirrors fitting._make_failed_gene_dict."""
    return {
        "sigma": np.nan,
        "Amean": 4.5,
        "converged": False,
        "hit_lower_bound": False,
        "beta": np.full(2, np.nan),
        "stdev_unscaled": np.full(2, np.nan),
        "df_resid": np.nan,
        "df_satterthwaite": None,
        "ddf_method": None,
        "sigma_u": {},
        "theta": {},
        "error": ERROR_TEXT,
    }


def _failed_gene(kind, index):
    if kind == NOT_CONVERGED:
        return _fitted_gene(index, converged=False)
    if kind == ZERO_VARIANCE:
        return _fitted_gene(index, sigma=0.0)
    if kind == RAISED_ERROR:
        return _error_gene()
    raise ValueError(kind)


def _boundary_gene(index):
    """A converged fit whose donor component is estimated at zero."""
    base = _fitted_gene(index)
    return _fitted_gene(
        index,
        hit_lower_bound=True,
        sigma_u={"donor": 0.0, "batch": 0.2},
        theta={"donor": 0.0, "batch": 0.2 / base["sigma"]},
    )


def _assemble(results, names, method="lmm"):
    design = np.column_stack([np.ones(N_SAMPLES), np.tile([0.0, 1.0], N_SAMPLES // 2)])
    return create_de_fit_from_results(
        results,
        np.array(names),
        np.array([f"s{i}" for i in range(N_SAMPLES)]),
        "~ condition + (1|donor) + (1|batch)" if method == "lmm" else "~ condition",
        design,
        COEF_NAMES,
        method=method,
        reml=True,
    )


def _ordinary():
    names = [f"ok{i:02d}" for i in range(N_ORDINARY)]
    return [_fitted_gene(i) for i in range(N_ORDINARY)], names


def _mixed_fit():
    """Twelve ordinary genes, one boundary gene, and one gene failing in each way."""
    results, names = _ordinary()
    results.append(_boundary_gene(20))
    names.append("boundary")
    for offset, kind in enumerate(FAILURE_KINDS):
        results.append(_failed_gene(kind, 30 + offset))
        names.append(kind)
    return _assemble(results, names), results, names


def _clean_fit():
    """The same genes without the three failed ones."""
    results, names = _ordinary()
    results.append(_boundary_gene(20))
    names.append("boundary")
    return _assemble(results, names)


def _ebayes_expecting_the_failure_warning(fit):
    with pytest.warns(UserWarning, match="failed"):
        return ebayes(fit)


# =============================================================================
# 1 and 2. The fit object
# =============================================================================


@pytest.mark.parametrize("kind", FAILURE_KINDS)
def test_failed_gene_has_no_fitted_statistics(kind):
    """
    Every fitted statistic of a failed gene is NaN.

    A fit that did not converge, and a fit with zero residual variance, both
    come back from the fitter with numbers in them. Those numbers used to be
    kept and went on to receive t-statistics and p-values. A gene whose fit
    raised an error used to report variance components of exactly 0, which
    reads as "no donor effect".
    """
    fit, results, names = _mixed_fit()
    i = names.index(kind)

    assert fit.fit_status[i] == FitStatus.FAILED
    assert np.all(np.isnan(fit.coefficients[i]))
    assert np.all(np.isnan(fit.stdev_unscaled[i]))
    assert np.isnan(fit.sigma[i])
    assert np.isnan(fit.df_resid_eb[i])
    assert np.all(np.isnan(fit.df_resid_test[i]))
    for coef in COEF_NAMES:
        assert np.isnan(fit.df_satterthwaite[coef][i]), coef
    for re_name in RE_NAMES:
        assert np.isnan(fit.sigma_u[re_name][i]), re_name
        assert np.isnan(fit.theta[re_name][i]), re_name

    # The average expression describes the data, not the fit, and is kept.
    assert fit.ave_expr[i] == results[i]["Amean"]


def test_failure_message_says_what_happened():
    """
    The stored message tells the three kinds of failure apart.

    A zero-variance gene used to carry the message "Fit did not converge",
    although its fit had converged.
    """
    fit, _, _ = _mixed_fit()

    assert "did not converge" in fit.fit_messages[NOT_CONVERGED].lower()

    zero_message = fit.fit_messages[ZERO_VARIANCE].lower()
    assert "residual variance" in zero_message
    assert "zero" in zero_message
    assert "did not converge" not in zero_message

    assert fit.fit_messages[RAISED_ERROR] == ERROR_TEXT

    # Only failed genes have a message.
    assert set(fit.fit_messages) == set(FAILURE_KINDS)


def test_fitted_genes_keep_their_values():
    """
    Masking touches failed genes only.

    In particular a boundary gene keeps its zero: a variance component
    estimated at zero is reported as 0, not as NaN. This test passed before
    the changes tested in this file and has to keep passing.
    """
    fit, results, names = _mixed_fit()

    for name in ["ok00", "ok07", "boundary"]:
        i = names.index(name)
        expected = results[i]
        np.testing.assert_array_equal(fit.coefficients[i], expected["beta"])
        np.testing.assert_array_equal(fit.stdev_unscaled[i], expected["stdev_unscaled"])
        assert fit.sigma[i] == expected["sigma"]
        assert fit.df_resid_eb[i] == expected["df_resid"]
        np.testing.assert_array_equal(fit.df_resid_test[i], expected["df_satterthwaite"])
        for re_name in RE_NAMES:
            assert fit.sigma_u[re_name][i] == expected["sigma_u"][re_name]
            assert fit.theta[re_name][i] == expected["theta"][re_name]

    i = names.index("boundary")
    assert fit.fit_status[i] == FitStatus.BOUNDARY
    assert fit.sigma_u["donor"][i] == 0.0
    assert fit.theta["donor"][i] == 0.0


def test_fixed_effects_fit_masks_failed_genes_too():
    """
    The same rule holds for a fixed-effects fit, which has no variance components.
    """
    results, names = _ordinary()
    for result in results:
        del result["sigma_u"], result["theta"], result["df_satterthwaite"]
        result["ddf_method"] = None
    failed = _fitted_gene(31, sigma=0.0)
    del failed["sigma_u"], failed["theta"], failed["df_satterthwaite"]
    failed["ddf_method"] = None
    results.append(failed)
    names.append(ZERO_VARIANCE)

    fit = _assemble(results, names, method="lm")
    i = names.index(ZERO_VARIANCE)

    assert fit.sigma_u is None
    assert fit.theta is None
    assert fit.fit_status[i] == FitStatus.FAILED
    assert np.all(np.isnan(fit.coefficients[i]))
    assert np.all(np.isnan(fit.stdev_unscaled[i]))
    assert np.isnan(fit.sigma[i])
    assert np.isnan(fit.df_resid_eb[i])
    assert np.all(np.isnan(fit.df_resid_test[i]))
    assert np.all(np.isfinite(fit.coefficients[:N_ORDINARY]))


# =============================================================================
# 3 and 4. Empirical Bayes
# =============================================================================


def test_ebayes_gives_failed_genes_no_statistics():
    """
    After ebayes, a failed gene has NaN for every moderated statistic.

    Fitted genes, the boundary gene included, have finite values. A
    zero-variance gene used to receive a moderated t-statistic and a p-value.
    """
    fit, _, names = _mixed_fit()
    failed = np.array([name in FAILURE_KINDS for name in names])

    fit_eb = _ebayes_expecting_the_failure_warning(fit)

    for field_name in ["t", "p_value", "z_std", "lods", "df_total"]:
        values = getattr(fit_eb, field_name)
        assert np.all(np.isnan(values[failed])), field_name
        assert np.all(np.isfinite(values[~failed])), field_name
    assert np.all(np.isnan(fit_eb.s2_post[failed]))
    assert np.all(np.isfinite(fit_eb.s2_post[~failed]))


def test_failed_genes_do_not_change_the_other_genes():
    """
    The other genes come out exactly as if the failed genes were not there.

    A fit that did not converge used to contribute its residual variance to
    the prior, and its t-statistic to the prior of the B-statistic.
    """
    fit, _, names = _mixed_fit()
    kept = np.array([name not in FAILURE_KINDS for name in names])

    fit_eb = _ebayes_expecting_the_failure_warning(fit)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        clean_eb = ebayes(_clean_fit())

    np.testing.assert_allclose(fit_eb.s2_prior, clean_eb.s2_prior, rtol=RTOL)
    np.testing.assert_allclose(fit_eb.df_prior, clean_eb.df_prior, rtol=RTOL)
    np.testing.assert_allclose(fit_eb.var_prior, clean_eb.var_prior, rtol=RTOL)
    for field_name in ["s2_post", "df_total", "t", "p_value", "z_std", "lods"]:
        np.testing.assert_allclose(
            getattr(fit_eb, field_name)[kept],
            getattr(clean_eb, field_name),
            rtol=RTOL,
            err_msg=field_name,
        )


def test_ebayes_warns_once_with_the_number_of_failed_genes():
    """
    ebayes gives one warning per call when any gene failed.

    It states how many genes failed, that their statistics are NaN, and where
    to find out which and why. Nothing used to tell the user that genes had
    failed.
    """
    fit, _, _ = _mixed_fit()

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        ebayes(fit)

    messages = [str(w.message) for w in record]
    assert len(messages) == 1, messages
    assert issubclass(record[0].category, UserWarning)
    assert "3 of 16 genes" in messages[0]
    assert "NaN" in messages[0]
    assert "failed_genes()" in messages[0]
    assert "fit_messages" in messages[0]


def test_ebayes_does_not_warn_when_no_gene_failed():
    """
    A fit with boundary genes and no failed gene gives no warning.

    This test passed before the changes tested in this file and has to keep
    passing.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ebayes(_clean_fit())


# =============================================================================
# 5 and 6. Listing and counting genes by status
# =============================================================================


def test_boundary_fits_are_successes_not_failures():
    """
    failed_genes() lists failed genes only, and successful_genes() includes
    boundary fits.

    Boundary fits used to be listed as failures. In the Perez 2022 validation
    run, 39% of all gene fits are boundary fits, so a user who dropped
    fit.failed_genes() discarded that share of valid results.
    """
    fit, _, names = _mixed_fit()

    assert sorted(fit.failed_genes()) == sorted(FAILURE_KINDS)

    expected_successes = [name for name in names if name not in FAILURE_KINDS]
    assert list(fit.successful_genes()) == expected_successes
    assert "boundary" in fit.successful_genes()


def test_multi_assay_summary_counts_boundary_fits_as_successes():
    """
    The per-assay summary counts boundary fits under n_success and reports
    their number in a new column, n_boundary.

    n_failed used to count every gene that was not a plain success. The
    existing columns keep their names and order, and the new column is added
    after them.
    """
    mixed, _, _ = _mixed_fit()
    result = DEResult(
        fits={"mixed": mixed, "clean": _clean_fit()},
        assay_order=["mixed", "clean"],
    )

    summary = result.summary().set_index("assay")

    assert list(result.summary().columns) == [
        "assay",
        "n_genes",
        "n_samples",
        "n_success",
        "n_failed",
        "eb_applied",
        "n_boundary",
    ]
    assert summary.loc["mixed", "n_genes"] == 16
    assert summary.loc["mixed", "n_success"] == 13
    assert summary.loc["mixed", "n_boundary"] == 1
    assert summary.loc["mixed", "n_failed"] == 3
    assert summary.loc["clean", "n_genes"] == 13
    assert summary.loc["clean", "n_success"] == 13
    assert summary.loc["clean", "n_boundary"] == 1
    assert summary.loc["clean", "n_failed"] == 0
    # n_success and n_failed together account for every gene.
    assert np.all(summary["n_success"] + summary["n_failed"] == summary["n_genes"])


# =============================================================================
# 7. The arrays estimate_weights returns
# =============================================================================


def test_estimate_weights_reports_nan_components_for_a_gene_with_no_estimate(monkeypatch):
    """
    estimate_weights returns theta and sigma_u for each gene. A gene whose fit
    gave no estimate reports NaN there, not 0.

    The per-gene fitter is replaced by a stand-in that returns one failed gene
    among ordinary ones, so the test does not depend on finding an input that
    makes a real fit fail.
    """
    n_genes, n_donors = 40, 6
    metadata = pd.DataFrame(
        {
            "condition": np.tile(["a", "b"], n_donors),
            "donor": np.repeat([f"d{i}" for i in range(n_donors)], 2),
        },
        index=[f"s{i:02d}" for i in range(2 * n_donors)],
    )
    n_samples = len(metadata)
    rng = np.random.default_rng(11)
    log2_cpm = rng.uniform(2.0, 10.0, size=(n_genes, 1)) + rng.normal(0, 0.3, (n_genes, n_samples))
    lib_size = np.full(n_samples, 1e6)
    failed_index = 0

    def stand_in_fitter(Y, X, Z, block_sizes, re_names=None, **kwargs):
        mean = Y.mean(axis=1)
        results = []
        for g in range(Y.shape[0]):
            # Residual standard deviation falls smoothly with expression.
            sigma = 0.2 + 1.0 / (1.0 + mean[g])
            results.append(
                {
                    "sigma": sigma,
                    "Amean": mean[g],
                    "fitted_values": np.full(Y.shape[1], mean[g]),
                    "converged": True,
                    "hit_lower_bound": False,
                    "theta": dict.fromkeys(re_names, 0.5),
                    "sigma_u": dict.fromkeys(re_names, 0.5 * sigma),
                }
            )
        results[failed_index] = {
            "sigma": np.nan,
            "Amean": mean[failed_index],
            "fitted_values": np.full(Y.shape[1], np.nan),
            "converged": False,
            "hit_lower_bound": False,
            "theta": {},
            "sigma_u": {},
            "error": ERROR_TEXT,
        }
        return results

    monkeypatch.setattr("dreampy.fitting.fit_genes_parallel", stand_in_fitter)

    weights, info = estimate_weights(
        log2_cpm, "~ condition + (1|donor)", metadata, lib_size, span=0.5, quiet=True
    )

    assert weights.shape == (n_genes, n_samples)
    assert list(info["theta"]) == list(info["sigma_u"])
    assert len(info["theta"]) == 1
    fitted = np.arange(n_genes) != failed_index
    for values in (*info["theta"].values(), *info["sigma_u"].values()):
        assert np.isnan(values[failed_index])
        assert np.all(np.isfinite(values[fitted]))
    for values in info["theta"].values():
        np.testing.assert_array_equal(values[fitted], np.full(n_genes - 1, 0.5))
