"""
Results Interface for Differential Expression Analysis for dreampy

This module provides functions to extract and format results from fitted
dream/dreamlet models.

Key functions:
- get_results(): Extract differentially expressed genes from a single fit
- get_results_multi_assay(): Combine results across cell types with global FDR
- summarize_fits(): One row for each assay of a dictionary of fits

References:
- limma::topTable()
- variancePartition::topTable()
- dreamlet::topTable()
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd

from .de_types import DEFit, FitStatus, _is_failed
from .ebayes import t_statistic_and_p_value

__all__ = [
    "get_results",
    "get_results_multi_assay",
    "summarize_fits",
]


def get_results(
    fit: DEFit,
    coef: str | None = None,
    assay_name: str | None = None,
    adjust_method: str = "BH",
    sort_by: str = "p",
) -> pd.DataFrame:
    """
    The results table of one tested column of a fit: a row for every feature.

    Parameters
    ----------
    fit : DEFit
        A fit from fit_models(), before or after ebayes().
    coef : str, optional
        The name of the column to test: a contrast or a coefficient, any
        name in ``fit.test_names``. One name; a position or a list is not
        accepted. It may be left out only on a fit without contrasts that
        has exactly one column to test, which is its one column other than
        the intercept, or its only column.
    assay_name : str, optional
        Adds an ``assay`` column with this name. If None and
        ``fit.assay_name`` is set, that name is used.
    adjust_method : str
        "BH" (default), "bonferroni", "holm" or "none". The adjustment is
        made within the column, over the rows whose p-value is finite.
    sort_by : str
        "p" (default), "adj_p", "logfc" or "t" (by absolute value), "b", or
        "none" for the order of the fit. Missing values come last.

    Returns
    -------
    pd.DataFrame
        One row for each feature, with the columns, in this order:

        - assay: the assay name, if there is one
        - id: the feature
        - logfc: the estimate of the column
        - ave_expr: average expression, if the fit has it
        - t, p_value, adj_p_val
        - b, z_std: the log-odds and the standardised z-score, if ebayes()
          was run
        - status: "success", "boundary", "failed" or "low_df". The last two
          are features without a usable fit; their statistics are NaN
        - statistics: which statistics the row holds. "moderated": ebayes()
          was run and its prior degrees of freedom are above zero.
          "ordinary": ebayes() was not run, or was run on fewer than three
          features and shrank nothing. "unavailable": the feature has a fit
          and this column has no test degrees of freedom, so there is an
          estimate and a t and no p-value. A feature without a fit carries
          the word of the rest of the table
        - ddf_method: for a mixed model, what produced the feature's test
          degrees of freedom (``fit.ddf_method_used``)

    Raises
    ------
    TypeError
        If coef is not a name.
    ValueError
        If coef is not a tested column of the fit, if it is left out where
        there is more than one column to test, or if the fit is empty.

    Notes
    -----
    After ebayes() the table holds the fit's own t, p, log-odds and z_std.
    Without it, t is the estimate over sigma times the unscaled standard
    deviation and p uses the test degrees of freedom of the column
    (``fit.df_resid_test``), which for a mixed model are its Satterthwaite or
    Kenward-Roger degrees of freedom. A standard error that is not a positive
    finite number gives NaN for t and p.

    A row is left out of the adjustment when its p-value is not finite,
    whatever its ``statistics`` says.

    After ebayes() with a prior of zero degrees of freedom the statistics are
    called ordinary. Their degrees of freedom are still limited to the pooled
    residual degrees of freedom, as limma limits them, so a p-value can
    differ slightly from that of the same fit without ebayes().

    Examples
    --------
    >>> fit = ebayes(fit_models(adata, "~ treatment + (1|donor)"))
    >>> table = get_results(fit, coef="treatment")
    >>> significant = table[table["adj_p_val"] < 0.05]
    """
    table = _table_of_one_fit(fit, coef, assay_name)
    return _adjust_sort_and_order(table, adjust_method, sort_by)


def get_results_multi_assay(
    fits: dict[str, DEFit],
    coef: str,
    adjust_method: str = "BH",
    sort_by: str = "p",
    on_missing: str = "raise",
) -> pd.DataFrame:
    """
    The results tables of several assays, one under another, adjusted together.

    Parameters
    ----------
    fits : dict of str to DEFit
        The fit of each assay, by assay name. A fit's own ``assay_name``, if
        set, is used in place of its key. There is one fit to an assay name.
    coef : str
        The name of the column to test, in every assay. Required.
    adjust_method : str
        As for get_results(). The adjustment is across all the assays.
    sort_by : str
        As for get_results().
    on_missing : str
        What to do with an assay whose fit does not have the column, as
        happens when a contrast was skipped for an assay. "raise" (default)
        raises, naming the column and the assay. "skip" leaves the assay
        out, with a warning; if no assay is left it raises.

    Returns
    -------
    pd.DataFrame
        The columns of get_results(), with ``assay`` first. ``ddf_method`` is
        there if any assay is a mixed model, and is None for the rows of a
        fixed-effects assay.

    Raises
    ------
    TypeError
        If coef is not a name.
    ValueError
        If an assay lacks the column and on_missing is "raise"; if no assay
        has it; if some fits have had ebayes() and others not, which are not
        put in one table and are for the caller to split; if two fits come
        to the same assay name; if there is no assay; and whatever
        get_results() raises for an assay.
    """
    if on_missing not in ("raise", "skip"):
        raise ValueError(f"on_missing must be 'raise' or 'skip', got {on_missing!r}")

    named = _fits_by_assay_name(fits)

    if not isinstance(coef, str):
        available = "; ".join(
            f"{name}: {_what_can_be_asked_for(*_tested_columns(fit))}" for name, fit in named
        )
        raise TypeError(
            f"coef must be the name of one tested column, got {coef!r}. "
            f"{available or 'No assays were given.'}"
        )
    if not named:
        raise ValueError("No assays were given.")

    for _, fit in named:
        _check_fit(fit)

    with_ebayes = [name for name, fit in named if _ebayes_was_run(fit)]
    without = [name for name, fit in named if not _ebayes_was_run(fit)]
    if with_ebayes and without:
        raise ValueError(
            "Some assays have had ebayes() and others have not, and their statistics "
            "are not put in one table. Call get_results_multi_assay on each group. "
            f"With ebayes(): {with_ebayes}. Without: {without}."
        )

    tables = []
    skipped = []
    for name, fit in named:
        names, n_contrasts = _tested_columns(fit)
        if coef not in names:
            if on_missing == "raise":
                raise ValueError(
                    f"The fit of assay '{name}' has no tested column '{coef}'. "
                    f"{_what_can_be_asked_for(names, n_contrasts)}. "
                    "Pass on_missing='skip' to leave such an assay out."
                )
            skipped.append(name)
            continue
        tables.append(_table_of_one_fit(fit, coef, name))

    if not tables:
        raise ValueError(f"No assay has a tested column '{coef}'. Assays: {skipped}.")
    if skipped:
        warnings.warn(
            f"{len(skipped)} of {len(named)} assays have no tested column '{coef}' "
            f"and are left out: {skipped}.",
            UserWarning,
            stacklevel=2,
        )

    if any("ddf_method" in table.columns for table in tables):
        for table in tables:
            if "ddf_method" not in table.columns:
                table["ddf_method"] = None
    combined = pd.concat(tables, ignore_index=True)
    return _adjust_sort_and_order(combined, adjust_method, sort_by)


def summarize_fits(fits: dict[str, DEFit]) -> pd.DataFrame:
    """
    One row for each assay of a dictionary of fits: how many features were
    fitted, and how the fits went.

    Parameters
    ----------
    fits : dict of str to DEFit
        The fit of each assay, by assay name. A fit's own ``assay_name``, if
        set, is used in place of its key. There is one fit to an assay name.

    Returns
    -------
    pd.DataFrame
        One row for each assay, in the order of the dictionary, with the
        columns assay, n_genes, n_samples, n_success, n_failed, eb_applied
        and n_boundary.

        n_success counts the features with a usable fit, boundary fits
        included. n_failed counts the features with no usable fit, so
        n_success + n_failed equals n_genes. It includes mixed-model fits
        with fewer than one residual degree of freedom (status LOW_DF),
        which DEFit.summary() and fit_status tell apart from fits that
        failed. n_boundary says how many of the successes have a variance
        component estimated at zero. eb_applied says whether ebayes() was
        run on the fit.

    Raises
    ------
    TypeError
        If fits is not a dictionary, or one of its values is not a DEFit.
    ValueError
        If fits is empty, or two fits come to the same assay name.

    Examples
    --------
    >>> fits = {"CD4_T": fit_cd4, "CD8_T": fit_cd8}
    >>> dp.summarize_fits(fits)
    """
    if not isinstance(fits, Mapping):
        raise TypeError(
            f"fits must be a dictionary of fits by assay name, got {type(fits).__name__}."
        )
    if len(fits) == 0:
        raise ValueError("No assays were given: fits is empty.")
    for key, fit in fits.items():
        if not isinstance(fit, DEFit):
            raise TypeError(
                f"The value of fits for assay {key!r} is not a DEFit: got {type(fit).__name__}."
            )

    rows = []
    for name, fit in _fits_by_assay_name(fits):
        failed = _is_failed(fit.fit_status)
        rows.append(
            {
                "assay": name,
                "n_genes": int(fit.n_genes),
                "n_samples": int(fit.n_samples),
                "n_success": int(np.sum(~failed)),
                "n_failed": int(np.sum(failed)),
                "eb_applied": bool(fit.eb_applied),
                "n_boundary": int(np.sum(np.asarray(fit.fit_status) == FitStatus.BOUNDARY)),
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# Helper Functions
# =============================================================================


def _fits_by_assay_name(fits) -> list[tuple[str, DEFit]]:
    """
    The fits with the name of each one's assay, in the order of the dictionary.

    The name is the fit's own assay_name where it has one, and its key
    otherwise. Two fits that come to the same name raise ValueError.
    """
    named = []
    keys_of_name: dict = {}
    for key, fit in fits.items():
        name = fit.assay_name if getattr(fit, "assay_name", None) is not None else key
        named.append((name, fit))
        keys_of_name.setdefault(name, []).append(key)

    repeated = {name: keys for name, keys in keys_of_name.items() if len(keys) > 1}
    if repeated:
        detail = "; ".join(f"{name!r} for the keys {keys}" for name, keys in repeated.items())
        raise ValueError(
            "There must be one fit to an assay name. A fit's own assay_name is used "
            f"in place of its key. More than one fit has the name {detail}."
        )
    return named


_INTERCEPT_NAMES = ("intercept", "(intercept)")

_COLUMN_ORDER = (
    "assay",
    "id",
    "logfc",
    "ave_expr",
    "t",
    "p_value",
    "adj_p_val",
    "b",
    "z_std",
    "status",
    "statistics",
    "ddf_method",
)


def _check_fit(fit: DEFit) -> None:
    """Raise if the fit cannot give a table."""
    if len(fit.gene_names) == 0:
        raise ValueError("DEFit has no genes. Cannot extract results from empty fit.")
    if fit.coefficients.size == 0:
        raise ValueError("DEFit.coefficients is empty. Fit may have failed.")
    if fit.stdev_unscaled.size == 0:
        raise ValueError("DEFit.stdev_unscaled is empty. Fit may have failed.")
    if fit.sigma.size == 0:
        raise ValueError("DEFit.sigma is empty. Fit may have failed.")
    if len(fit.coef_names) == 0:
        raise ValueError("DEFit.coef_names is empty.")
    if np.size(fit.fit_status) != len(fit.gene_names):
        raise ValueError(
            "DEFit.fit_status does not have one entry for each feature, so the "
            "status column cannot be filled."
        )


def _ebayes_was_run(fit: DEFit) -> bool:
    """Whether the fit holds the statistics ebayes() computes."""
    return all(getattr(fit, name) is not None for name in ("t", "p_value", "lods", "z_std"))


def _tested_columns(fit: DEFit) -> tuple[list[str], int]:
    """The names of the tested columns, contrasts first, and how many are contrasts."""
    names = list(fit.test_names) if fit.test_names is not None else list(fit.coef_names)
    return names, len(names) - len(fit.coef_names)


def _what_can_be_asked_for(names: list[str], n_contrasts: int) -> str:
    """The names a table can be asked for, contrasts and coefficients apart."""
    if n_contrasts:
        return f"Contrasts: {names[:n_contrasts]}. Coefficients: {names[n_contrasts:]}"
    return f"Coefficients: {names}"


def _resolve_coef(coef: str | None, names: list[str], n_contrasts: int) -> int:
    """The position of the one column asked for."""
    available = _what_can_be_asked_for(names, n_contrasts)
    if coef is None:
        if n_contrasts:
            raise ValueError(
                f"The fit has contrasts: name the column to test with coef. {available}"
            )
        to_test = [i for i, name in enumerate(names) if name.lower() not in _INTERCEPT_NAMES]
        if len(names) == 1:
            return 0
        if len(to_test) == 1:
            return to_test[0]
        raise ValueError(
            f"The fit has more than one column to test: name one with coef. {available}"
        )
    if not isinstance(coef, str):
        raise TypeError(
            f"coef must be the name of one tested column, got {coef!r}. A position or a "
            f"list is not accepted. {available}"
        )
    if coef not in names:
        raise ValueError(f"'{coef}' is not a tested column of the fit. {available}")
    return names.index(coef)


def _table_of_one_fit(fit: DEFit, coef: str | None, assay_name: str | None) -> pd.DataFrame:
    """The rows of one fit for one column, in the order of the fit, not yet adjusted."""
    _check_fit(fit)
    names, n_contrasts = _tested_columns(fit)
    j = _resolve_coef(coef, names, n_contrasts)
    n_features = len(fit.gene_names)

    estimate = np.asarray(fit.coefficients[:, j], dtype=float)
    ebayes_was_run = _ebayes_was_run(fit)
    if ebayes_was_run:
        t = np.asarray(fit.t[:, j], dtype=float)
        p = np.asarray(fit.p_value[:, j], dtype=float)
        df = np.asarray(fit.df_total, dtype=float)
        moderated = fit.df_prior is not None and fit.df_prior > 0
    else:
        df = np.asarray(fit.df_resid_test, dtype=float)
        if df.size == 0:
            df = np.asarray(fit.df_resid_eb, dtype=float)
        t, p = t_statistic_and_p_value(
            estimate,
            np.asarray(fit.stdev_unscaled[:, j], dtype=float),
            np.asarray(fit.sigma, dtype=float) ** 2,
            df[:, j] if df.ndim == 2 else df,
        )
        moderated = False
    df_of_column = df[:, j] if df.ndim == 2 else np.broadcast_to(df, (n_features,))

    status = np.asarray(fit.fit_status).astype(int)
    has_fit = (status == int(FitStatus.SUCCESS)) | (status == int(FitStatus.BOUNDARY))
    statistics = np.full(n_features, "moderated" if moderated else "ordinary", dtype=object)
    # NaN compares False, so a missing value is not usable either.
    statistics[has_fit & ~(df_of_column > 0)] = "unavailable"

    columns = {}
    if assay_name is None and getattr(fit, "assay_name", None) is not None:
        assay_name = fit.assay_name
    if assay_name is not None:
        columns["assay"] = assay_name
    columns["id"] = np.asarray(fit.gene_names)
    columns["logfc"] = estimate
    if fit.ave_expr is not None and np.size(fit.ave_expr) == n_features:
        columns["ave_expr"] = np.asarray(fit.ave_expr)
    columns["t"] = t
    columns["p_value"] = p
    if ebayes_was_run:
        columns["b"] = np.asarray(fit.lods[:, j], dtype=float)
        columns["z_std"] = np.asarray(fit.z_std[:, j], dtype=float)
    columns["status"] = [FitStatus(code).name.lower() for code in status]
    columns["statistics"] = statistics
    if fit.ddf_method_used is not None:
        columns["ddf_method"] = np.asarray(fit.ddf_method_used, dtype=object)
    return pd.DataFrame(columns)


def _adjust_sort_and_order(table: pd.DataFrame, adjust_method: str, sort_by: str) -> pd.DataFrame:
    """
    Adjust the p-values of a table, sort its rows and put its columns in order.

    The adjustment is over the rows whose p-value is finite; the others get
    NaN. Used by get_results() for one fit and by get_results_multi_assay()
    for the rows of all the assays.
    """
    p = table["p_value"].to_numpy(dtype=float)
    finite = np.isfinite(p)
    adjusted = np.full(len(table), np.nan)
    if finite.any():
        adjusted[finite] = _adjust_pvalues(p[finite], method=adjust_method)
    table = table.assign(adj_p_val=adjusted)

    if sort_by.lower() != "none":
        column, ascending = _get_sort_params(sort_by)
        if column in table.columns:
            if column in ("logfc", "t"):
                table = table.assign(_size=table[column].abs()).sort_values(
                    "_size", ascending=False, na_position="last", kind="stable"
                )
                table = table.drop(columns="_size")
            else:
                table = table.sort_values(
                    column, ascending=ascending, na_position="last", kind="stable"
                )

    table = table[[name for name in _COLUMN_ORDER if name in table.columns]]
    return table.reset_index(drop=True)


def _adjust_pvalues(pvalues: np.ndarray, method: str = "BH") -> np.ndarray:
    """
    Adjust p-values for multiple testing.

    Parameters
    ----------
    pvalues : np.ndarray
        Raw p-values (1D array, should not contain NaN)
    method : str
        Adjustment method:
        - "BH": Benjamini-Hochberg FDR control
        - "bonferroni": Bonferroni FWER control
        - "holm": Holm step-down FWER control
        - "none": No adjustment

    Returns
    -------
    adj_p : np.ndarray
        Adjusted p-values

    Notes
    -----
    BH procedure:
    1. Sort p-values in ascending order
    2. For rank i (1-indexed), compute p_i * n / i
    3. Enforce monotonicity: adj_p[i] >= adj_p[i-1]
    4. Cap at 1.0
    """
    n = len(pvalues)
    if n == 0:
        return np.array([])

    method = method.upper()

    if method == "NONE":
        return pvalues.copy()

    if method == "BONFERRONI":
        return np.minimum(pvalues * n, 1.0)

    if method == "HOLM":
        # Holm step-down procedure
        order = np.argsort(pvalues)
        sorted_p = pvalues[order]

        # Adjusted p: p_i * (n - i + 1)
        ranks = np.arange(1, n + 1)
        adj_sorted = sorted_p * (n - ranks + 1)

        # Enforce monotonicity (cumulative maximum)
        adj_sorted = np.maximum.accumulate(adj_sorted)

        # Cap at 1
        adj_sorted = np.minimum(adj_sorted, 1.0)

        # Restore original order
        adj_p = np.empty(n)
        adj_p[order] = adj_sorted
        return adj_p

    if method == "BH":
        # Benjamini-Hochberg FDR control
        order = np.argsort(pvalues)
        sorted_p = pvalues[order]

        # Adjusted p: p_i * n / i
        ranks = np.arange(1, n + 1)
        adj_sorted = sorted_p * n / ranks

        # Enforce monotonicity from the end (cumulative minimum in reverse)
        adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]

        # Cap at 1
        adj_sorted = np.minimum(adj_sorted, 1.0)

        # Restore original order
        adj_p = np.empty(n)
        adj_p[order] = adj_sorted
        return adj_p

    raise ValueError(
        f"Unknown adjustment method: {method}. Use 'BH', 'bonferroni', 'holm', or 'none'."
    )


def _get_sort_params(sort_by: str) -> tuple:
    """
    Get sort column and direction.

    Parameters
    ----------
    sort_by : str
        Sort option: "p", "adj_p", "logfc", "t", "b", "none"

    Returns
    -------
    tuple
        (column_name, ascending)
    """
    sort_by = sort_by.lower()

    if sort_by == "p":
        return "p_value", True  # ascending
    elif sort_by == "adj_p":
        return "adj_p_val", True  # ascending
    elif sort_by == "logfc":
        return "logfc", False  # descending by absolute value (handled separately)
    elif sort_by == "t":
        return "t", False  # descending by absolute value (handled separately)
    elif sort_by == "b":
        return "b", False  # descending (higher lods = more likely DE)
    else:
        return "p_value", True  # default
