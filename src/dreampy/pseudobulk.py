"""
Pseudobulk aggregation module for dreampy.

This module provides functionality for aggregating single-cell expression data
into pseudobulk samples, following the methodology described in Hoffman & Roussos (2024).

Main Function
-------------
aggregate_pseudobulk
    Aggregate single-cell data to pseudobulk samples by summing counts
    within groups defined by metadata columns.

Notes
-----
**Input Requirements:**
- Input data should be raw integer counts. Non-integer values will trigger
  a warning and be truncated.

**Groupby Semantics:**
- First column in groupby defines assay labels (values become `assays` column)
- Remaining columns define sample replicates within each assay
- For single-assay analysis, add a constant column as the first groupby element

**Sample names:**
- A pseudobulk sample is named by its groupby values, joined with ":" in the
  order of groupby, e.g. "Tcell:donor_01". A groupby value may not contain ":".
"""

import warnings

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

# The groupby values of a pseudobulk sample are joined with this to make its
# name. A groupby value may not contain it: see _check_values_can_be_joined().
SAMPLE_NAME_SEPARATOR = ":"

# The most offending values one error message lists for a column.
_MAX_VALUES_IN_MESSAGE = 5

# =============================================================================
# Validation Functions
# =============================================================================


def validate_columns(ad: AnnData, columns: list[str], context: str = "groupby") -> None:
    """
    Validate that specified columns exist in AnnData.obs.

    Parameters
    ----------
    ad : AnnData
        Single-cell expression object
    columns : List[str]
        Column names to validate
    context : str
        Context for error message (e.g., "groupby", "covariates")

    Raises
    ------
    ValueError
        If any columns are missing from ad.obs
    TypeError
        If columns is not a list
    """
    if not isinstance(columns, list):
        raise TypeError(f"{context} must be a list of column names, got {type(columns).__name__}")

    if len(columns) == 0:
        raise ValueError(f"{context} cannot be an empty list")

    available_cols = set(ad.obs.columns)
    missing_cols = [col for col in columns if col not in available_cols]

    if missing_cols:
        # Provide helpful suggestions for typos
        suggestions = {}
        for missing in missing_cols:
            similar = [
                c
                for c in available_cols
                if missing.lower() in c.lower() or c.lower() in missing.lower()
            ]
            if similar:
                suggestions[missing] = similar[:3]

        error_msg = f"Columns not found in ad.obs for {context}: {missing_cols}"
        if suggestions:
            error_msg += "\n\nDid you mean:"
            for missing, similar in suggestions.items():
                error_msg += f"\n  '{missing}' -> {similar}"
        error_msg += f"\n\nAvailable columns: {sorted(available_cols)}"

        raise ValueError(error_msg)


def validate_assay(ad: AnnData, assay: str | None) -> None:
    """
    Validate that specified assay/layer exists in AnnData.

    Parameters
    ----------
    ad : AnnData
        Single-cell expression object
    assay : str or None
        Layer name to validate. If None, validates that ad.X exists.

    Raises
    ------
    ValueError
        If assay is not found in ad.layers or if ad.X is None when assay is None
    """
    if assay is None:
        if ad.X is None:
            raise ValueError(
                "ad.X is None. Either set ad.X or specify an assay from ad.layers.\n"
                f"Available layers: {list(ad.layers.keys())}"
            )
    else:
        available_layers = list(ad.layers.keys())
        if assay not in available_layers:
            raise ValueError(
                f"Assay '{assay}' not found in ad.layers.\nAvailable layers: {available_layers}"
            )


# =============================================================================
# Core Aggregation Function
# =============================================================================


def _check_values_can_be_joined(values: pd.DataFrame) -> None:
    """
    Raise if a groupby value contains the separator of the sample names.

    The name of a pseudobulk sample is its groupby values joined with
    SAMPLE_NAME_SEPARATOR. If a value contained the separator, a name could
    not be taken apart into its values again, and two samples could come to
    the same name: ("a:b", "c") and ("a", "b:c") would both be "a:b:c".

    Parameters
    ----------
    values : pd.DataFrame
        The groupby columns of the cells, already as text. Only the values
        that occur are looked at, so an unused category is not a value.

    Raises
    ------
    ValueError
        If any value of any column contains the separator. The message names
        every such column and its values, up to _MAX_VALUES_IN_MESSAGE each.
    """
    problems = []
    for column in values.columns:
        occurring = values[column].unique()
        offending = sorted(value for value in occurring if SAMPLE_NAME_SEPARATOR in value)
        if not offending:
            continue

        shown = ", ".join(repr(value) for value in offending[:_MAX_VALUES_IN_MESSAGE])
        n_more = len(offending) - _MAX_VALUES_IN_MESSAGE
        if n_more > 0:
            shown += f" and {n_more} more"
        problems.append(f"column {column!r}: {shown}")

    if problems:
        raise ValueError(
            f"A groupby value contains {SAMPLE_NAME_SEPARATOR!r}, which is not allowed: "
            f"{'; '.join(problems)}. The name of a pseudobulk sample is its groupby "
            f"values joined with {SAMPLE_NAME_SEPARATOR!r}, so a value that contains "
            f"it would give a name that cannot be read back, and could give two "
            f"samples the same name. Rename the values before aggregating, for "
            f"example with ad.obs[column].str.replace({SAMPLE_NAME_SEPARATOR!r}, '_')."
        )


# =============================================================================
# Groups and their metadata
# =============================================================================


def _holds_whole_numbers_only(dtype: np.dtype) -> bool:
    """Whether every value of this dtype is a whole number: integers and booleans."""
    return bool(np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.bool_))


class _Groups:
    """
    The groups of the cells, sorted.

    group_of_cell[i] is the group of cell i. order lists the cells group by
    group, in the order of the groups, and within a group in the order of the
    cells. starts[g] is where group g begins in order, and group_of_sorted[j]
    is the group of cell order[j]. values[g] is the tuple of group g's text
    values, in the order of groupby.
    """

    def __init__(self, group_of_cell, order, starts, group_of_sorted, values):
        self.group_of_cell = group_of_cell
        self.order = order
        self.starts = starts
        self.group_of_sorted = group_of_sorted
        self.values = values
        self.n_groups = len(values)


def _group_cells(text: pd.DataFrame) -> _Groups:
    """
    Group the cells by their rows of text values, the rows sorted as tuples.

    Each column is coded by the rank of its value among the column's sorted
    values; sorting the rows of codes column by column is then sorting the
    tuples of text, since tuples compare element by element. The sort is
    stable, so within a group the cells keep their order.

    Parameters
    ----------
    text : pd.DataFrame
        The groupby columns of the cells, as text.
    """
    n_cells = len(text)
    codes, uniques = [], []
    for column in range(text.shape[1]):
        column_codes, column_uniques = pd.factorize(
            text.iloc[:, column], sort=True, use_na_sentinel=False
        )
        codes.append(column_codes)
        uniques.append(column_uniques)

    if n_cells == 0:
        empty = np.zeros(0, dtype=np.intp)
        return _Groups(empty, empty, empty, empty, [])

    # np.lexsort sorts by its last key first.
    order = np.lexsort(codes[::-1])
    sorted_codes = np.column_stack([column_codes[order] for column_codes in codes])
    starts_group = np.ones(n_cells, dtype=bool)
    starts_group[1:] = np.any(sorted_codes[1:] != sorted_codes[:-1], axis=1)
    starts = np.flatnonzero(starts_group)
    group_of_sorted = np.cumsum(starts_group) - 1
    group_of_cell = np.empty(n_cells, dtype=np.intp)
    group_of_cell[order] = group_of_sorted

    first_codes = sorted_codes[starts]
    values = [
        tuple(uniques[column][first_codes[g, column]] for column in range(len(uniques)))
        for g in range(len(starts))
    ]
    return _Groups(group_of_cell, order, starts, group_of_sorted, values)


def _value_of_each_group(column: pd.Series, groups: _Groups) -> list | None:
    """
    The value of a metadata column in each group, or None if some group has two.

    Two values are one when Series.unique counts them as one: NaN with NaN,
    1 with 1.0 and with True; but not None with NaN. A group's value is that
    of its first cell, as Series.unique()[0] gives it.

    The test runs on the codes of pd.factorize over the whole column. That
    can count as one what unique counts as two (None and NaN), never the
    reverse; so when the two give the same number of distinct values over
    the whole column, they divide it the same way and the codes decide. Only
    when they do not is each group tested with Series.unique on its cells.
    """
    if groups.n_groups == 0:
        return []

    codes, uniques = pd.factorize(column, use_na_sentinel=False)
    sorted_codes = codes[groups.order]
    first_codes = sorted_codes[groups.starts]
    if not np.array_equal(sorted_codes, first_codes[groups.group_of_sorted]):
        return None  # two codes in a group: two values to unique too

    if len(uniques) != len(column.unique()):
        ends = np.append(groups.starts[1:], len(groups.order))
        for start, end in zip(groups.starts, ends, strict=True):
            if len(column.iloc[groups.order[start:end]].unique()) != 1:
                return None

    array = column.array
    return [array[int(cell)] for cell in groups.order[groups.starts]]


def aggregate_pseudobulk(ad: AnnData, groupby: list[str], layer: str | None = None) -> AnnData:
    """
    Aggregate single-cell data to pseudobulk samples.

    Performs pseudobulk aggregation by summing counts across cells within
    each group defined by the groupby columns. This follows the methodology
    described in Hoffman & Roussos (2024) dreamlet package.

    Parameters
    ----------
    ad : AnnData
        Single-cell expression object with raw integer counts.
        Non-integer values will trigger a warning and be truncated.
    groupby : List[str]
        Metadata columns to group by.

        The first column defines assay labels (values become the `assays`
        column in output). Remaining columns define sample replicates
        within each assay.

        Example: `groupby=["celltype", "donor"]` creates samples for each
        celltype-donor combination, with `assays` containing celltype values.

        The values are read as text, and none may contain ":", which
        joins them into the name of a sample (see Returns).

        .. note::
            If you want all samples in a single assay (e.g., pre-filtered
            data for one cell type), add a constant column first::

                ad.obs['assay'] = 'Tcells'
                pb = aggregate_pseudobulk(ad, groupby=['assay', 'donor'])

    layer : str, optional
        Layer containing count data. If None, uses ad.X.

    Returns
    -------
    pb : AnnData
        Pseudobulk AnnData object with:

        - **X**: Summed counts (samples × genes), integer dtype
        - **obs_names**: The name of each sample: its groupby values, joined
          with ":" in the order of `groupby`, e.g. "Tcell:donor_01". With one
          groupby column the name is the value. The samples are sorted by
          the first groupby value, then the second, and so on.
        - **obs**: Sample metadata including:
          - `assays`: Assay labels (from first groupby column values)
          - `n_cells`: Number of cells aggregated per sample
          - `total_counts`: Sum of counts per sample
          - All constant metadata columns from input
        - **var**: Gene metadata (copied from input)

    Raises
    ------
    ValueError
        If a groupby value contains ":". The message names the column and
        the value. A colon in any other column, in a cell name or in a gene
        name is no obstacle, and neither is an unused category.

    Examples
    --------
    Multi-assay aggregation (typical use):

    >>> import dreampy as dp
    >>> pb = dp.aggregate_pseudobulk(
    ...     adata,
    ...     groupby=["celltype", "donor"],
    ...     layer="counts"
    ... )
    >>> pb.obs['assays'].unique()  # ['Bcell', 'Tcell', ...]
    >>> pb.shape  # (n_celltype_donor_combinations, n_genes)
    >>> pb.obs_names[:2]  # ['Bcell:donor_01', 'Bcell:donor_02']

    Single-assay aggregation (pre-filtered to one cell type):

    >>> tcells = adata[adata.obs['celltype'] == 'Tcell']
    >>> tcells.obs['assay'] = 'Tcell'  # Add constant column for assay label
    >>> pb = dp.aggregate_pseudobulk(tcells, groupby=["assay", "donor"])
    >>> pb.obs['assays'].unique()  # ['Tcell']
    >>> pb.shape  # (n_donors, n_genes)

    Notes
    -----
    **Input data requirements:**

    This function expects raw integer counts. If non-integer values are
    detected, a warning is issued and values are truncated to integers.
    Do not pass normalized or log-transformed data.

    **Groupby column order matters:**

    The first column in `groupby` determines the `assays` column in the
    output, which identifies the cell types when each assay is analysed in
    turn. Values from this column become the assay labels.

    If you want all samples in a single assay, add a constant column:
    ``ad.obs['assay'] = 'MyAssay'`` then include it as the first groupby column.

    **Sample names:**

    Up to 0.1.2 a sample was named by the text of a Python tuple,
    ``"('Tcell', 'donor_01')"``. To take a name apart, use
    ``name.split(":")``; the parts are in the order of `groupby`.

    **Downstream usage:**

    The returned AnnData can be passed directly to:
    - `estimate_weights()` and then `fit_models()`, one assay at a time,
      e.g. on `pb[pb.obs['assays'] == 'Tcell']`
    - the array forms of those functions, after extracting `.X` and `.obs`

    See Also
    --------
    filter_samples : Filter pseudobulk samples by cell count
    estimate_weights : Precision weights for one assay
    fit_models : Model fits for one assay
    """
    # Validation
    validate_columns(ad, groupby, context="groupby")
    validate_assay(ad, layer)

    # The groupby values as text. They make the groups and the sample names.
    obs = ad.obs[groupby].astype(str)
    _check_values_can_be_joined(obs)

    # Get expression matrix
    if layer is None:
        X = ad.X
    else:
        X = ad.layers[layer]

    # Ensure sparse CSR format for efficient operations
    if not sparse.issparse(X):
        X_sparse = sparse.csr_matrix(X)
    else:
        X_sparse = X.tocsr() if not isinstance(X, sparse.csr_matrix) else X

    # Check for non-integer values and warn. An integer or boolean dtype holds
    # whole numbers only, so the check could not fire for it and is skipped:
    # on a large matrix it is seconds and a temporary as large as the data.
    if (
        hasattr(X_sparse, "data")
        and len(X_sparse.data) > 0
        and not _holds_whole_numbers_only(X_sparse.data.dtype)
        and not np.allclose(X_sparse.data, np.round(X_sparse.data))
    ):
        warnings.warn(
            "Input contains non-integer values. aggregate_pseudobulk() expects "
            "raw counts. Non-integer values will be truncated to integers.",
            UserWarning,
            stacklevel=2,
        )

    # The groups: one per distinct row of groupby values, as text, in the
    # order of those rows sorted column by column (_group_cells).
    groups = _group_cells(obs)
    group_indices = groups.group_of_cell
    n_groups = groups.n_groups

    # Count the number of cells in each group
    group_sizes = np.bincount(group_indices, minlength=n_groups)

    # Build observation metadata: the columns with one value in every group
    obs_dict = {}
    for col in ad.obs.columns:
        values = _value_of_each_group(ad.obs[col], groups)
        if values is not None:
            obs_dict[col] = values

    # Add number of cells per group
    obs_dict["n_cells"] = group_sizes

    # Add assays column (always uses values from first groupby column)
    obs_dict["assays"] = obs_dict[groupby[0]]

    # Name each sample by its groupby values. The groups stay in the order
    # of the sorted rows of values, which is not always the sorted order of
    # the names.
    sample_names = [SAMPLE_NAME_SEPARATOR.join(group) for group in groups.values]

    # Make obs and var DataFrames
    pb_obs = pd.DataFrame(obs_dict, index=pd.Index(sample_names))
    pb_var = ad.var.copy()

    # Reorder pb_obs to place assays and groupby columns in front
    cols_reorder = (
        ["assays"] + groupby + [col for col in pb_obs.columns if col not in ["assays"] + groupby]
    )
    pb_obs = pb_obs.loc[:, cols_reorder].copy()

    # Create cell-to-group mapping as sparse matrix
    group_cell_matrix = sparse.csr_matrix(
        (np.ones(len(group_indices)), (group_indices, np.arange(len(group_indices)))),
        shape=(n_groups, len(group_indices)),
    )

    # Generate the sums via sparse matrix multiplication
    group_sums = group_cell_matrix @ X_sparse

    # Create the pseudobulk AnnData
    pb = AnnData(X=group_sums.astype(int), obs=pb_obs, var=pb_var)
    pb.obs["total_counts"] = np.asarray(pb.X.sum(axis=1)).flatten().astype(int)

    return pb
