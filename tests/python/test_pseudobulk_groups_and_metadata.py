"""
What aggregate_pseudobulk makes of the cells' metadata and of their groups.

These tests pin the behaviour of 0.2.0 so that a faster way of building the
groups and the sample metadata can be held to it. They pass on 0.2.0.

The rules pinned:

    Groups. A cell's group is its groupby values read as text. The samples
    are in the order of those texts, sorted column by column, as text: "10"
    before "9", "B" before "a".

    Metadata. A column of the cells' metadata is kept when it has one value
    in every group, by the equality of Series.unique: NaN equals NaN, NaT
    equals NaT, 1 equals 1.0 and True, but None does not equal NaN, and a
    missing value of a category or of Int64 does not equal a value. A kept
    column holds, for each sample, the value of the group's first cell, and
    its dtype is what pandas makes of those values: a category becomes its
    values; integers, floats, booleans and dates keep their kind.

    Columns. The sample metadata starts with assays, the values of the first
    groupby column, then the groupby columns, then the kept columns in the
    order of the cells' metadata; n_cells and total_counts are added, in
    their own place if the cells' metadata had a column of that name and it
    was kept, and overwrite it. Both are int64.

    Counts. The sums of the counts of each group's cells, in a CSR matrix of
    int64, whether the input is dense, CSR or CSC (AnnData takes no other
    sparse format). Values that are not whole numbers
    give a warning, and the sums are truncated; integer and boolean input
    give none.

    The groupby argument. It is a list of one name or more. A name that is
    not a column of the cells' metadata raises ValueError, which names every
    missing column, suggests a column whose name contains it or is contained
    in it, case aside, and lists the columns there are.

    Two behaviours of 0.2.0 that look like faults are pinned as they are:
    a groupby column whose values differ but read the same as text (1 and
    "1") raises KeyError; and, under pandas below 3, a missing value in a
    groupby column is read as the text "nan" or "None" and makes a group.

Not covered: a groupby column named twice; pandas 3's handling of a missing
groupby value; the time taken.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

import dreampy as dp

PANDAS_3 = int(pd.__version__.split(".")[0]) >= 3


def make(obs_columns, counts=None, n_genes=3, as_format="csr"):
    """Cells with the given metadata columns; counts of 1 unless given."""
    obs = pd.DataFrame(obs_columns)
    obs.index = [f"c{i}" for i in range(len(obs))]
    if counts is None:
        counts = np.ones((len(obs), n_genes), dtype=np.int64)
    counts = np.asarray(counts)
    X = {
        "dense": counts,
        "csr": sparse.csr_matrix(counts),
        "csc": sparse.csc_matrix(counts),
    }[as_format]
    var = pd.DataFrame(index=[f"g{j}" for j in range(counts.shape[1])])
    return AnnData(X=X, obs=obs, var=var)


def aggregate(ad, groupby):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dp.aggregate_pseudobulk(ad, groupby=groupby)


# =============================================================================
# Groups and their order
# =============================================================================


def test_numbers_are_sorted_as_text():
    pb = aggregate(make({"ct": ["T"] * 3, "d": [9, 10, 2]}), ["ct", "d"])

    assert list(pb.obs_names) == ["T:10", "T:2", "T:9"]


def test_capitals_sort_before_small_letters():
    pb = aggregate(make({"ct": ["a", "B", "b", "A"], "d": ["x"] * 4}), ["ct", "d"])

    assert list(pb.obs_names) == ["A:x", "B:x", "a:x", "b:x"]


def test_a_later_column_orders_samples_within_the_earlier_one():
    cells = {
        "ct": ["T", "B", "T", "B", "T", "B"],
        "d": ["d2", "d2", "d1", "d1", "d1", "d3"],
        "s": ["s1", "s1", "s2", "s1", "s1", "s1"],
    }
    pb = aggregate(make(cells), ["ct", "d", "s"])

    assert list(pb.obs_names) == ["B:d1:s1", "B:d2:s1", "B:d3:s1", "T:d1:s1", "T:d1:s2", "T:d2:s1"]


def test_the_cells_of_a_group_need_not_be_next_to_each_other():
    pb = aggregate(make({"ct": ["T", "B", "T", "B"], "d": ["x"] * 4}), ["ct", "d"])

    assert pb.obs["n_cells"].tolist() == [2, 2]


def test_one_group():
    pb = aggregate(make({"ct": ["T"] * 4, "d": ["x"] * 4}), ["ct", "d"])

    assert list(pb.obs_names) == ["T:x"]
    assert pb.obs["n_cells"].tolist() == [4]


def test_a_group_of_one_cell():
    pb = aggregate(make({"ct": ["T", "T", "B"], "d": ["x", "x", "x"]}), ["ct", "d"])

    assert pb.obs.loc["B:x", "n_cells"] == 1


@pytest.mark.skipif(PANDAS_3, reason="pandas 3 keeps a missing value missing in astype(str)")
def test_a_missing_value_in_a_groupby_column_makes_a_group_of_its_text():
    cells = {"ct": ["T", "T", "T"], "d": pd.Series(["x", np.nan, "x"], dtype=object)}
    pb = aggregate(make(cells), ["ct", "d"])

    assert list(pb.obs_names) == ["T:nan", "T:x"]


def test_values_that_read_the_same_as_text_in_the_first_groupby_column_raise_key_error():
    cells = {"ct": pd.Series([1, "1"], dtype=object), "d": ["x", "x"]}

    with pytest.raises(KeyError):
        aggregate(make(cells), ["ct", "d"])


def test_values_that_read_the_same_as_text_in_a_later_groupby_column_raise_key_error():
    cells = {"ct": ["T", "T"], "d": pd.Series([1, "1"], dtype=object)}

    with pytest.raises(KeyError):
        aggregate(make(cells), ["ct", "d"])


# =============================================================================
# Which metadata columns are kept
# =============================================================================


def _kept(column, groups=("A", "A", "B", "B")):
    """The sample metadata of cells in groups A and B with one more column."""
    cells = {"ct": ["T"] * len(groups), "d": list(groups), "extra": column}
    return aggregate(make(cells), ["ct", "d"]).obs


def test_a_column_constant_in_every_group_is_kept():
    obs = _kept(["p", "p", "q", "q"])

    assert obs["extra"].tolist() == ["p", "q"]


def test_a_column_that_varies_in_one_group_is_dropped():
    obs = _kept(["p", "p", "q", "r"])

    assert "extra" not in obs.columns


def test_a_column_that_varies_in_the_first_group_only_is_dropped():
    obs = _kept(["p", "r", "q", "q"])

    assert "extra" not in obs.columns


def test_nan_in_every_cell_of_a_group_is_one_value():
    obs = _kept([np.nan, np.nan, 1.5, 1.5])

    assert np.isnan(obs.loc["T:A", "extra"])
    assert obs.loc["T:B", "extra"] == 1.5


def test_nan_in_some_cells_of_a_group_drops_the_column():
    obs = _kept([np.nan, 1.5, 1.5, 1.5])

    assert "extra" not in obs.columns


def test_none_and_nan_in_one_group_drop_the_column():
    obs = _kept(pd.Series([None, np.nan, "q", "q"], dtype=object))

    assert "extra" not in obs.columns


def test_none_in_every_cell_of_a_group_is_one_value():
    """Kept, and missing; whether as None or NaN is pandas' choice for the column."""
    obs = _kept(pd.Series([None, None, "q", "q"], dtype=object))

    assert pd.isna(obs.loc["T:A", "extra"])
    assert obs.loc["T:B", "extra"] == "q"


def test_one_and_one_point_zero_are_one_value():
    obs = _kept(pd.Series([1, 1.0, 2, 2], dtype=object))

    assert "extra" in obs.columns


@pytest.mark.parametrize(
    ("first", "second", "kind"),
    [pytest.param(1.0, 1, float, id="float_first"), pytest.param(1, 1.0, int, id="int_first")],
)
def test_the_kept_value_is_the_first_cells(first, second, kind):
    """The other group holds text, so the column stays one of objects."""
    obs = _kept(pd.Series([first, second, "q", "q"], dtype=object))

    assert type(obs.loc["T:A", "extra"]) is kind


def test_one_and_true_are_one_value():
    obs = _kept(pd.Series([1, True, 0, False], dtype=object))

    assert "extra" in obs.columns


def test_nat_in_every_cell_of_a_group_is_one_value():
    obs = _kept(pd.to_datetime([None, None, "2026-01-01", "2026-01-01"]))

    assert pd.isna(obs.loc["T:A", "extra"])


def test_a_category_and_a_missing_category_drop_the_column():
    obs = _kept(pd.Categorical(["p", None, "q", "q"]))

    assert "extra" not in obs.columns


def test_a_missing_and_a_present_int64_drop_the_column():
    obs = _kept(pd.array([pd.NA, 1, 2, 2], dtype="Int64"))

    assert "extra" not in obs.columns


def test_an_unused_category_does_not_matter():
    obs = _kept(pd.Categorical(["p", "p", "q", "q"], categories=["p", "q", "unused"]))

    assert obs["extra"].tolist() == ["p", "q"]


def test_values_that_read_the_same_as_text_outside_groupby_drop_the_column():
    obs = _kept(pd.Series([1, "1", 2, 2], dtype=object))

    assert "extra" not in obs.columns


# =============================================================================
# The dtype of a kept column
# =============================================================================


@pytest.mark.parametrize(
    "column",
    [
        pytest.param([3, 3, 4, 4], id="int64"),
        pytest.param(np.array([3, 3, 4, 4], dtype=np.int32), id="int32"),
        pytest.param([1.5, 1.5, 2.5, 2.5], id="float64"),
        pytest.param([True, True, False, False], id="bool"),
        pytest.param(pd.to_datetime(["2026-01-01"] * 2 + ["2026-02-01"] * 2), id="datetime"),
    ],
)
def test_a_kept_column_keeps_its_dtype(column):
    obs = _kept(column)

    assert obs["extra"].dtype == pd.Series(column).dtype


def test_a_kept_timezone_aware_column_keeps_its_zone():
    obs = _kept(pd.to_datetime(["2026-01-01"] * 2 + ["2026-02-01"] * 2).tz_localize("UTC"))

    assert str(obs["extra"].dtype.tz) == "UTC"


def test_a_kept_category_becomes_its_values():
    obs = _kept(pd.Categorical(["p", "p", "q", "q"]))

    assert not isinstance(obs["extra"].dtype, pd.CategoricalDtype)
    assert obs["extra"].tolist() == ["p", "q"]


def test_a_kept_categorical_groupby_column_becomes_its_values():
    cells = {"ct": pd.Categorical(["T", "T", "B", "B"]), "d": ["x"] * 4}
    obs = aggregate(make(cells), ["ct", "d"]).obs

    assert not isinstance(obs["ct"].dtype, pd.CategoricalDtype)
    assert not isinstance(obs["assays"].dtype, pd.CategoricalDtype)


def test_a_kept_int64_extension_column_holds_its_values():
    obs = _kept(pd.array([3, 3, 4, 4], dtype="Int64"))

    assert obs["extra"].tolist() == [3, 4]


def test_a_kept_text_column_is_text():
    obs = _kept(["p", "p", "q", "q"])

    assert pd.api.types.is_string_dtype(obs["extra"].dtype) or obs["extra"].dtype == object


# =============================================================================
# The columns of the sample metadata
# =============================================================================


def test_the_columns_start_with_assays_and_the_groupby_columns():
    cells = {"z": ["k"] * 4, "d": ["x", "y", "x", "y"], "a": ["m"] * 4, "ct": ["T"] * 4}
    obs = aggregate(make(cells), ["ct", "d"]).obs

    assert list(obs.columns) == ["assays", "ct", "d", "z", "a", "n_cells", "total_counts"]


def test_assays_are_the_values_of_the_first_groupby_column():
    obs = aggregate(make({"ct": ["T", "B", "T"], "d": ["x"] * 3}), ["ct", "d"]).obs

    assert obs["assays"].tolist() == obs["ct"].tolist() == ["B", "T"]


def test_an_input_column_called_n_cells_keeps_its_place_and_is_overwritten():
    cells = {"ct": ["T"] * 4, "n_cells": [7] * 4, "d": ["x", "x", "y", "y"], "z": ["k"] * 4}
    obs = aggregate(make(cells), ["ct", "d"]).obs

    assert list(obs.columns) == ["assays", "ct", "d", "n_cells", "z", "total_counts"]
    assert obs["n_cells"].tolist() == [2, 2]


def test_an_input_column_called_total_counts_keeps_its_place_and_is_overwritten():
    cells = {"ct": ["T"] * 4, "total_counts": [99] * 4, "d": ["x", "x", "y", "y"]}
    obs = aggregate(make(cells), ["ct", "d"]).obs

    assert list(obs.columns) == ["assays", "ct", "d", "total_counts", "n_cells"]
    assert obs["total_counts"].tolist() == [6, 6]


def test_an_input_column_called_assays_is_overwritten_by_the_first_groupby_column():
    cells = {"assays": ["old"] * 4, "ct": ["T", "T", "B", "B"], "d": ["x"] * 4}
    obs = aggregate(make(cells), ["ct", "d"]).obs

    assert obs["assays"].tolist() == ["B", "T"]
    assert obs.columns[0] == "assays"


def test_an_input_column_called_n_cells_that_varies_is_dropped_and_added_at_the_end():
    cells = {"ct": ["T"] * 4, "n_cells": [1, 2, 3, 4], "d": ["x", "x", "y", "y"], "z": ["k"] * 4}
    obs = aggregate(make(cells), ["ct", "d"]).obs

    assert list(obs.columns) == ["assays", "ct", "d", "z", "n_cells", "total_counts"]


@pytest.mark.parametrize("column", ["n_cells", "total_counts"])
def test_the_added_counts_are_int64(column):
    obs = aggregate(make({"ct": ["T", "T", "B"], "d": ["x"] * 3}), ["ct", "d"]).obs

    assert obs[column].dtype == np.dtype("int64")


def test_a_single_groupby_column():
    obs = aggregate(make({"ct": ["T", "B", "T"]}), ["ct"]).obs

    assert list(obs.index) == ["B", "T"]
    assert list(obs.columns) == ["assays", "ct", "n_cells", "total_counts"]


def test_the_var_of_the_cells_is_copied():
    ad = make({"ct": ["T", "B"], "d": ["x", "x"]})
    ad.var["symbol"] = ["A1", "B2", "C3"]
    pb = aggregate(ad, ["ct", "d"])

    pd.testing.assert_frame_equal(pb.var, ad.var)
    assert pb.var is not ad.var


# =============================================================================
# The counts
# =============================================================================


COUNTS = np.array([[1, 0, 2], [3, 1, 0], [0, 5, 1], [2, 2, 2]])
CELLS = {"ct": ["T", "B", "T", "B"], "d": ["x"] * 4}
SUMS = np.array([[5, 3, 2], [1, 5, 3]])  # B, then T


@pytest.mark.parametrize("as_format", ["dense", "csr", "csc"])
def test_the_sums_are_those_of_each_groups_cells(as_format):
    pb = aggregate(make(CELLS, counts=COUNTS, as_format=as_format), ["ct", "d"])

    np.testing.assert_array_equal(pb.X.toarray(), SUMS)


@pytest.mark.parametrize("as_format", ["dense", "csr", "csc"])
def test_the_sums_are_a_csr_matrix(as_format):
    pb = aggregate(make(CELLS, counts=COUNTS, as_format=as_format), ["ct", "d"])

    assert isinstance(pb.X, sparse.csr_matrix)


@pytest.mark.parametrize(
    "dtype", [np.uint16, np.int32, np.int64, np.float32, np.float64], ids=lambda d: d.__name__
)
def test_the_sums_are_int64_whatever_the_input(dtype):
    pb = aggregate(make(CELLS, counts=COUNTS.astype(dtype)), ["ct", "d"])

    assert pb.X.dtype == np.dtype("int64")


def test_total_counts_are_the_sums_of_each_sample():
    obs = aggregate(make(CELLS, counts=COUNTS), ["ct", "d"]).obs

    assert obs["total_counts"].tolist() == [10, 9]


def test_counts_from_a_layer():
    ad = make(CELLS, counts=np.zeros_like(COUNTS))
    ad.layers["counts"] = sparse.csr_matrix(COUNTS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pb = dp.aggregate_pseudobulk(ad, groupby=["ct", "d"], layer="counts")

    np.testing.assert_array_equal(pb.X.toarray(), SUMS)


def test_values_that_are_not_whole_numbers_give_a_warning():
    ad = make(CELLS, counts=COUNTS + 0.7)

    with pytest.warns(UserWarning, match="non-integer"):
        dp.aggregate_pseudobulk(ad, groupby=["ct", "d"])


def test_values_that_are_not_whole_numbers_are_truncated_after_summing():
    ad = make(CELLS, counts=np.full(COUNTS.shape, 0.7))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pb = dp.aggregate_pseudobulk(ad, groupby=["ct", "d"])

    np.testing.assert_array_equal(pb.X.toarray(), np.ones((2, 3), dtype=np.int64))


@pytest.mark.parametrize(
    "dtype", [np.uint16, np.int32, np.int64, np.float64, np.bool_], ids=lambda d: d.__name__
)
def test_whole_numbers_give_no_warning(dtype):
    ad = make(
        CELLS, counts=(COUNTS > 0).astype(dtype) if dtype is np.bool_ else COUNTS.astype(dtype)
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dp.aggregate_pseudobulk(ad, groupby=["ct", "d"])


def test_boolean_counts_are_summed_as_ones():
    ad = make(CELLS, counts=COUNTS > 0)
    pb = aggregate(ad, ["ct", "d"])

    np.testing.assert_array_equal(pb.X.toarray(), np.array([[2, 2, 1], [1, 1, 2]]))


def test_a_matrix_of_zeros_gives_no_warning_and_zero_sums():
    ad = make(CELLS, counts=np.zeros(COUNTS.shape, dtype=np.float64))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pb = dp.aggregate_pseudobulk(ad, groupby=["ct", "d"])

    assert pb.X.nnz == 0


# =============================================================================
# The groupby argument
# =============================================================================

CELLS_FOR_GROUPBY = {"ct": ["T", "B"], "donor": ["d1", "d2"]}


def _groupby_error(groupby, cells=CELLS_FOR_GROUPBY):
    with pytest.raises(ValueError) as raised:
        dp.aggregate_pseudobulk(make(cells), groupby=groupby)
    return str(raised.value)


def test_a_groupby_column_not_in_the_metadata_raises():
    with pytest.raises(ValueError, match="'dnor'"):
        dp.aggregate_pseudobulk(make(CELLS_FOR_GROUPBY), groupby=["ct", "dnor"])


def test_the_error_names_the_argument():
    assert "groupby" in _groupby_error(["ct", "dnor"])


@pytest.mark.parametrize("missing", ["a1", "b2"])
def test_every_missing_column_is_named(missing):
    assert f"'{missing}'" in _groupby_error(["ct", "a1", "b2"])


@pytest.mark.parametrize("column", ["ct", "donor"])
def test_the_columns_there_are_are_listed(column):
    message = _groupby_error(["ct", "dnor"])
    assert "Available columns" in message
    assert f"'{column}'" in message.split("Available columns")[1]


@pytest.mark.parametrize(
    "missing",
    [
        pytest.param("donor", id="contained_in_a_column"),
        pytest.param("Donor", id="contained_in_a_column_case_aside"),
        pytest.param("donor_id_x", id="containing_a_column"),
    ],
)
def test_a_near_name_is_suggested(missing):
    cells = {"ct": ["T", "B"], "donor_id": ["d1", "d2"]}
    message = _groupby_error(["ct", missing], cells)
    assert f"'{missing}' -> ['donor_id']" in message


def test_without_a_near_name_there_is_no_suggestion():
    assert "Did you mean" not in _groupby_error(["ct", "dnor"])


@pytest.mark.parametrize(
    "groupby",
    [
        pytest.param("ct", id="text"),
        pytest.param(("ct", "donor"), id="tuple"),
        pytest.param(None, id="none"),
    ],
)
def test_groupby_that_is_not_a_list_raises_type_error(groupby):
    with pytest.raises(TypeError, match="groupby"):
        dp.aggregate_pseudobulk(make(CELLS_FOR_GROUPBY), groupby=groupby)


def test_an_empty_groupby_raises():
    with pytest.raises(ValueError, match="groupby cannot be an empty list"):
        dp.aggregate_pseudobulk(make(CELLS_FOR_GROUPBY), groupby=[])
