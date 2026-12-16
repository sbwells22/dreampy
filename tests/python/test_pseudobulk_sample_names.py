"""
The names of the pseudobulk samples.

aggregate_pseudobulk(ad, groupby) names each sample by the values of its
groupby columns, joined with a colon in the order of groupby:
"celltype_A:donor_001:site_A". Until 0.2.0 the name was the text of a Python
tuple, "('celltype_A', 'donor_001', 'site_A')", which anndata made from a
tuple index with a warning.

    1. A name is the groupby values of the sample, as text, joined with ":"
       in the order of groupby. With one groupby column it is the value.
    2. Every name is a str, and anndata does not warn that it had to make
       the names into text.
    3. The samples are in the order they were in before the names changed:
       sorted by the first groupby value, then the second, and so on. That
       is not always the sorted order of the names.
    4. Each row of counts and of obs belongs to the sample its name says.
    5. A groupby value that contains ":" raises ValueError, which names the
       column and the value. Nothing is returned. The names could not be
       taken apart again, and two samples could come to one name.
    6. Only the values in the data count for rule 5, and only the groupby
       columns: an unused category, and a colon in another column, are
       accepted.

The data are made by hand and are small. No model is fitted.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import dreampy as dp

SEED = 11
N_GENES = 6
CELLS_PER_SAMPLE = 5

CELLTYPES = ["celltype_A", "celltype_B"]
DONORS = ["donor_001", "donor_002", "donor_003"]
SITE_OF = {"donor_001": "site_A", "donor_002": "site_B", "donor_003": "site_A"}

GROUPBY = ["celltype", "sample_id", "site"]


def make_cells(celltypes=CELLTYPES, donors=DONORS, site_of=None):
    """Cells of every cell type and donor, with counts drawn at seed 11."""
    site_of = SITE_OF if site_of is None else site_of
    rows = [
        {"celltype": celltype, "sample_id": donor, "site": site_of[donor]}
        for celltype in celltypes
        for donor in donors
        for _ in range(CELLS_PER_SAMPLE)
    ]
    obs = pd.DataFrame(rows)
    obs.index = [f"cell_{i:04d}" for i in range(len(obs))]

    # The cells are shuffled so that no test passes by the order of the input.
    rng = np.random.default_rng(SEED)
    obs = obs.iloc[rng.permutation(len(obs))]

    counts = rng.poisson(5.0, size=(len(obs), N_GENES)).astype(np.int64)
    var = pd.DataFrame(index=[f"gene_{j}" for j in range(N_GENES)])
    return AnnData(X=counts, obs=obs, var=var)


def dense(matrix):
    """The counts as a dense array, whatever form they are stored in."""
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


# =============================================================================
# 1. What a name is
# =============================================================================


class TestName:
    def test_three_groupby_columns_are_joined_with_colons(self):
        pb = dp.aggregate_pseudobulk(make_cells(), groupby=GROUPBY)

        expected = {
            f"{celltype}:{donor}:{SITE_OF[donor]}" for celltype in CELLTYPES for donor in DONORS
        }
        assert set(pb.obs_names) == expected

    def test_there_is_one_name_to_a_sample(self):
        pb = dp.aggregate_pseudobulk(make_cells(), groupby=GROUPBY)

        assert pb.n_obs == len(CELLTYPES) * len(DONORS)
        assert len(set(pb.obs_names)) == pb.n_obs

    def test_two_groupby_columns(self):
        pb = dp.aggregate_pseudobulk(make_cells(), groupby=["celltype", "sample_id"])

        expected = {f"{celltype}:{donor}" for celltype in CELLTYPES for donor in DONORS}
        assert set(pb.obs_names) == expected

    def test_the_order_of_groupby_is_the_order_in_the_name(self):
        pb = dp.aggregate_pseudobulk(make_cells(), groupby=["sample_id", "celltype"])

        expected = {f"{donor}:{celltype}" for celltype in CELLTYPES for donor in DONORS}
        assert set(pb.obs_names) == expected

    def test_one_groupby_column_gives_the_value_itself(self):
        pb = dp.aggregate_pseudobulk(make_cells(), groupby=["celltype"])

        assert list(pb.obs_names) == CELLTYPES

    def test_a_value_that_is_a_number_is_written_as_text(self):
        cells = make_cells()
        cells.obs["batch"] = [1 if donor == "donor_001" else 2 for donor in cells.obs["sample_id"]]

        pb = dp.aggregate_pseudobulk(cells, groupby=["celltype", "batch"])

        expected = {f"{celltype}:{batch}" for celltype in CELLTYPES for batch in (1, 2)}
        assert set(pb.obs_names) == expected

    def test_categorical_columns_give_the_same_names(self):
        cells = make_cells()
        plain = dp.aggregate_pseudobulk(cells, groupby=GROUPBY)

        for column in GROUPBY:
            cells.obs[column] = cells.obs[column].astype("category")
        categorical = dp.aggregate_pseudobulk(cells, groupby=GROUPBY)

        assert list(categorical.obs_names) == list(plain.obs_names)


# =============================================================================
# 2. The names are text, and anndata has nothing to convert
# =============================================================================


class TestNamesAreText:
    def test_every_name_is_a_str(self):
        pb = dp.aggregate_pseudobulk(make_cells(), groupby=GROUPBY)

        assert all(isinstance(name, str) for name in pb.obs_names)

    def test_anndata_does_not_warn_about_the_names(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dp.aggregate_pseudobulk(make_cells(), groupby=GROUPBY)

        about_names = [
            str(w.message)
            for w in caught
            if type(w.message).__name__ == "ImplicitModificationWarning"
            or "str index" in str(w.message)
        ]
        assert about_names == []


# =============================================================================
# 3. The order of the samples
# =============================================================================


class TestOrder:
    # "a" sorts before "a1" as a value, so every sample of "a" comes first.
    # As whole names it is the other way round, since "1" sorts before ":".
    CELLTYPES = ("a", "a1")
    DONORS = ("x", "y")

    def aggregate(self):
        cells = make_cells(self.CELLTYPES, self.DONORS, {"x": "s", "y": "s"})
        return dp.aggregate_pseudobulk(cells, groupby=["celltype", "sample_id"])

    def test_the_samples_are_sorted_by_value_not_by_name(self):
        pb = self.aggregate()

        assert list(pb.obs_names) == ["a:x", "a:y", "a1:x", "a1:y"]

    def test_the_example_does_tell_the_two_orders_apart(self):
        names = ["a:x", "a:y", "a1:x", "a1:y"]

        assert sorted(names) != names

    def test_the_samples_of_an_assay_are_together(self):
        pb = self.aggregate()

        assert list(pb.obs["assays"]) == ["a", "a", "a1", "a1"]


# =============================================================================
# 4. A row belongs to the sample its name says
# =============================================================================


class TestRowsMatchNames:
    def test_the_counts_of_a_row_are_the_sums_of_its_cells(self):
        cells = make_cells()
        pb = dp.aggregate_pseudobulk(cells, groupby=GROUPBY)

        cell_counts = dense(cells.X)
        sums = dense(pb.X)
        for row, name in enumerate(pb.obs_names):
            celltype, donor, site = name.split(":")
            mask = (
                (cells.obs["celltype"] == celltype)
                & (cells.obs["sample_id"] == donor)
                & (cells.obs["site"] == site)
            ).to_numpy()
            assert mask.sum() == CELLS_PER_SAMPLE
            np.testing.assert_array_equal(sums[row], cell_counts[mask].sum(axis=0))

    def test_the_groupby_columns_of_a_row_are_the_parts_of_its_name(self):
        pb = dp.aggregate_pseudobulk(make_cells(), groupby=GROUPBY)

        for name, (_, row) in zip(pb.obs_names, pb.obs.iterrows(), strict=True):
            assert name.split(":") == [str(row[column]) for column in GROUPBY]

    def test_the_assay_of_a_row_is_the_first_part_of_its_name(self):
        pb = dp.aggregate_pseudobulk(make_cells(), groupby=GROUPBY)

        assert [name.split(":")[0] for name in pb.obs_names] == list(pb.obs["assays"])

    def test_the_number_of_cells_of_a_row(self):
        pb = dp.aggregate_pseudobulk(make_cells(), groupby=GROUPBY)

        assert list(pb.obs["n_cells"]) == [CELLS_PER_SAMPLE] * pb.n_obs


# =============================================================================
# 5. A value with a colon in it
# =============================================================================


def cells_with(column, old, new):
    """The cells, with one value of one column replaced."""
    cells = make_cells()
    cells.obs[column] = cells.obs[column].replace({old: new})
    return cells


COLON_CASES = [
    ("celltype", "celltype_A", "CD4:Treg"),
    ("sample_id", "donor_002", "donor:002"),
    ("site", "site_B", "site:B"),
]


class TestColonInAValue:
    @pytest.mark.parametrize(("column", "old", "new"), COLON_CASES)
    def test_it_raises_value_error(self, column, old, new):
        cells = cells_with(column, old, new)

        with pytest.raises(ValueError, match=":"):
            dp.aggregate_pseudobulk(cells, groupby=GROUPBY)

    @pytest.mark.parametrize(("column", "old", "new"), COLON_CASES)
    def test_the_error_names_the_column(self, column, old, new):
        cells = cells_with(column, old, new)

        with pytest.raises(ValueError) as error:
            dp.aggregate_pseudobulk(cells, groupby=GROUPBY)
        assert repr(column) in str(error.value)

    @pytest.mark.parametrize(("column", "old", "new"), COLON_CASES)
    def test_the_error_names_the_value(self, column, old, new):
        cells = cells_with(column, old, new)

        with pytest.raises(ValueError) as error:
            dp.aggregate_pseudobulk(cells, groupby=GROUPBY)
        assert repr(new) in str(error.value)

    def test_a_single_groupby_column_is_checked_too(self):
        cells = cells_with("celltype", "celltype_A", "CD4:Treg")

        with pytest.raises(ValueError, match=":"):
            dp.aggregate_pseudobulk(cells, groupby=["celltype"])

    def test_a_categorical_value_is_checked_too(self):
        cells = cells_with("celltype", "celltype_A", "CD4:Treg")
        cells.obs["celltype"] = cells.obs["celltype"].astype("category")

        with pytest.raises(ValueError, match=":"):
            dp.aggregate_pseudobulk(cells, groupby=GROUPBY)

    def test_the_cells_are_left_as_they_were(self):
        cells = cells_with("celltype", "celltype_A", "CD4:Treg")
        obs_before = cells.obs.copy()
        counts_before = dense(cells.X).copy()

        with pytest.raises(ValueError, match=":"):
            dp.aggregate_pseudobulk(cells, groupby=GROUPBY)

        pd.testing.assert_frame_equal(cells.obs, obs_before)
        np.testing.assert_array_equal(dense(cells.X), counts_before)


# =============================================================================
# 6. What is not a value with a colon in it
# =============================================================================


class TestColonElsewhere:
    def test_a_colon_in_a_column_outside_groupby_is_accepted(self):
        cells = make_cells()
        cells.obs["note"] = "ratio 1:2"

        pb = dp.aggregate_pseudobulk(cells, groupby=GROUPBY)

        assert pb.n_obs == len(CELLTYPES) * len(DONORS)

    def test_a_column_outside_groupby_with_a_colon_is_carried_over(self):
        cells = make_cells()
        cells.obs["note"] = "ratio 1:2"

        pb = dp.aggregate_pseudobulk(cells, groupby=GROUPBY)

        assert list(pb.obs["note"]) == ["ratio 1:2"] * pb.n_obs

    def test_an_unused_category_with_a_colon_is_accepted(self):
        cells = make_cells()
        cells.obs["celltype"] = pd.Categorical(
            cells.obs["celltype"], categories=[*CELLTYPES, "CD4:Treg"]
        )

        pb = dp.aggregate_pseudobulk(cells, groupby=GROUPBY)

        assert len(set(pb.obs_names)) == len(CELLTYPES) * len(DONORS)

    def test_a_colon_in_a_cell_name_is_accepted(self):
        cells = make_cells()
        cells.obs.index = [f"run1:{name}" for name in cells.obs.index]

        pb = dp.aggregate_pseudobulk(cells, groupby=GROUPBY)

        assert pb.n_obs == len(CELLTYPES) * len(DONORS)

    def test_a_colon_in_a_gene_name_is_accepted(self):
        cells = make_cells()
        cells.var.index = [f"chr1:{name}" for name in cells.var.index]

        pb = dp.aggregate_pseudobulk(cells, groupby=GROUPBY)

        assert list(pb.var_names) == [f"chr1:gene_{j}" for j in range(N_GENES)]
