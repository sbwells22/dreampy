"""
validation/python/compare_runs.py compares two runs of the cd4_treg comparison
as it compares two runs of a dataset validation script.

A run of validate_cd4_treg.py is a folder of tables by layer and run. The tool
reads it in units, one per layer and run ("layer_a/sex_age_satterthwaite"),
and writes the same six report files it writes for a dataset:

    1. Two identical runs differ in nothing.
    2. A value that changes is found in its unit, file, column and gene: a
       quantity of the fit table, named "quantity[column]"; a value of the
       gene table; the weights, which belong to the Satterthwaite run of
       their model in layer B only; the residuals, which belong to the
       Satterthwaite run of the sex_age model in each layer only.
    3. A change of status is found, into low_df and out of it, and the
       report counts low_df.
    4. A gene crosses the threshold on its raw p-value, except in layer B's
       tissue_age_satterthwaite, which fits every gene, where it crosses on
       its Benjamini-Hochberg adjusted p-value, within its column, and only
       there. The table of genes that cross has the same columns in every
       unit.
    5. The prior of each unit is compared; a run without the prior file,
       as the runs of 0.2.0 are, has it "not recorded".
    6. Outputs that one run does not have (weights, residuals, priors) are
       named in the report and are not an error.
    7. A gate that changes result is found, by layer, run and quantity.
    8. The tool refuses a folder that is in neither layout or in both, a
       folder in the other layout from the one asked for, two folders in
       different layouts, and a folder compared with itself.

The runs are made in a temporary folder by the tests, with numbers of at
most 12 significant digits. Run B starts as a copy of run A, file by file.

The tool is loaded from its file, because validation/python is not a package.
"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "validation" / "python" / "compare_runs.py"
DATASET = "cd4_treg"
ASSAY = "cd4_treg"

SEED = 11
ALPHA = 0.05
N_GENES = 30
N_SUBSET = 10
SAMPLES = [f"s{i}" for i in range(8)]
GENES = [f"g{i:02d}" for i in range(N_GENES)]
SUBSET = GENES[:N_SUBSET]

LAYERS = ["layer_a", "layer_b"]
RUNS = {
    "tissue_age_satterthwaite": "tissue_age",
    "tissue_age_kenward_roger": "tissue_age",
    "sex_age_satterthwaite": "sex_age",
    "sex_age_kenward_roger": "sex_age",
}
ALL_GENES_UNIT = "layer_b/tissue_age_satterthwaite"
CONTRASTS = ["T1_old_minus_young", "average_old_minus_young"]
COLUMNS = {
    "tissue_age": ["tissue_ageT1_0", "tissue_ageT1_1"],
    "sex_age": ["(Intercept)", "sexmale", "age_groups1"],
}
GROUPINGS = {"tissue_age": ["donor_id"], "sex_age": ["donor_id", "tissue_abbrev"]}
QUANTITIES = ["estimate", "stdev_unscaled", "df_residual", "df_total", "t", "p_value", "lods"]

SIGNIFICANCE_COLUMNS = [
    "unit", "column", "gene", "change", "tested_on",
    "p_a", "p_b", "adj_p_a", "adj_p_b", "t_a", "t_b",
]  # fmt: skip

# The all-genes unit, contrast "average_old_minus_young": five genes with a
# very small p-value, a gene X whose adjusted p-value is 0.045 (raw 0.009,
# rank 6 of 30), and a gene Y whose raw p-value is 0.04 and whose adjusted
# p-value is far above the threshold. The other genes are at 0.5 and above.
BH_COLUMN = "average_old_minus_young"
BH_SMALL = {"g10": 0.0001, "g11": 0.0002, "g12": 0.0003, "g13": 0.0004, "g14": 0.0005}
BH_X, BH_X_P = "g15", 0.009
BH_Y, BH_Y_P = "g16", 0.04


# -----------------------------------------------------------------------------
# The tool
# -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def compare_runs():
    if not TOOL_PATH.is_file():
        pytest.fail(f"{TOOL_PATH} does not exist")
    spec = importlib.util.spec_from_file_location("compare_runs", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_runs"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules["compare_runs"]
        raise
    yield module
    sys.modules.pop("compare_runs", None)


# -----------------------------------------------------------------------------
# Making runs
# -----------------------------------------------------------------------------


def short(values):
    array = np.asarray(values, dtype=float)
    flat = [float(f"{v:.12g}") if np.isfinite(v) else v for v in array.ravel()]
    return np.array(flat).reshape(array.shape)


def bh(p):
    """Benjamini-Hochberg over the finite values, NaN elsewhere."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    finite = np.isfinite(p)
    values = p[finite]
    m = values.size
    if m == 0:
        return out
    order = np.argsort(values)
    ranked = values[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(m)
    result[order] = np.minimum(adjusted, 1.0)
    out[finite] = result
    return out


def _fit_table(rng, layer, run):
    model = RUNS[run]
    every_gene = f"{layer}/{run}" == ALL_GENES_UNIT
    frames = []
    kinds = [("contrast", c) for c in CONTRASTS] if model == "tissue_age" else []
    kinds += [("coefficient", c) for c in COLUMNS[model]]
    for kind, column in kinds:
        genes = GENES if (every_gene and kind == "contrast") else SUBSET
        n = len(genes)
        frame = pd.DataFrame({"run": run, "gene": genes, "column": column, "kind": kind})
        frame["estimate"] = short(rng.normal(0, 1, n))
        frame["stdev_unscaled"] = short(rng.uniform(0.1, 0.5, n))
        frame["df_residual"] = short(rng.uniform(5, 30, n))
        frame["df_total"] = short(rng.uniform(30, 60, n))
        frame["t"] = short(rng.normal(0, 3, n))
        frame["p_value"] = short(rng.uniform(0.5, 1.0, n))
        frame["lods"] = short(rng.normal(-3, 1, n))
        if every_gene and column == BH_COLUMN:
            p = frame.set_index("gene")["p_value"].copy()
            for gene, value in BH_SMALL.items():
                p[gene] = value
            p[BH_X] = BH_X_P
            p[BH_Y] = BH_Y_P
            frame["p_value"] = p.to_numpy()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _gene_table(rng, layer, run):
    model = RUNS[run]
    genes = GENES if f"{layer}/{run}" == ALL_GENES_UNIT else SUBSET
    n = len(genes)
    table = pd.DataFrame(
        {
            "gene": genes,
            "run": run,
            "status": ["boundary"] + ["success"] * (n - 1),
            "sigma": short(rng.uniform(0.2, 1.5, n)),
            "rdf": short(rng.uniform(5, 30, n)),
            "s2_post": short(rng.uniform(0.1, 1.0, n)),
            "ddf_method_used": "Kenward-Roger" if "kenward" in run else "Satterthwaite",
        }
    )
    for grouping in GROUPINGS[model]:
        table[f"theta_{grouping}"] = short(rng.uniform(0, 2, n))
    return table


def _matrix(rng):
    frame = pd.DataFrame(short(rng.uniform(0.5, 3.0, (N_SUBSET, len(SAMPLES)))), columns=SAMPLES)
    frame.index = pd.Index(SUBSET, name="gene")
    return frame


def write_run(folder: Path, priors=True, matrices=True, run_info=True) -> None:
    """A run of validate_cd4_treg.py, as 0.2.1 writes it unless told to leave things out."""
    rng = np.random.RandomState(SEED)
    folder.mkdir(parents=True)
    metrics, prior_rows = [], []
    for layer in LAYERS:
        for run in RUNS:
            _fit_table(rng, layer, run).to_csv(
                folder / f"{ASSAY}_py_fit_{layer}_{run}.csv", index=False
            )
            _gene_table(rng, layer, run).to_csv(
                folder / f"{ASSAY}_py_gene_{layer}_{run}.csv", index=False
            )
            for quantity in ("estimate", "sigma"):
                metrics.append(
                    dict(
                        layer=layer,
                        run=run,
                        quantity=quantity,
                        n_values=N_SUBSET,
                        max_abs_diff=0.001,
                        max_rel_diff=0.0001,
                        pearson_r=0.9999,
                        gate="corr_min=0.999",
                        n_past_tolerance=0,
                        passed=True,
                    )
                )
            prior_rows.append(dict(layer=layer, run=run, s2_prior=0.25, df_prior=6.5))
    pd.DataFrame(metrics).to_csv(folder / f"{ASSAY}_py_metrics.csv", index=False)
    pd.DataFrame(
        [dict(layer="layer_a", run="sex_age_satterthwaite", r_status="not_singular",
              dreampy_status="success", n_genes=N_SUBSET)]
    ).to_csv(folder / f"{ASSAY}_py_status.csv", index=False)  # fmt: skip
    pd.DataFrame(columns=["layer", "run", "gene", "kind", "r", "dreampy"]).to_csv(
        folder / f"{ASSAY}_py_disagreements.csv", index=False
    )
    if priors:
        pd.DataFrame(prior_rows).to_csv(folder / f"{ASSAY}_py_priors.csv", index=False)
    if matrices:
        for model in ("tissue_age", "sex_age"):
            _matrix(rng).to_csv(folder / f"{ASSAY}_py_weights_layer_b_{model}.csv")
        for layer in LAYERS:
            _matrix(rng).to_csv(folder / f"{ASSAY}_py_residuals_{layer}_sex_age.csv")
    if run_info:
        info = {"dataset": "wells2025", "assay": ASSAY, "config": "default",
                "dreampy_version": "0.2.1", "timestamp": "2026-12-21T12:00:00",
                "seconds": {"layer_a": 30.0, "layer_b": 300.0}}  # fmt: skip
        (folder / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")


@pytest.fixture
def root(tmp_path):
    """The data root, and the cd4_treg folder under it."""
    data_root = tmp_path / "data"
    (data_root / "wells2025" / "cd4_treg").mkdir(parents=True)
    return data_root


def cd4_dir(root: Path) -> Path:
    return root / "wells2025" / "cd4_treg"


@pytest.fixture
def pair(root):
    """Run A, and run B a copy of it file by file."""
    write_run(cd4_dir(root) / "run_a")
    shutil.copytree(cd4_dir(root) / "run_a", cd4_dir(root) / "run_b")
    return cd4_dir(root) / "run_a", cd4_dir(root) / "run_b"


def edit_csv(path: Path, change, **read):
    table = pd.read_csv(path, **read)
    change(table)
    table.to_csv(path, index=bool(read.get("index_col") is not None))


def run_compare(tool, root, a="run_a", b="run_b", dataset=DATASET):
    out = root.parent / "report"
    tool.compare(dataset, a, b, out=out, alpha=ALPHA, data_root=root)
    return out


def read(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / name, keep_default_na=True)


def changed_rows(out):
    differences = read(out, "differences.csv")
    return differences[differences["n_not_same"] > 0]


def assert_refused(tool, root, words, **kwargs):
    """CompareError, whose message, with every path of the test taken out, has the words."""
    with pytest.raises(tool.CompareError) as raised:
        run_compare(tool, root, **kwargs)
    message = (
        str(raised.value).replace(str(root.parent.resolve()), "").replace(str(root.parent), "")
    )
    assert words in message, message


# -----------------------------------------------------------------------------
# 1. Identical runs
# -----------------------------------------------------------------------------


def test_identical_runs_differ_in_nothing(compare_runs, root, pair):
    out = run_compare(compare_runs, root)
    differences = read(out, "differences.csv")
    assert len(differences) > 0
    assert int(differences["n_not_same"].sum()) == 0


def test_identical_runs_have_no_status_change(compare_runs, root, pair):
    out = run_compare(compare_runs, root)
    assert read(out, "status_changes.csv").empty


def test_identical_runs_have_no_gene_that_crosses(compare_runs, root, pair):
    out = run_compare(compare_runs, root)
    assert read(out, "significance_changes.csv").empty


def test_identical_runs_have_the_same_priors(compare_runs, root, pair):
    out = run_compare(compare_runs, root)
    priors = read(out, "priors.csv")
    assert len(priors) == len(LAYERS) * len(RUNS)
    assert priors["same"].astype(bool).all()


def test_identical_runs_have_no_gate_that_changes(compare_runs, root, pair):
    out = run_compare(compare_runs, root)
    gates = read(out, "gates.csv").fillna({"change": ""})
    assert (gates["change"] == "").all()


def test_every_unit_is_compared(compare_runs, root, pair):
    out = run_compare(compare_runs, root)
    units = set(read(out, "differences.csv")["unit"])
    assert units == {f"{layer}/{run}" for layer in LAYERS for run in RUNS}


# -----------------------------------------------------------------------------
# 2. A changed value is found where it is
# -----------------------------------------------------------------------------


def test_a_changed_fit_value_is_found_in_its_unit_column_and_gene(compare_runs, root, pair):
    _, run_b = pair

    def change(table):
        row = (table["gene"] == "g03") & (table["column"] == "sexmale")
        table.loc[row, "estimate"] = table.loc[row, "estimate"] + 0.01

    edit_csv(run_b / f"{ASSAY}_py_fit_layer_a_sex_age_satterthwaite.csv", change)
    rows = changed_rows(run_compare(compare_runs, root))
    assert len(rows) == 1
    row = rows.iloc[0]
    assert row["unit"] == "layer_a/sex_age_satterthwaite"
    assert row["file"] == "fit"
    assert row["column"] == "estimate[sexmale]"
    assert row["at"] == "g03"
    assert row["n_changed_beyond_rounding"] == 1


def test_a_changed_contrast_value_is_found_in_its_column(compare_runs, root, pair):
    _, run_b = pair

    def change(table):
        row = (table["gene"] == "g20") & (table["column"] == "T1_old_minus_young")
        table.loc[row, "df_residual"] = table.loc[row, "df_residual"] + 1.0

    edit_csv(run_b / f"{ASSAY}_py_fit_layer_b_tissue_age_satterthwaite.csv", change)
    rows = changed_rows(run_compare(compare_runs, root))
    assert list(rows["unit"]) == [ALL_GENES_UNIT]
    assert list(rows["column"]) == ["df_residual[T1_old_minus_young]"]
    assert list(rows["at"]) == ["g20"]


def test_a_changed_gene_value_is_found_in_its_unit_and_gene(compare_runs, root, pair):
    _, run_b = pair

    def change(table):
        table.loc[table["gene"] == "g05", "sigma"] *= 1.1

    edit_csv(run_b / f"{ASSAY}_py_gene_layer_b_sex_age_kenward_roger.csv", change)
    rows = changed_rows(run_compare(compare_runs, root))
    assert len(rows) == 1
    row = rows.iloc[0]
    assert (row["unit"], row["file"], row["column"], row["at"]) == (
        "layer_b/sex_age_kenward_roger",
        "gene",
        "sigma",
        "g05",
    )


@pytest.mark.parametrize("model", ["tissue_age", "sex_age"])
def test_a_changed_weight_is_found_in_the_satterthwaite_run_of_its_model(
    compare_runs, root, pair, model
):
    _, run_b = pair

    def change(table):
        table.loc["g02", "s3"] *= 1.05

    edit_csv(run_b / f"{ASSAY}_py_weights_layer_b_{model}.csv", change, index_col=0)
    rows = changed_rows(run_compare(compare_runs, root))
    assert len(rows) == 1
    row = rows.iloc[0]
    assert row["unit"] == f"layer_b/{model}_satterthwaite"
    assert row["file"] == f"weights_{model}"
    assert row["at"] == "g02"


@pytest.mark.parametrize("layer", LAYERS)
def test_a_changed_residual_is_found_in_the_sex_age_satterthwaite_run(
    compare_runs, root, pair, layer
):
    _, run_b = pair

    def change(table):
        table.loc["g07", "s0"] += 0.5

    edit_csv(run_b / f"{ASSAY}_py_residuals_{layer}_sex_age.csv", change, index_col=0)
    rows = changed_rows(run_compare(compare_runs, root))
    assert len(rows) == 1
    row = rows.iloc[0]
    assert row["unit"] == f"{layer}/sex_age_satterthwaite"
    assert row["file"] == "residuals_sex_age"
    assert row["at"] == "g07"


def test_each_matrix_is_compared_in_one_unit_only(compare_runs, root, pair):
    differences = read(run_compare(compare_runs, root), "differences.csv")
    for file in ("weights_tissue_age", "weights_sex_age", "residuals_sex_age"):
        units = list(differences.loc[differences["file"] == file, "unit"])
        expected = 2 if file == "residuals_sex_age" else 1
        assert len(units) == len(set(units)) == expected, (file, units)


# -----------------------------------------------------------------------------
# 3. Status
# -----------------------------------------------------------------------------


def test_a_change_into_and_out_of_low_df_is_found(compare_runs, root, pair):
    run_a, run_b = pair
    path = f"{ASSAY}_py_gene_layer_b_tissue_age_satterthwaite.csv"

    def into(table):
        table.loc[table["gene"] == "g25", "status"] = "low_df"

    def out_of(table):
        table.loc[table["gene"] == "g26", "status"] = "low_df"

    edit_csv(run_b / path, into)
    edit_csv(run_a / path, out_of)
    changes = read(run_compare(compare_runs, root), "status_changes.csv")
    assert list(changes.columns) == ["unit", "gene", "status_a", "status_b"]
    found = {tuple(r) for r in changes[["unit", "gene", "status_a", "status_b"]].to_numpy()}
    assert found == {
        (ALL_GENES_UNIT, "g25", "success", "low_df"),
        (ALL_GENES_UNIT, "g26", "low_df", "success"),
    }


def test_the_report_counts_low_df(compare_runs, root, pair):
    out = run_compare(compare_runs, root)
    assert "low_df_a" in (out / "report.md").read_text()


# -----------------------------------------------------------------------------
# 4. Genes that cross the threshold
# -----------------------------------------------------------------------------


def _set_p(path: Path, column: str, values: dict):
    def change(table):
        for gene, value in values.items():
            row = (table["gene"] == gene) & (table["column"] == column)
            assert row.sum() == 1, (gene, column)
            table.loc[row, "p_value"] = value

    edit_csv(path, change)


def test_the_test_data_puts_x_below_the_threshold_only_after_adjustment():
    # A check of the inputs the next tests rely on, not of the tool.
    p = np.array([0.6] * (N_GENES - 7) + list(BH_SMALL.values()) + [BH_X_P, BH_Y_P])
    adjusted = bh(p)
    assert adjusted[-2] < ALPHA < adjusted[-1]
    p_b = p.copy()
    p_b[N_GENES - 7] = p_b[N_GENES - 6] = 0.6
    assert bh(p_b)[-2] > ALPHA


def test_a_gene_crosses_on_its_raw_p_in_a_unit_of_the_subset(compare_runs, root, pair):
    _, run_b = pair
    path = run_b / f"{ASSAY}_py_fit_layer_a_sex_age_satterthwaite.csv"
    _set_p(pair[0] / path.name, "sexmale", {"g04": 0.04})
    _set_p(path, "sexmale", {"g04": 0.06})
    rows = read(run_compare(compare_runs, root), "significance_changes.csv")
    assert len(rows) == 1
    row = rows.iloc[0]
    assert (row["unit"], row["column"], row["gene"]) == (
        "layer_a/sex_age_satterthwaite",
        "sexmale",
        "g04",
    )
    assert row["change"] == "lost_in_b"
    assert row["tested_on"] == "p"
    assert (row["p_a"], row["p_b"]) == (0.04, 0.06)
    assert np.isnan(row["adj_p_a"]) and np.isnan(row["adj_p_b"])


def test_in_the_all_genes_unit_a_gene_crosses_on_its_adjusted_p(compare_runs, root, pair):
    _, run_b = pair
    path = run_b / f"{ASSAY}_py_fit_layer_b_tissue_age_satterthwaite.csv"
    # Two of the five small p-values become large: X falls from rank 6 to 4.
    _set_p(path, BH_COLUMN, {"g10": 0.6, "g11": 0.6})
    rows = read(run_compare(compare_runs, root), "significance_changes.csv")
    x = rows[(rows["gene"] == BH_X) & (rows["column"] == BH_COLUMN)]
    assert len(x) == 1
    row = x.iloc[0]
    assert row["unit"] == ALL_GENES_UNIT
    assert row["change"] == "lost_in_b"
    assert row["tested_on"] == "adj_p"
    assert row["p_a"] == row["p_b"] == BH_X_P
    assert row["adj_p_a"] < ALPHA < row["adj_p_b"]


def test_in_the_all_genes_unit_the_adjusted_p_is_that_of_its_column(compare_runs, root, pair):
    _, run_b = pair
    path = run_b / f"{ASSAY}_py_fit_layer_b_tissue_age_satterthwaite.csv"
    _set_p(path, BH_COLUMN, {"g10": 0.6, "g11": 0.6})
    rows = read(run_compare(compare_runs, root), "significance_changes.csv")
    row = rows[(rows["gene"] == BH_X) & (rows["column"] == BH_COLUMN)].iloc[0]
    fit_a = pd.read_csv(pair[0] / path.name)
    p_a = fit_a.loc[fit_a["column"] == BH_COLUMN].set_index("gene")["p_value"]
    expected = pd.Series(bh(p_a.to_numpy()), index=p_a.index)[BH_X]
    assert row["adj_p_a"] == pytest.approx(expected, rel=1e-12)


def test_in_the_all_genes_unit_a_raw_p_that_crosses_alone_is_not_a_crossing(
    compare_runs, root, pair
):
    _, run_b = pair
    path = run_b / f"{ASSAY}_py_fit_layer_b_tissue_age_satterthwaite.csv"
    _set_p(path, BH_COLUMN, {BH_Y: 0.06})
    rows = read(run_compare(compare_runs, root), "significance_changes.csv")
    assert rows.empty


def test_the_table_of_genes_that_cross_has_one_set_of_columns(compare_runs, root, pair):
    run_a, run_b = pair
    _set_p(run_a / f"{ASSAY}_py_fit_layer_a_sex_age_satterthwaite.csv", "sexmale", {"g04": 0.04})
    _set_p(run_b / f"{ASSAY}_py_fit_layer_a_sex_age_satterthwaite.csv", "sexmale", {"g04": 0.06})
    _set_p(
        run_b / f"{ASSAY}_py_fit_layer_b_tissue_age_satterthwaite.csv",
        BH_COLUMN,
        {"g10": 0.6, "g11": 0.6},
    )
    rows = read(run_compare(compare_runs, root), "significance_changes.csv")
    assert list(rows.columns) == SIGNIFICANCE_COLUMNS
    assert set(rows["tested_on"]) == {"p", "adj_p"}


def test_an_empty_table_of_genes_that_cross_has_the_same_columns(compare_runs, root, pair):
    rows = read(run_compare(compare_runs, root), "significance_changes.csv")
    assert list(rows.columns) == SIGNIFICANCE_COLUMNS


# -----------------------------------------------------------------------------
# 5. Priors
# -----------------------------------------------------------------------------


def test_a_changed_prior_is_found_in_its_unit(compare_runs, root, pair):
    _, run_b = pair

    def change(table):
        row = (table["layer"] == "layer_b") & (table["run"] == "sex_age_kenward_roger")
        table.loc[row, "s2_prior"] = 0.3

    edit_csv(run_b / f"{ASSAY}_py_priors.csv", change)
    priors = read(run_compare(compare_runs, root), "priors.csv")
    not_same = priors.loc[~priors["same"].astype(bool), "unit"]
    assert list(not_same) == ["layer_b/sex_age_kenward_roger"]


def test_a_run_without_priors_has_them_not_recorded(compare_runs, root):
    write_run(cd4_dir(root) / "run_a", priors=False)
    write_run(cd4_dir(root) / "run_b")
    out = run_compare(compare_runs, root)
    priors = read(out, "priors.csv")
    assert priors["s2_prior_a"].isna().all() and priors["df_prior_a"].isna().all()
    assert priors["s2_prior_b"].notna().all()
    report = (out / "report.md").read_text()
    section = report[report.index("## 5.") : report.index("## 6.")]
    assert "Not recorded in A" in section


# -----------------------------------------------------------------------------
# 6. Outputs one run does not have
# -----------------------------------------------------------------------------


def test_a_run_of_0_2_0_is_compared_and_what_it_lacks_is_named(compare_runs, root):
    write_run(cd4_dir(root) / "run_a", priors=False, matrices=False, run_info=False)
    write_run(cd4_dir(root) / "run_b")
    out = run_compare(compare_runs, root)
    report = (out / "report.md").read_text()
    for name in (
        f"{ASSAY}_py_weights_layer_b_tissue_age.csv (A)",
        f"{ASSAY}_py_weights_layer_b_sex_age.csv (A)",
        f"{ASSAY}_py_residuals_layer_a_sex_age.csv (A)",
        f"{ASSAY}_py_residuals_layer_b_sex_age.csv (A)",
        f"{ASSAY}_py_priors.csv (A)",
    ):
        assert name in report, name
    differences = read(out, "differences.csv")
    assert not differences["file"].str.startswith(("weights_", "residuals_")).any()
    assert int(differences["n_not_same"].sum()) == 0


# -----------------------------------------------------------------------------
# 7. Gates
# -----------------------------------------------------------------------------


def test_a_gate_that_changes_result_is_found_by_layer_run_and_quantity(compare_runs, root, pair):
    _, run_b = pair

    def change(table):
        row = (
            (table["layer"] == "layer_a")
            & (table["run"] == "tissue_age_kenward_roger")
            & (table["quantity"] == "sigma")
        )
        table.loc[row, "passed"] = False

    edit_csv(run_b / f"{ASSAY}_py_metrics.csv", change)
    gates = read(run_compare(compare_runs, root), "gates.csv").fillna({"change": ""})
    changed = gates[gates["change"] != ""]
    assert len(changed) == 1
    row = changed.iloc[0]
    assert (row["layer"], row["run"], row["quantity"], row["change"]) == (
        "layer_a",
        "tissue_age_kenward_roger",
        "sigma",
        "pass to fail",
    )


# -----------------------------------------------------------------------------
# 8. What the tool refuses
# -----------------------------------------------------------------------------


def test_a_folder_in_neither_layout_is_refused(compare_runs, root, pair):
    (cd4_dir(root) / "empty").mkdir()
    assert_refused(compare_runs, root, "layout", a="run_a", b="empty")


def test_a_folder_in_both_layouts_is_refused(compare_runs, root, pair):
    _, run_b = pair
    (run_b / "cd4_naive_py_ebayes.csv").write_text("gene,s2_prior\ng00,0.5\n")
    assert_refused(compare_runs, root, "layout")


def test_a_dataset_folder_is_refused_for_cd4_treg(compare_runs, root, pair):
    folder = cd4_dir(root) / "dataset_like"
    folder.mkdir()
    (folder / "cd4_naive_py_ebayes.csv").write_text("gene,s2_prior\ng00,0.5\n")
    assert_refused(compare_runs, root, "layout", a="run_a", b="dataset_like")


def test_a_cd4_treg_folder_is_refused_for_a_dataset(compare_runs, root, pair):
    (root / "wells2025" / "proposed").mkdir()
    (root / "wells2025" / "proposed" / "cd4_naive_py_ebayes.csv").write_text(
        "gene,s2_prior\ng00,0.5\n"
    )
    assert_refused(
        compare_runs,
        root,
        "layout",
        a="proposed",
        b=str(cd4_dir(root) / "run_a"),
        dataset="wells2025",
    )


def test_a_folder_compared_with_itself_is_refused(compare_runs, root, pair):
    assert_refused(compare_runs, root, "same folder", a="run_a", b="run_a")


def test_a_link_to_the_other_folder_is_refused(compare_runs, root, pair):
    link = cd4_dir(root) / "latest"
    try:
        link.symlink_to(pair[0], target_is_directory=True)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"symbolic links cannot be made here: {error}")
    assert_refused(compare_runs, root, "same folder", a="run_a", b="latest")
