"""
compare_runs.py — compare two runs of a validation script.

A run is a folder of outputs written by one of the validation scripts. This
tool takes two of them, A and B, and reports what differs. It runs no model and
reads nothing but those folders.

Two layouts of run folder are read, each by a reader of its own behind one
interface, so that the comparison and the report work on units:

  dataset    written by validate_wells2025.py and validate_perez2022.py, for
             example validation/data/wells2025/proposed. A unit is an assay.
  cd4_treg   written by validate_cd4_treg.py, for example
             validation/data/wells2025/cd4_treg/v0_2_1. A unit is a layer and
             a run of the comparison, such as layer_a/sex_age_satterthwaite.

Each folder is checked to be in the layout of the dataset asked for; a folder
in neither layout or in both, and two folders in different layouts, are
refused.

What it reports:
  1. Gates against R. Each run's own gate table holds the gates the validation
     script applied to it. They are lined up by their key (assay, quantity and
     coefficient for a dataset; layer, run and quantity for cd4_treg): which
     pass in A and fail in B, and the reverse.
  2. Differences between the two runs, column by column. For a dataset: in the
     voom weights, coefficients, unscaled standard deviations, sigma, variance
     components, theta, degrees of freedom, posterior variance, moderated t, p
     and adjusted p. For cd4_treg: every quantity of the fit table, as
     "quantity[column]", every number of the gene table, the weights (in layer
     B's Satterthwaite run of their model) and the residuals (in the
     Satterthwaite run of the sex_age model of each layer).
  3. Genes whose fit status changes (success, boundary, failed; and low_df for
     cd4_treg).
  4. Genes that cross ALPHA in either direction. For a dataset, on the
     adjusted p. For cd4_treg, on the raw p, except in layer B's
     tissue_age_satterthwaite, which fits every gene that passes the filter,
     where it is the Benjamini-Hochberg adjusted p within each column, over
     the genes with a finite p.
  5. The empirical Bayes prior of each unit. A cd4_treg run made before the
     priors were written (0.2.0) has them "not recorded".
  6. Wall-clock time, each run's own, from the "seconds" of its run_info.json:
     for a dataset, preprocessing, model fitting and total, then the fitting
     time of each assay; for cd4_treg, each layer and their total. Not from
     the timing folder, where every run of a configuration has one label.

Usage:
  python validation/python/compare_runs.py --dataset wells2025 --a v0_1_2 --b baseline_check
  python validation/python/compare_runs.py --dataset wells2025 --a baseline_check --b proposed
  python validation/python/compare_runs.py --dataset perez2022 \\
      --a proposed/reml_weights --b two_start/reml_weights
  python validation/python/compare_runs.py --dataset cd4_treg --a v0_2_0 --b dev

  A and B are folder names under the dataset's folder, or paths. The dataset's
  folder is validation/data/<dataset>/, and for cd4_treg
  validation/data/wells2025/cd4_treg/. The report goes to
  <dataset folder>/comparisons/<A>_vs_<B>/ unless --out says otherwise:
    report.md                 the summary
    gates.csv                 every gate of either run, side by side
    differences.csv           one row per unit, file and column
    status_changes.csv        one row per gene whose status changes
    significance_changes.csv  one row per gene and column that crosses ALPHA
    priors.csv                s2_prior and df_prior per unit

  The tables of cd4_treg name the unit in a column "unit" where those of a
  dataset have "assay". Its significance_changes.csv has the same columns in
  every unit: tested_on says which p-value decided, and adj_p_a and adj_p_b
  are empty where the raw one did.

Exit status: 0 when the report was written, 2 when a folder or the dataset was
not found, a folder is not in the dataset's layout, or no unit could be
compared. The status says nothing about whether the runs agree; the report does.

What it does not do: recompute any gate; compare the R reference files with
anything; judge whether a difference matters.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPT_DIR.parent / "data"

ALPHA_DEFAULT = 0.05

# Per-gene files of one assay: (suffix after "<assay>_py_", description).
GENE_FILES = ["lmer", "satterthwaite", "ebayes"]
WEIGHTS_FILE = "voom_weights"
STATUS_FILE = "fit_status"

# Columns that hold one value per assay, repeated on every row.
SCALAR_COLUMNS = ("s2_prior", "df_prior")

# A difference larger than this, relative to the larger of the two values, is
# counted as more than rounding. Differences at or below it are still counted
# and reported, separately.
ROUNDING_REL_TOL = 1e-9

GATE_KEY = ["assay", "quantity", "coefficient"]
GATE_METRICS = ["n_compared", "correlation", "frac_exceed", "rmse", "max_abs_pct_diff"]

DATASET_STATUSES = ("success", "boundary", "failed")

# The cd4_treg comparison: its folder under the data root, and its files.
CD4_TREG = "cd4_treg"
CD4_TREG_FOLDER = Path("wells2025") / CD4_TREG
CD4_TREG_STATUSES = ("success", "boundary", "failed", "low_df")
CD4_TREG_GATE_KEY = ["layer", "run", "quantity"]
CD4_TREG_GATE_METRICS = [
    "n_values",
    "pearson_r",
    "n_past_tolerance",
    "max_abs_diff",
    "max_rel_diff",
]
CD4_TREG_QUANTITIES = [
    "estimate",
    "stdev_unscaled",
    "df_residual",
    "df_total",
    "t",
    "p_value",
    "lods",
]
# The unit that fits every gene that passes the filter: its genes cross on the
# Benjamini-Hochberg adjusted p. In every other unit, which fits the 500 genes
# of the subset, they cross on the raw p.
CD4_TREG_ALL_GENES_UNIT = "layer_b/tissue_age_satterthwaite"
CD4_TREG_FIT = re.compile(r"^cd4_treg_py_fit_(layer_[a-z0-9]+)_(.+)\.csv$")
CD4_TREG_MATRIX = re.compile(r"^cd4_treg_py_(weights|residuals)_(layer_[a-z0-9]+)_(.+)\.csv$")
CD4_TREG_PRIORS = "cd4_treg_py_priors.csv"
CD4_TREG_METRICS = "cd4_treg_py_metrics.csv"
SIGNIFICANCE_COLUMNS_CD4_TREG = [
    "unit", "column", "gene", "change", "tested_on",
    "p_a", "p_b", "adj_p_a", "adj_p_b", "t_a", "t_b",
]  # fmt: skip


class CompareError(Exception):
    """A problem that stops the comparison, with a message for the user."""


# =============================================================================
# Reading a run
# =============================================================================


def resolve_run(dataset_dir, name):
    """A run folder, given as a name under the dataset folder or as a path."""
    candidate = Path(name)
    if not candidate.is_absolute():
        under_dataset = dataset_dir / name
        candidate = under_dataset if under_dataset.is_dir() else candidate
    if not candidate.is_dir():
        raise CompareError(f"Run folder not found: {name} (looked in {dataset_dir} and as a path)")
    return candidate.resolve()


def assays_of(run_dir):
    """Assay names with an eBayes output in this run, sorted."""
    return sorted(p.name[: -len("_py_ebayes.csv")] for p in run_dir.glob("*_py_ebayes.csv"))


def read_gene_table(run_dir, assay, kind):
    """One per-gene output file, indexed by gene. None if the file is absent."""
    path = run_dir / f"{assay}_py_{kind}.csv"
    return read_gene_file(path)


def read_gene_file(path):
    """A file with a 'gene' column, indexed by it. None if the file is absent."""
    if not path.exists():
        return None
    table = pd.read_csv(path)
    if "gene" not in table.columns:
        raise CompareError(f"{path} has no 'gene' column")
    if table["gene"].duplicated().any():
        raise CompareError(f"{path} lists a gene more than once")
    return table.set_index("gene")


def add_theta(lmer):
    """theta = sqrt(variance component / residual variance), as the gates use it."""
    if lmer is None or "varComp_resid" not in lmer.columns:
        return lmer
    lmer = lmer.copy()
    resid = lmer["varComp_resid"].to_numpy(dtype=float)
    for column in list(lmer.columns):
        if column.startswith("varComp_") and column != "varComp_resid":
            with np.errstate(divide="ignore", invalid="ignore"):
                theta = np.sqrt(lmer[column].to_numpy(dtype=float) / resid)
            lmer["theta_" + column[len("varComp_") :]] = theta
    return lmer


def read_run_info(run_dir):
    path = run_dir / "run_info.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        print(f"WARNING: could not read {path}: {error}")
        return {}


# =============================================================================
# Layouts
# =============================================================================


def layout_of(run_dir):
    """The layout of a run folder: "dataset" or "cd4_treg". Raises for neither or both."""
    dataset = any(run_dir.glob("*_py_ebayes.csv"))
    cd4_treg = (run_dir / CD4_TREG_METRICS).exists() or any(
        CD4_TREG_FIT.match(p.name) for p in run_dir.glob("cd4_treg_py_fit_*.csv")
    )
    if dataset and cd4_treg:
        raise CompareError(
            f"{run_dir} holds files of both layouts, a dataset run's (<assay>_py_ebayes.csv) "
            f"and a cd4_treg run's ({CD4_TREG_METRICS}, cd4_treg_py_fit_<layer>_<run>.csv)"
        )
    if not (dataset or cd4_treg):
        raise CompareError(
            f"{run_dir} is a run folder of neither layout: it has no <assay>_py_ebayes.csv "
            f"and no {CD4_TREG_METRICS} or cd4_treg_py_fit_<layer>_<run>.csv"
        )
    return "dataset" if dataset else CD4_TREG


def dataset_folder(data_root, dataset):
    """The folder of a dataset, and the layout its runs are in."""
    if dataset == CD4_TREG:
        return Path(data_root) / CD4_TREG_FOLDER, CD4_TREG
    return Path(data_root) / dataset, "dataset"


def bh_adjust(p):
    """Benjamini-Hochberg over the finite values of p; NaN where p is not finite."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    finite = np.isfinite(p)
    values = p[finite]
    m = values.size
    if m == 0:
        return out
    order = np.argsort(values, kind="stable")
    ranked = values[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(m)
    result[order] = np.minimum(adjusted, 1.0)
    out[finite] = result
    return out


class DatasetRun:
    """A run of validate_wells2025.py or validate_perez2022.py. A unit is an assay."""

    layout = "dataset"
    unit_word = "assay"
    statuses = DATASET_STATUSES
    gate_key = GATE_KEY
    gate_metrics = GATE_METRICS
    gate_show = ("correlation", "frac_exceed")
    table_kinds = GENE_FILES
    matrix_kinds = (WEIGHTS_FILE,)

    def __init__(self, run_dir, dataset, dataset_dir):
        self.dir = run_dir
        self.dataset = dataset
        self.dataset_dir = dataset_dir
        self.info = read_run_info(run_dir)

    def units(self):
        return assays_of(self.dir)

    def kinds(self, unit):
        return [*GENE_FILES, WEIGHTS_FILE, STATUS_FILE]

    def optional(self, kind):
        return False

    def file_name(self, unit, kind):
        return f"{unit}_py_{kind}.csv"

    def read(self, unit, kind):
        table = read_gene_table(self.dir, unit, kind)
        return add_theta(table) if kind == "lmer" else table

    @staticmethod
    def status_table(tables):
        return tables.get(STATUS_FILE)

    def significance(self, unit, tables, alpha):
        if "ebayes" not in tables:
            return None
        return significance_changes(unit, *tables["ebayes"], alpha)

    def priors(self):
        # The prior of an assay is in its eBayes table, read with the unit.
        return None

    def gates_file(self):
        return f"{self.dataset}_validation_metrics.csv"

    def gates(self):
        return read_gates(self.dir, self.dataset)

    def timings(self):
        return dataset_seconds(self.info)


class Cd4TregRun:
    """
    A run of validate_cd4_treg.py. A unit is a layer and a run of the comparison.

    The fit table is long, a row per gene and test column; it is read wide, a
    column per quantity and test column, named "quantity[column]". The weights
    of a model belong to the Satterthwaite run of that model in their layer,
    and the residuals likewise, so that each matrix is compared once.
    """

    layout = CD4_TREG
    unit_word = "unit"
    statuses = CD4_TREG_STATUSES
    gate_key = CD4_TREG_GATE_KEY
    gate_metrics = CD4_TREG_GATE_METRICS
    gate_show = ("pearson_r", "n_past_tolerance")
    table_kinds = ("fit", "gene")

    def __init__(self, run_dir, dataset, dataset_dir):
        self.dir = run_dir
        self.dataset = dataset
        self.dataset_dir = dataset_dir
        self.info = read_run_info(run_dir)
        self._units = {}
        for path in sorted(run_dir.glob("cd4_treg_py_fit_*.csv")):
            match = CD4_TREG_FIT.match(path.name)
            if match:
                self._units[f"{match.group(1)}/{match.group(2)}"] = (match.group(1), match.group(2))
        self._matrices = {}
        for path in sorted(run_dir.glob("cd4_treg_py_*.csv")):
            match = CD4_TREG_MATRIX.match(path.name)
            if match:
                what, layer, model = match.groups()
                unit = f"{layer}/{model}_satterthwaite"
                self._matrices.setdefault(unit, {})[f"{what}_{model}"] = path.name

    def units(self):
        return sorted(self._units)

    def matrix_kinds_of(self, unit):
        return list(self._matrices.get(unit, {}))

    def kinds(self, unit):
        return ["fit", "gene", *self.matrix_kinds_of(unit)]

    def optional(self, kind):
        return kind not in self.table_kinds

    def file_name(self, unit, kind):
        layer, _, run = unit.partition("/")
        if kind in ("fit", "gene"):
            return f"cd4_treg_py_{kind}_{layer}_{run}.csv"
        what, _, model = kind.partition("_")
        return f"cd4_treg_py_{what}_{layer}_{model}.csv"

    def read(self, unit, kind):
        path = self.dir / self.file_name(unit, kind)
        if kind == "fit":
            return read_cd4_treg_fit(path)
        table = read_gene_file(path)
        if table is not None and kind == "gene":
            table = table.drop(columns=["run"], errors="ignore")
        return table

    @staticmethod
    def status_table(tables):
        pair = tables.get("gene")
        if pair is None or any("status" not in t.columns for t in pair):
            return None
        return pair

    def significance(self, unit, tables, alpha):
        if "fit" not in tables:
            return None
        return significance_changes_cd4_treg(unit, *tables["fit"], alpha)

    def priors(self):
        path = self.dir / CD4_TREG_PRIORS
        if not path.exists():
            return None
        table = pd.read_csv(path, dtype={"layer": str, "run": str})
        missing = [c for c in ("layer", "run", *SCALAR_COLUMNS) if c not in table.columns]
        if missing:
            raise CompareError(f"{path} lacks the columns {missing}")
        units = table["layer"] + "/" + table["run"]
        if units.duplicated().any():
            raise CompareError(f"{path} has more than one row for a run")
        return table.assign(unit=units).set_index("unit")

    def gates_file(self):
        return CD4_TREG_METRICS

    def gates(self):
        path = self.dir / CD4_TREG_METRICS
        if not path.exists():
            return None
        table = pd.read_csv(path, keep_default_na=False, na_values=[""])
        missing = [c for c in [*CD4_TREG_GATE_KEY, "passed"] if c not in table.columns]
        if missing:
            raise CompareError(f"{path} lacks the columns {missing}")
        table["passed"] = table["passed"].astype(str).str.strip().str.lower() == "true"
        table["gated"] = True
        if table.duplicated(CD4_TREG_GATE_KEY).any():
            raise CompareError(f"{path} has more than one row for a gate")
        return table

    def timings(self):
        return cd4_treg_seconds(self.info)


def read_cd4_treg_fit(path):
    """A long fit table of cd4_treg, read wide: a column per quantity and test column."""
    if not path.exists():
        return None
    table = pd.read_csv(path, dtype={"gene": str, "column": str})
    missing = [c for c in ("gene", "column", *CD4_TREG_QUANTITIES) if c not in table.columns]
    if missing:
        raise CompareError(f"{path} lacks the columns {missing}")
    if table.duplicated(["gene", "column"]).any():
        raise CompareError(f"{path} has more than one row for a gene and column")
    columns = list(dict.fromkeys(table["column"]))
    genes = list(dict.fromkeys(table["gene"]))
    parts = []
    for quantity in CD4_TREG_QUANTITIES:
        wide = table.pivot(index="gene", columns="column", values=quantity)
        wide = wide.reindex(index=genes, columns=columns).astype(float)
        wide.columns = [f"{quantity}[{c}]" for c in columns]
        parts.append(wide)
    out = pd.concat(parts, axis=1)
    out.index.name = "gene"
    out.attrs["test_columns"] = columns
    return out


def read_run(run_dir, dataset, dataset_dir, expected):
    """The reader of a run folder, checked to be in the layout of the dataset."""
    found = layout_of(run_dir)
    if found != expected:
        raise CompareError(
            f"{run_dir} is a run folder of the {found} layout, not the {expected} layout "
            f"that the dataset {dataset} is in"
        )
    reader = Cd4TregRun if expected == CD4_TREG else DatasetRun
    return reader(run_dir, dataset, dataset_dir)


# =============================================================================
# Comparing values
# =============================================================================


def compare_values(a, b, labels=None):
    """
    Compare two arrays of the same shape, element by element.

    Two values are the same when they are equal, or both NaN, or both the same
    infinity. A value that is finite in one array only is counted separately
    and takes no part in the differences.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    finite_a, finite_b = np.isfinite(a), np.isfinite(b)
    both = finite_a & finite_b
    one_only = finite_a ^ finite_b
    neither_same = (~finite_a & ~finite_b) & ((np.isnan(a) & np.isnan(b)) | (a == b))

    diff = np.abs(a[both] - b[both])
    scale = np.maximum(np.abs(a[both]), np.abs(b[both]))
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(scale > 0, diff / scale, 0.0)

    out = {
        "n": int(a.size),
        "n_finite_in_both": int(both.sum()),
        "n_finite_in_one_only": int(one_only.sum()),
        "n_changed": int((diff > 0).sum()),
        "n_changed_beyond_rounding": int((relative > ROUNDING_REL_TOL).sum()),
        "max_abs_diff": float(diff.max()) if diff.size else 0.0,
        "max_rel_diff": float(relative.max()) if diff.size else 0.0,
        "at": "",
    }
    out["n_not_same"] = (
        out["n_changed"]
        + out["n_finite_in_one_only"]
        + int((~finite_a & ~finite_b & ~neither_same).sum())
    )
    if labels is not None and diff.size and out["n_changed"]:
        out["at"] = str(np.asarray(labels, dtype=object)[both][int(np.argmax(diff))])
    return out


def compare_tables(assay, kind, table_a, table_b):
    """Rows for differences.csv: one per numeric column the two tables share."""
    rows = []
    shared_genes = table_a.index.intersection(table_b.index)
    only_a = len(table_a.index.difference(table_b.index))
    only_b = len(table_b.index.difference(table_a.index))
    a = table_a.loc[shared_genes]
    b = table_b.loc[shared_genes]
    for column in a.columns:
        if column not in b.columns or column in SCALAR_COLUMNS:
            continue
        if not (
            pd.api.types.is_numeric_dtype(a[column]) and pd.api.types.is_numeric_dtype(b[column])
        ):
            continue
        result = compare_values(a[column], b[column], labels=shared_genes)
        rows.append(
            {
                "assay": assay,
                "file": kind,
                "column": column,
                "genes_compared": len(shared_genes),
                "genes_only_in_a": only_a,
                "genes_only_in_b": only_b,
                **result,
            }
        )
    for column in sorted(set(a.columns) ^ set(b.columns)):
        rows.append(
            {
                "assay": assay,
                "file": kind,
                "column": column,
                "genes_compared": 0,
                "genes_only_in_a": only_a,
                "genes_only_in_b": only_b,
                "at": "column in one run only",
            }
        )
    return rows


def compare_weights(assay, table_a, table_b, file=WEIGHTS_FILE):
    """One row for a gene-by-sample matrix: the weights, or the residuals."""
    genes = table_a.index.intersection(table_b.index)
    samples = [c for c in table_a.columns if c in set(table_b.columns)]
    a = table_a.loc[genes, samples].to_numpy(dtype=float)
    b = table_b.loc[genes, samples].to_numpy(dtype=float)
    labels = np.repeat(np.asarray(genes, dtype=object), len(samples))
    result = compare_values(a, b, labels=labels)
    with np.errstate(invalid="ignore"):
        differs = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    return {
        "assay": assay,
        "file": file,
        "column": f"(matrix, {len(samples)} samples)",
        "genes_compared": len(genes),
        "genes_only_in_a": len(table_a.index.difference(table_b.index)),
        "genes_only_in_b": len(table_b.index.difference(table_a.index)),
        "genes_with_a_change": int(differs.any(axis=1).sum()) if a.size else 0,
        **result,
    }


def status_changes(assay, status_a, status_b, statuses=DATASET_STATUSES):
    """Rows for status_changes.csv, and the counts of each status in each run."""
    genes = status_a.index.intersection(status_b.index)
    a = status_a.loc[genes]
    b = status_b.loc[genes]
    changed = a["status"].astype(str).to_numpy() != b["status"].astype(str).to_numpy()
    rows = []
    for gene in genes[changed]:
        row = {
            "assay": assay,
            "gene": gene,
            "status_a": a.at[gene, "status"],
            "status_b": b.at[gene, "status"],
        }
        for column in ("boundary_components", "message"):
            for side, table in (("a", a), ("b", b)):
                value = table.at[gene, column] if column in table.columns else ""
                row[f"{column}_{side}"] = "" if pd.isna(value) else value
        rows.append(row)
    counts = {
        "assay": assay,
        "genes": len(genes),
        **{f"{s}_a": int((a["status"] == s).sum()) for s in statuses},
        **{f"{s}_b": int((b["status"] == s).sum()) for s in statuses},
        "changed": int(changed.sum()),
    }
    return rows, counts


def is_intercept(coefficient):
    return "intercept" in coefficient.lower()


def significance_changes(assay, ebayes_a, ebayes_b, alpha):
    """Genes that cross alpha, per coefficient. A NaN adjusted p is not significant."""
    rows, counts = [], []
    genes = ebayes_a.index.intersection(ebayes_b.index)
    for column in ebayes_a.columns:
        if not column.startswith("adj_p_") or column not in ebayes_b.columns:
            continue
        coefficient = column[len("adj_p_") :]
        p_a = ebayes_a.loc[genes, column].to_numpy(dtype=float)
        p_b = ebayes_b.loc[genes, column].to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            sig_a, sig_b = p_a < alpha, p_b < alpha
        gained, lost = ~sig_a & sig_b, sig_a & ~sig_b
        counts.append(
            {
                "assay": assay,
                "coefficient": coefficient,
                "significant_a": int(sig_a.sum()),
                "significant_b": int(sig_b.sum()),
                "gained_in_b": int(gained.sum()),
                "lost_in_b": int(lost.sum()),
            }
        )
        t_column = f"t_{coefficient}"
        for index in np.flatnonzero(gained | lost):
            gene = genes[index]
            rows.append(
                {
                    "assay": assay,
                    "coefficient": coefficient,
                    "gene": gene,
                    "change": "gained_in_b" if gained[index] else "lost_in_b",
                    "adj_p_a": p_a[index],
                    "adj_p_b": p_b[index],
                    "t_a": ebayes_a.at[gene, t_column] if t_column in ebayes_a.columns else np.nan,
                    "t_b": ebayes_b.at[gene, t_column] if t_column in ebayes_b.columns else np.nan,
                }
            )
    return rows, counts


def significance_changes_cd4_treg(unit, fit_a, fit_b, alpha):
    """
    Genes that cross alpha, per test column of a cd4_treg unit.

    In the unit that fits every gene the adjusted p decides, Benjamini-Hochberg
    within the column over the genes of that run with a finite p; elsewhere the
    raw p. A NaN p is not significant. Every row has the same columns.
    """
    adjusted = unit == CD4_TREG_ALL_GENES_UNIT
    rows, counts = [], []
    columns_b = set(fit_b.attrs.get("test_columns", []))
    for column in fit_a.attrs.get("test_columns", []):
        if column not in columns_b:
            continue
        p_name, t_name = f"p_value[{column}]", f"t[{column}]"
        raw_a, raw_b = fit_a[p_name], fit_b[p_name]
        adj_a = pd.Series(bh_adjust(raw_a.to_numpy()), index=raw_a.index)
        adj_b = pd.Series(bh_adjust(raw_b.to_numpy()), index=raw_b.index)
        genes = fit_a.index.intersection(fit_b.index)
        p_a = raw_a.loc[genes].to_numpy(dtype=float)
        p_b = raw_b.loc[genes].to_numpy(dtype=float)
        q_a = adj_a.loc[genes].to_numpy(dtype=float)
        q_b = adj_b.loc[genes].to_numpy(dtype=float)
        decide_a, decide_b = (q_a, q_b) if adjusted else (p_a, p_b)
        with np.errstate(invalid="ignore"):
            sig_a, sig_b = decide_a < alpha, decide_b < alpha
        gained, lost = ~sig_a & sig_b, sig_a & ~sig_b
        tested_on = "adj_p" if adjusted else "p"
        counts.append(
            {
                "assay": unit,
                "column": column,
                "tested_on": tested_on,
                "significant_a": int(sig_a.sum()),
                "significant_b": int(sig_b.sum()),
                "gained_in_b": int(gained.sum()),
                "lost_in_b": int(lost.sum()),
            }
        )
        for index in np.flatnonzero(gained | lost):
            gene = genes[index]
            rows.append(
                {
                    "unit": unit,
                    "column": column,
                    "gene": gene,
                    "change": "gained_in_b" if gained[index] else "lost_in_b",
                    "tested_on": tested_on,
                    "p_a": p_a[index],
                    "p_b": p_b[index],
                    "adj_p_a": q_a[index] if adjusted else np.nan,
                    "adj_p_b": q_b[index] if adjusted else np.nan,
                    "t_a": fit_a.at[gene, t_name],
                    "t_b": fit_b.at[gene, t_name],
                }
            )
    return rows, counts


def prior_of(ebayes):
    """The two prior values of an assay. NaN if the column is absent or empty."""
    out = {}
    for column in SCALAR_COLUMNS:
        if column in ebayes.columns and len(ebayes):
            values = ebayes[column].dropna().unique()
            out[column] = float(values[0]) if len(values) else np.nan
            out[f"{column}_constant"] = len(values) <= 1
        else:
            out[column] = np.nan
            out[f"{column}_constant"] = True
    return out


def prior_row(unit, prior_a, prior_b):
    return {
        "assay": unit,
        "s2_prior_a": prior_a["s2_prior"],
        "s2_prior_b": prior_b["s2_prior"],
        "df_prior_a": prior_a["df_prior"],
        "df_prior_b": prior_b["df_prior"],
        "same": bool(
            compare_values(
                [prior_a["s2_prior"], prior_a["df_prior"]],
                [prior_b["s2_prior"], prior_b["df_prior"]],
            )["n_not_same"]
            == 0
        ),
    }


def cd4_treg_prior(priors, unit):
    """The prior of a cd4_treg unit; NaN where the run did not record it."""
    if priors is None or unit not in priors.index:
        return {"s2_prior": np.nan, "df_prior": np.nan}
    return {c: float(priors.at[unit, c]) for c in SCALAR_COLUMNS}


# =============================================================================
# Gates against R
# =============================================================================


def read_gates(run_dir, dataset):
    """A run's own gate table, or None if it has none (a run not compared with R)."""
    path = run_dir / f"{dataset}_validation_metrics.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path, keep_default_na=False, na_values=[""])
    missing = [c for c in [*GATE_KEY, "passed"] if c not in table.columns]
    if missing:
        raise CompareError(f"{path} lacks the columns {missing}")
    table["coefficient"] = table["coefficient"].fillna("")
    table["passed"] = table["passed"].astype(str).str.strip().str.lower() == "true"
    # A run made before an assay could be reported has no such column: every
    # comparison in it was gated.
    if "gated" in table.columns:
        table["gated"] = table["gated"].astype(str).str.strip().str.lower() != "false"
    else:
        table["gated"] = True
    if table.duplicated(GATE_KEY).any():
        raise CompareError(f"{path} has more than one row for a gate")
    return table


def compare_gates(gates_a, gates_b, key=GATE_KEY, metrics=GATE_METRICS):
    """
    Every gate of either run, side by side.

    A comparison that either run reports without gating it (its "gated" is
    False there) is marked "reported": it is listed, and it is left out of the
    counts and of the changes of state, since a run does not pass or fail on it.
    """
    columns = [*key, "passed", "gated", *[m for m in metrics if m in gates_a.columns]]
    columns_b = [*key, "passed", "gated", *[m for m in metrics if m in gates_b.columns]]
    merged = gates_a[columns].merge(
        gates_b[columns_b], on=key, how="outer", suffixes=("_a", "_b"), indicator=True
    )
    merged["in"] = merged.pop("_merge").map(
        {"both": "both", "left_only": "a only", "right_only": "b only"}
    )
    both = merged["in"] == "both"
    merged["reported"] = merged["gated_a"].eq(False) | merged["gated_b"].eq(False)
    gated = ~merged["reported"]
    merged["change"] = ""
    passed_a = merged["passed_a"].eq(True)
    passed_b = merged["passed_b"].eq(True)
    merged.loc[both & gated & passed_a & ~passed_b, "change"] = "pass to fail"
    merged.loc[both & gated & ~passed_a & passed_b, "change"] = "fail to pass"
    return merged.sort_values(key).reset_index(drop=True)


# =============================================================================
# Timing
# =============================================================================


DATASET_TIME_ROWS = ("preprocessing", "model_fitting", "total")
ASSAY_TIME_PREFIX = "fitting: "


def as_seconds(value):
    """A number of seconds, or None: text, a boolean, a negative or a non-finite value is not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if np.isfinite(value) and value >= 0 else None


def _recorded_seconds(info):
    """The "seconds" table of a run_info.json, or None when the run did not record one."""
    if not isinstance(info, dict):
        return None
    seconds = info.get("seconds")
    return seconds if isinstance(seconds, dict) else None


def dataset_seconds(info):
    """
    A dataset run's own times, by row of the report, or None if not recorded.

    preprocessing, model_fitting and total from "seconds"; then the fitting
    time of each assay from "per_assay_fitting_seconds", as "fitting: <assay>".
    A value that is not a number of seconds is None.
    """
    seconds = _recorded_seconds(info)
    if seconds is None:
        return None
    rows = {name: as_seconds(seconds.get(name)) for name in DATASET_TIME_ROWS}
    per_assay = info.get("per_assay_fitting_seconds")
    if isinstance(per_assay, dict):
        for assay, value in per_assay.items():
            rows[f"{ASSAY_TIME_PREFIX}{assay}"] = as_seconds(value)
    return rows


def cd4_treg_seconds(info):
    """
    A cd4_treg run's own times, by row of the report, or None if not recorded.

    Each layer run, from "seconds", and their total: the sum of the layers
    with a number of seconds, None if none has one.
    """
    seconds = _recorded_seconds(info)
    if seconds is None:
        return None
    rows = {str(layer): as_seconds(value) for layer, value in seconds.items()}
    known = [value for value in rows.values() if value is not None]
    rows["total"] = float(sum(known)) if known else None
    return rows


def time_rows(times_a, times_b, layout):
    """The rows of the time table, in the order of the report, for either run."""
    names = set(times_a or {}) | set(times_b or {})
    if layout == CD4_TREG:
        return sorted(names - {"total"}) + (["total"] if "total" in names else [])
    fixed = [name for name in DATASET_TIME_ROWS if name in names]
    assays = sorted(name for name in names if name.startswith(ASSAY_TIME_PREFIX))
    others = sorted(names - set(fixed) - set(assays))
    return fixed + others + assays


def time_table(times_a, times_b, layout):
    """A's seconds, B's, and B's over A's, a row per time; NaN where there is none."""
    rows = []
    for name in time_rows(times_a, times_b, layout):
        a = (times_a or {}).get(name)
        b = (times_b or {}).get(name)
        ratio = b / a if a is not None and b is not None and a > 0 else None
        rows.append(
            {
                "": name,
                "A (sec)": np.nan if a is None else a,
                "B (sec)": np.nan if b is None else b,
                "B over A": np.nan if ratio is None else ratio,
            }
        )
    return pd.DataFrame(rows, columns=["", "A (sec)", "B (sec)", "B over A"])


# =============================================================================
# The report
# =============================================================================


def markdown_table(frame):
    if frame.empty:
        return "_None._\n"
    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |"]
    lines.append("|" + "---|" * len(frame.columns))
    for row in frame.itertuples(index=False):
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append("" if np.isnan(value) else f"{value:.6g}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def describe_run(side, run_dir, info, n_assays, unit_word="assay"):
    settings = ""
    if info:
        settings = (
            f"configuration `{info.get('config', '?')}` "
            f"(restart={info.get('restart', '?')}, boundary_check={info.get('boundary_check', '?')}), "
            f"weights by {info.get('weights_estimator', '?')}, "
            f"dreampy {info.get('dreampy_version', '?')}, run {info.get('timestamp', '?')}"
        )
    else:
        settings = "no run_info.json: settings and time not recorded"
    return f"- **{side}:** `{run_dir}`. {n_assays} {unit_word}s. {settings}.\n"


def _unit_frame(frame, layout):
    """A table as it is shown: its "assay" column is "unit" for cd4_treg."""
    if layout == CD4_TREG and "assay" in frame.columns:
        return frame.rename(columns={"assay": "unit"})
    return frame


def build_report(context):
    c = context
    layout = c.get("layout", "dataset")
    word = c.get("unit_word", "assay")
    Word = word.capitalize()
    lines = [f"# {c['dataset']}: {c['name_a']} against {c['name_b']}\n"]
    lines.append(
        "Written by `validation/python/compare_runs.py`. A is the first run, B the second.\n"
    )
    lines.append(describe_run("A", c["dir_a"], c["info_a"], len(c["assays_a"]), word))
    lines.append(describe_run("B", c["dir_b"], c["info_b"], len(c["assays_b"]), word))
    if c["only_a"] or c["only_b"]:
        lines.append(
            f"- {Word}s in A only: {c['only_a'] or 'none'}. In B only: {c['only_b'] or 'none'}. "
            "They are not compared.\n"
        )
    if c["missing_files"]:
        lines.append(
            "- Files absent from one run, and so not compared: "
            + "; ".join(c["missing_files"])
            + ".\n"
        )

    # ---- headline
    diffs = c["differences"]
    compared = diffs[diffs["genes_compared"] > 0] if not diffs.empty else diffs
    n_not_same = int(compared["n_not_same"].sum()) if not compared.empty else 0
    n_beyond = (
        int((compared["n_changed_beyond_rounding"] + compared["n_finite_in_one_only"]).sum())
        if not compared.empty
        else 0
    )
    lines.append("\n## Summary\n")
    summary = []
    summary.append(
        (
            "Every compared value identical",
            "yes" if n_not_same == 0 and not compared.empty else "no",
        )
    )
    summary.append(("Values that differ at all", n_not_same))
    summary.append(
        (
            f"Values that differ by more than {ROUNDING_REL_TOL:g} of their size, or are finite in one run only",
            n_beyond,
        )
    )
    summary.append(("Genes whose status changes", len(c["status_rows"])))
    if layout == CD4_TREG:
        summary.append(("Gene and column pairs that cross the threshold", len(c["sig_rows"])))
    else:
        summary.append(("Gene and coefficient pairs that cross the threshold", len(c["sig_rows"])))
    if c["gates"] is not None:
        gates = c["gates"]
        gated = ~gates["reported"]
        summary.append(("Gates in both runs", int(((gates["in"] == "both") & gated).sum())))
        summary.append(
            ("Gates that pass in A and fail in B", int((gates["change"] == "pass to fail").sum()))
        )
        summary.append(
            ("Gates that fail in A and pass in B", int((gates["change"] == "fail to pass").sum()))
        )
    else:
        summary.append(("Gates against R", c["gates_note"]))
    lines.append(markdown_table(pd.DataFrame(summary, columns=["", "A against B"])))

    # ---- gates
    lines.append("\n## 1. Gates against R\n")
    if c["gates"] is None:
        lines.append(c["gates_note"] + "\n")
    else:
        gates = c["gates"]
        gate_key = c.get("gate_key", GATE_KEY)
        gated = ~gates["reported"]
        per_run = pd.DataFrame(
            [
                {
                    "run": side.upper(),
                    "gates": int((gates[f"passed_{side}"].notna() & gated).sum()),
                    "passed": int((gates[f"passed_{side}"].eq(True) & gated).sum()),
                    "failed": int((gates[f"passed_{side}"].eq(False) & gated).sum()),
                }
                for side in ("a", "b")
            ]
        )
        lines.append(markdown_table(per_run))
        reported = gates[gates["reported"]]
        if not reported.empty:
            first = gate_key[0]
            assays = ", ".join(sorted(reported[first].astype(str).unique()))
            outside = {
                side.upper(): int(reported[f"passed_{side}"].eq(False).sum()) for side in ("a", "b")
            }
            lines.append(
                f"\nReported, not gated, in at least one of the runs: {len(reported)} "
                f"comparisons, in {assays}. They are not counted above. Outside the gate "
                f"they would have: {outside['A']} in A, {outside['B']} in B. "
                f"`gates.csv` lists them, with `reported` true.\n"
            )
        changed = gates[gates["change"] != ""]
        lines.append("\nGates whose result changes:\n")
        show = [*gate_key, "change"] + [
            f"{m}_{s}"
            for m in c.get("gate_show", ("correlation", "frac_exceed"))
            for s in ("a", "b")
            if f"{m}_{s}" in gates.columns
        ]
        lines.append(markdown_table(changed[show]))
        one_side = gates[(gates["in"] != "both") & gated]
        if not one_side.empty:
            lines.append(f"\nGates in one run only: {len(one_side)}. `gates.csv` lists them.\n")

    # ---- differences
    lines.append("\n## 2. Differences between the runs\n")
    if compared.empty:
        lines.append("_Nothing was compared._\n")
    else:
        by_column = (
            compared.groupby(["file", "column"], sort=False)
            .agg(
                assays=("assay", "nunique"),
                values=("n", "sum"),
                differ=("n_not_same", "sum"),
                beyond_rounding=("n_changed_beyond_rounding", "sum"),
                finite_in_one_only=("n_finite_in_one_only", "sum"),
                max_abs_diff=("max_abs_diff", "max"),
                max_rel_diff=("max_rel_diff", "max"),
            )
            .reset_index()
        )
        if layout == CD4_TREG:
            by_column = by_column.rename(columns={"assays": "units"})
        lines.append(
            f"Summed over {word}s; the largest differences are the largest in any {word}.\n"
        )
        lines.append(markdown_table(by_column))
        lines.append(
            f"\n`differences.csv` has one row per {word} and column, with the gene at the largest difference.\n"
        )

    # ---- status
    lines.append("\n## 3. Fit status\n")
    if c["status_counts"]:
        counts = _unit_frame(pd.DataFrame(c["status_counts"]), layout)
        lines.append(markdown_table(counts))
        if c["status_rows"]:
            transitions = (
                pd.DataFrame(c["status_rows"])
                .groupby(["status_a", "status_b"])
                .size()
                .rename("genes")
                .reset_index()
            )
            lines.append(f"\nChanges, summed over {word}s:\n")
            lines.append(markdown_table(transitions))
    else:
        lines.append("_No fit status files in both runs._\n")

    # ---- significance
    if layout == CD4_TREG:
        lines.append(f"\n## 4. p below {c['alpha']}\n")
        lines.append(
            f"A gene crosses on its raw p, except in `{CD4_TREG_ALL_GENES_UNIT}`, which fits "
            "every gene that passes the filter, where it crosses on its Benjamini-Hochberg "
            "adjusted p within its column. `tested_on` says which.\n"
        )
        if c["sig_counts"]:
            counts = _unit_frame(pd.DataFrame(c["sig_counts"]), layout)
            tested = counts[~counts["column"].map(is_intercept)]
            lines.append("\nColumns other than the intercept:\n")
            lines.append(markdown_table(tested))
            lines.append(
                "\nThe intercept is in `significance_changes.csv` but not in this table.\n"
            )
        else:
            lines.append("_No p-value columns in both runs._\n")
    else:
        lines.append(f"\n## 4. Adjusted p below {c['alpha']}\n")
        if c["sig_counts"]:
            counts = pd.DataFrame(c["sig_counts"])
            tested = counts[~counts["coefficient"].map(is_intercept)]
            lines.append("Coefficients other than the intercept:\n")
            lines.append(markdown_table(tested))
            lines.append(
                "\nThe intercept is in `significance_changes.csv` but not in this table.\n"
            )
        else:
            lines.append("_No adjusted p columns in both runs._\n")

    # ---- priors
    lines.append("\n## 5. Empirical Bayes prior\n")
    if layout == CD4_TREG:
        absent = [side for side in ("A", "B") if not c["priors_recorded"][side]]
        if len(absent) == 2:
            lines.append(
                f"Not recorded in either run: neither has `{CD4_TREG_PRIORS}`, as runs made "
                "before 0.2.1 have not.\n\n"
            )
        elif absent:
            lines.append(
                f"Not recorded in {absent[0]}: that run has no `{CD4_TREG_PRIORS}`, as a run "
                "made before 0.2.1 has not.\n\n"
            )
    lines.append(markdown_table(_unit_frame(c["priors"], layout)))

    # ---- timing
    lines.append("\n## 6. Wall-clock time\n")
    times_a, times_b = c["timings_a"], c["timings_b"]
    if times_a is None and times_b is None:
        lines.append(
            "Not recorded in either run: neither has the `seconds` of its run in a "
            "`run_info.json`.\n"
        )
    else:
        for side, times in (("A", times_a), ("B", times_b)):
            if times is None:
                lines.append(
                    f"Not recorded in {side}: the run has no `seconds` in a `run_info.json`.\n"
                )
        lines.append(markdown_table(time_table(times_a, times_b, layout)))
        lines.append(
            "\nEach side is the run's own time, from the `seconds` of its `run_info.json`"
            + (", the layers it ran and their total" if layout == CD4_TREG else "")
            + ". One run on a side gives no measure of run-to-run variation. Runs are "
            "comparable only on the same machine with the same number of jobs.\n"
        )
    return "\n".join(lines)


# =============================================================================
# Main
# =============================================================================


def compare(dataset, name_a, name_b, out=None, alpha=ALPHA_DEFAULT, data_root=DATA_ROOT):
    dataset_dir, layout = dataset_folder(data_root, dataset)
    if not dataset_dir.is_dir():
        raise CompareError(f"Dataset folder not found: {dataset_dir}")
    if not 0 < alpha < 1:
        raise CompareError(f"--alpha must be between 0 and 1, got {alpha}")

    dir_a = resolve_run(dataset_dir, name_a)
    dir_b = resolve_run(dataset_dir, name_b)
    if dir_a == dir_b:
        raise CompareError("A and B are the same folder")
    run_a = read_run(dir_a, dataset, dataset_dir, layout)
    run_b = read_run(dir_b, dataset, dataset_dir, layout)
    reader = type(run_a)
    unit_word = reader.unit_word

    assays_a, assays_b = run_a.units(), run_b.units()
    shared = [a for a in assays_a if a in set(assays_b)]
    if not shared:
        if layout == CD4_TREG:
            raise CompareError(
                f"No unit has outputs in both runs ({len(assays_a)} in A, {len(assays_b)} in B). "
                "A cd4_treg run folder holds files named cd4_treg_py_fit_<layer>_<run>.csv."
            )
        raise CompareError(
            f"No assay has outputs in both runs ({len(assays_a)} in A, {len(assays_b)} in B). "
            "A run folder holds files named <assay>_py_ebayes.csv."
        )

    differences, status_rows, status_counts, sig_rows, sig_counts = [], [], [], [], []
    prior_rows, missing_files = [], []

    priors_a, priors_b = run_a.priors(), run_b.priors()
    if layout == CD4_TREG and (priors_a is None) != (priors_b is None):
        side = "A" if priors_a is None else "B"
        missing_files.append(f"{CD4_TREG_PRIORS} ({side})")

    for assay in shared:
        tables = {}
        kinds = list(dict.fromkeys([*run_a.kinds(assay), *run_b.kinds(assay)]))
        for kind in kinds:
            table_a = run_a.read(assay, kind)
            table_b = run_b.read(assay, kind)
            if table_a is None or table_b is None:
                if table_a is None and table_b is None and run_a.optional(kind):
                    continue
                side = "A" if table_a is None else "B"
                if table_a is None and table_b is None:
                    side = "A and B"
                missing_files.append(f"{run_a.file_name(assay, kind)} ({side})")
                continue
            tables[kind] = (table_a, table_b)

        for kind in reader.table_kinds:
            if kind in tables:
                differences.extend(compare_tables(assay, kind, *tables[kind]))
        for kind in kinds:
            if kind in tables and kind not in reader.table_kinds and kind != STATUS_FILE:
                differences.append(compare_weights(assay, *tables[kind], file=kind))
        status_pair = reader.status_table(tables)
        if status_pair is not None:
            rows, counts = status_changes(assay, *status_pair, statuses=reader.statuses)
            status_rows.extend(rows)
            status_counts.append(counts)
        found = run_a.significance(assay, tables, alpha)
        if found is not None:
            rows, counts = found
            sig_rows.extend(rows)
            sig_counts.extend(counts)
        if layout == CD4_TREG:
            prior_rows.append(
                prior_row(assay, cd4_treg_prior(priors_a, assay), cd4_treg_prior(priors_b, assay))
            )
        elif "ebayes" in tables:
            prior_a, prior_b = prior_of(tables["ebayes"][0]), prior_of(tables["ebayes"][1])
            prior_rows.append(prior_row(assay, prior_a, prior_b))

    difference_columns = [
        "assay", "file", "column", "genes_compared", "genes_only_in_a", "genes_only_in_b",
        "n", "n_finite_in_both", "n_finite_in_one_only", "n_changed",
        "n_changed_beyond_rounding", "n_not_same",
        "max_abs_diff", "max_rel_diff", "at", "genes_with_a_change",
    ]  # fmt: skip
    differences = pd.DataFrame(differences).reindex(columns=difference_columns)
    for column in (
        "n", "n_finite_in_both", "n_finite_in_one_only",
        "n_changed", "n_changed_beyond_rounding", "n_not_same",
    ):  # fmt: skip
        differences[column] = differences[column].fillna(0).astype(int)

    gates_a, gates_b = run_a.gates(), run_b.gates()
    if gates_a is not None and gates_b is not None:
        gates = compare_gates(gates_a, gates_b, key=reader.gate_key, metrics=reader.gate_metrics)
        gates_note = ""
    else:
        absent = [s for s, g in (("A", gates_a), ("B", gates_b)) if g is None]
        who = "neither run has a" if len(absent) == 2 else f"{absent[0]} has no"
        gates = None
        if layout == CD4_TREG:
            gates_note = f"Not compared: {who} {run_a.gates_file()}."
        else:
            gates_note = (
                f"Not compared: {who} {dataset}_validation_metrics.csv. "
                "A run with weights fitted by REML is not compared with R and writes none."
            )

    info_a, info_b = run_a.info, run_b.info
    context = {
        "dataset": dataset,
        "layout": layout,
        "unit_word": unit_word,
        "gate_key": reader.gate_key,
        "gate_show": reader.gate_show,
        "name_a": name_a,
        "name_b": name_b,
        "dir_a": dir_a,
        "dir_b": dir_b,
        "info_a": info_a,
        "info_b": info_b,
        "assays_a": assays_a,
        "assays_b": assays_b,
        "only_a": [a for a in assays_a if a not in set(assays_b)],
        "only_b": [a for a in assays_b if a not in set(assays_a)],
        "missing_files": missing_files,
        "differences": differences,
        "status_rows": status_rows,
        "status_counts": status_counts,
        "sig_rows": sig_rows,
        "sig_counts": sig_counts,
        "priors": pd.DataFrame(prior_rows),
        "priors_recorded": {"A": priors_a is not None, "B": priors_b is not None},
        "gates": gates,
        "gates_note": gates_note,
        "alpha": alpha,
        "timings_a": run_a.timings(),
        "timings_b": run_b.timings(),
    }

    if out is None:
        safe = lambda name: re.sub(r"[^A-Za-z0-9_.-]+", "__", str(name).strip("/\\"))  # noqa: E731
        out = dataset_dir / "comparisons" / f"{safe(name_a)}_vs_{safe(name_b)}"
    out = Path(out)
    for run_dir in (dir_a, dir_b):
        if out.resolve() == run_dir or run_dir in out.resolve().parents:
            raise CompareError(f"The report folder {out} is inside a run folder")
    out.mkdir(parents=True, exist_ok=True)

    (out / "report.md").write_text(build_report(context))
    _unit_frame(differences, layout).to_csv(out / "differences.csv", index=False)
    if layout == CD4_TREG:
        status_columns = ["unit", "gene", "status_a", "status_b"]
        status_frame = _unit_frame(pd.DataFrame(status_rows), layout)
        sig_frame = pd.DataFrame(sig_rows).reindex(columns=SIGNIFICANCE_COLUMNS_CD4_TREG)
    else:
        status_columns = [
            "assay", "gene", "status_a", "status_b",
            "boundary_components_a", "boundary_components_b", "message_a", "message_b",
        ]  # fmt: skip
        status_frame = pd.DataFrame(status_rows)
        sig_columns = ["assay", "coefficient", "gene", "change", "adj_p_a", "adj_p_b", "t_a", "t_b"]
        sig_frame = pd.DataFrame(sig_rows).reindex(columns=sig_columns)
    status_frame.reindex(columns=status_columns).to_csv(out / "status_changes.csv", index=False)
    sig_frame.to_csv(out / "significance_changes.csv", index=False)
    _unit_frame(context["priors"], layout).to_csv(out / "priors.csv", index=False)
    if gates is not None:
        gates.to_csv(out / "gates.csv", index=False)
    elif (out / "gates.csv").exists():
        (out / "gates.csv").unlink()  # left by an earlier comparison into this folder
    return out, context


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare two runs of a validation script.",
        epilog="See the top of this file for what is compared.",
    )
    parser.add_argument("--dataset", required=True, help="for example wells2025, or cd4_treg")
    parser.add_argument("--a", required=True, help="first run: folder under the dataset, or a path")
    parser.add_argument("--b", required=True, help="second run")
    parser.add_argument(
        "--out", default=None, help="report folder (default: comparisons/<A>_vs_<B>)"
    )
    parser.add_argument("--alpha", type=float, default=ALPHA_DEFAULT, help="p-value threshold")
    args = parser.parse_args(argv)

    try:
        out, context = compare(args.dataset, args.a, args.b, out=args.out, alpha=args.alpha)
    except CompareError as error:
        print(f"compare_runs: {error}", file=sys.stderr)
        return 2

    diffs = context["differences"]
    n_not_same = int(diffs.loc[diffs["genes_compared"] > 0, "n_not_same"].sum())
    print(
        f"Compared {len(context['assays_a'])} and {len(context['assays_b'])} "
        f"{context['unit_word']}s."
    )
    n_beyond = int(
        (
            diffs.loc[diffs["genes_compared"] > 0, "n_changed_beyond_rounding"]
            + diffs.loc[diffs["genes_compared"] > 0, "n_finite_in_one_only"]
        ).sum()
    )
    print(
        f"Values that differ: {n_not_same} at all, {n_beyond} by more than rounding. "
        f"Status changes: {len(context['status_rows'])}."
    )
    if context["gates"] is not None:
        changes = context["gates"]["change"]
        print(
            f"Gates: {int((changes == 'pass to fail').sum())} pass to fail, "
            f"{int((changes == 'fail to pass').sum())} fail to pass."
        )
    print(f"Report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
