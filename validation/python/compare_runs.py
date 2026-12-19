"""
compare_runs.py — compare two runs of a validation script.

A run is a folder of outputs written by validate_<dataset>.py, for example
validation/data/wells2025/proposed. This tool takes two of them, A and B, and
reports what differs. It runs no model and reads nothing but those folders and
the dataset's timing folder.

What it reports:
  1. Gates against R. Each run's own <dataset>_validation_metrics.csv holds the
     gates the validation script applied to it. They are lined up by assay,
     quantity and coefficient: which pass in A and fail in B, and the reverse.
  2. Differences between the two runs, column by column, in the voom weights,
     coefficients, unscaled standard deviations, sigma, variance components,
     theta, degrees of freedom, posterior variance, moderated t, p and
     adjusted p.
  3. Genes whose fit status changes (success, boundary, failed).
  4. Genes that cross an adjusted p of ALPHA in either direction.
  5. The empirical Bayes prior of each assay.
  6. Wall-clock time, from the timing files of each run's label.

Usage:
  python validation/python/compare_runs.py --dataset wells2025 --a v0_1_2 --b baseline_check
  python validation/python/compare_runs.py --dataset wells2025 --a baseline_check --b proposed
  python validation/python/compare_runs.py --dataset perez2022 \\
      --a proposed/reml_weights --b two_start/reml_weights

  A and B are folder names under validation/data/<dataset>/, or paths.
  The report goes to validation/data/<dataset>/comparisons/<A>_vs_<B>/ unless
  --out says otherwise:
    report.md                 the summary
    gates.csv                 every gate of either run, side by side
    differences.csv           one row per assay, file and column
    status_changes.csv        one row per gene whose status changes
    significance_changes.csv  one row per gene and coefficient that crosses ALPHA
    priors.csv                s2_prior and df_prior per assay

Exit status: 0 when the report was written, 2 when a folder or the dataset was
not found or no assay could be compared. The status says nothing about whether
the runs agree; the report does.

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


def compare_weights(assay, table_a, table_b):
    """One row for the gene-by-sample weight matrix."""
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
        "file": WEIGHTS_FILE,
        "column": f"(matrix, {len(samples)} samples)",
        "genes_compared": len(genes),
        "genes_only_in_a": len(table_a.index.difference(table_b.index)),
        "genes_only_in_b": len(table_b.index.difference(table_a.index)),
        "genes_with_a_change": int(differs.any(axis=1).sum()) if a.size else 0,
        **result,
    }


def status_changes(assay, status_a, status_b):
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
        **{f"{s}_a": int((a["status"] == s).sum()) for s in ("success", "boundary", "failed")},
        **{f"{s}_b": int((b["status"] == s).sum()) for s in ("success", "boundary", "failed")},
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


def compare_gates(gates_a, gates_b):
    """
    Every gate of either run, side by side.

    A comparison that either run reports without gating it (its "gated" is
    False there) is marked "reported": it is listed, and it is left out of the
    counts and of the changes of state, since a run does not pass or fail on it.
    """
    columns = [*GATE_KEY, "passed", "gated", *[m for m in GATE_METRICS if m in gates_a.columns]]
    columns_b = [*GATE_KEY, "passed", "gated", *[m for m in GATE_METRICS if m in gates_b.columns]]
    merged = gates_a[columns].merge(
        gates_b[columns_b], on=GATE_KEY, how="outer", suffixes=("_a", "_b"), indicator=True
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
    return merged.sort_values(GATE_KEY).reset_index(drop=True)


# =============================================================================
# Timing
# =============================================================================


def timings_for(dataset_dir, dataset, label):
    """Total seconds of every recorded run with this label, oldest first."""
    if not label:
        return []
    totals = []
    pattern = f"py_{dataset}_timing_{label}_*.txt"
    for path in sorted((dataset_dir / "timing").glob(pattern)):
        # "proposed" must not pick up "proposed_reml_weights": what follows the
        # label has to be the timestamp, which starts with a digit.
        rest = path.name[len(f"py_{dataset}_timing_{label}_") :]
        if not rest[:1].isdigit():
            continue
        try:
            match = re.search(r"^total:\s*([0-9.]+)\s*sec", path.read_text(), flags=re.MULTILINE)
        except OSError:
            continue
        if match:
            totals.append(float(match.group(1)))
    return totals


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


def describe_run(side, run_dir, info, n_assays):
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
    return f"- **{side}:** `{run_dir}`. {n_assays} assays. {settings}.\n"


def build_report(context):
    c = context
    lines = [f"# {c['dataset']}: {c['name_a']} against {c['name_b']}\n"]
    lines.append(
        "Written by `validation/python/compare_runs.py`. A is the first run, B the second.\n"
    )
    lines.append(describe_run("A", c["dir_a"], c["info_a"], len(c["assays_a"])))
    lines.append(describe_run("B", c["dir_b"], c["info_b"], len(c["assays_b"])))
    if c["only_a"] or c["only_b"]:
        lines.append(
            f"- Assays in A only: {c['only_a'] or 'none'}. In B only: {c['only_b'] or 'none'}. "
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
            assays = ", ".join(sorted(reported["assay"].astype(str).unique()))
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
        show = [*GATE_KEY, "change"] + [
            f"{m}_{s}"
            for m in ("correlation", "frac_exceed")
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
        lines.append("Summed over assays; the largest differences are the largest in any assay.\n")
        lines.append(markdown_table(by_column))
        lines.append(
            "\n`differences.csv` has one row per assay and column, with the gene at the largest difference.\n"
        )

    # ---- status
    lines.append("\n## 3. Fit status\n")
    if c["status_counts"]:
        counts = pd.DataFrame(c["status_counts"])
        lines.append(markdown_table(counts))
        if c["status_rows"]:
            transitions = (
                pd.DataFrame(c["status_rows"])
                .groupby(["status_a", "status_b"])
                .size()
                .rename("genes")
                .reset_index()
            )
            lines.append("\nChanges, summed over assays:\n")
            lines.append(markdown_table(transitions))
    else:
        lines.append("_No fit status files in both runs._\n")

    # ---- significance
    lines.append(f"\n## 4. Adjusted p below {c['alpha']}\n")
    if c["sig_counts"]:
        counts = pd.DataFrame(c["sig_counts"])
        tested = counts[~counts["coefficient"].map(is_intercept)]
        lines.append("Coefficients other than the intercept:\n")
        lines.append(markdown_table(tested))
        lines.append("\nThe intercept is in `significance_changes.csv` but not in this table.\n")
    else:
        lines.append("_No adjusted p columns in both runs._\n")

    # ---- priors
    lines.append("\n## 5. Empirical Bayes prior\n")
    lines.append(markdown_table(c["priors"]))

    # ---- timing
    lines.append("\n## 6. Wall-clock time\n")
    timing_rows = []
    for side in ("a", "b"):
        label = c[f"info_{side}"].get("label", "")
        totals = c[f"timings_{side}"]
        timing_rows.append(
            {
                "run": side.upper(),
                "label": label or "not recorded",
                "runs recorded": len(totals),
                "fastest (sec)": min(totals) if totals else np.nan,
                "slowest (sec)": max(totals) if totals else np.nan,
            }
        )
    lines.append(markdown_table(pd.DataFrame(timing_rows)))
    if c["timings_a"] and c["timings_b"]:
        ratio = min(c["timings_b"]) / min(c["timings_a"])
        lines.append(f"\nFastest B over fastest A: {ratio:.3f} ({100 * (ratio - 1):+.1f}%).\n")
        if min(len(c["timings_a"]), len(c["timings_b"])) < 2:
            lines.append("One run on a side gives no measure of run-to-run variation.\n")
    else:
        lines.append("\nNo ratio: a side has no recorded run under its label.\n")
    lines.append(
        "\nTimes come from `timing/py_<dataset>_timing_<label>_<time>.txt`. "
        "Runs are comparable only on the same machine with the same number of jobs.\n"
    )
    return "\n".join(lines)


# =============================================================================
# Main
# =============================================================================


def compare(dataset, name_a, name_b, out=None, alpha=ALPHA_DEFAULT, data_root=DATA_ROOT):
    dataset_dir = Path(data_root) / dataset
    if not dataset_dir.is_dir():
        raise CompareError(f"Dataset folder not found: {dataset_dir}")
    if not 0 < alpha < 1:
        raise CompareError(f"--alpha must be between 0 and 1, got {alpha}")

    dir_a = resolve_run(dataset_dir, name_a)
    dir_b = resolve_run(dataset_dir, name_b)
    if dir_a == dir_b:
        raise CompareError("A and B are the same folder")

    assays_a, assays_b = assays_of(dir_a), assays_of(dir_b)
    shared = [a for a in assays_a if a in set(assays_b)]
    if not shared:
        raise CompareError(
            f"No assay has outputs in both runs ({len(assays_a)} in A, {len(assays_b)} in B). "
            "A run folder holds files named <assay>_py_ebayes.csv."
        )

    differences, status_rows, status_counts, sig_rows, sig_counts = [], [], [], [], []
    prior_rows, missing_files = [], []

    for assay in shared:
        tables = {}
        for kind in [*GENE_FILES, WEIGHTS_FILE, STATUS_FILE]:
            table_a = read_gene_table(dir_a, assay, kind)
            table_b = read_gene_table(dir_b, assay, kind)
            if table_a is None or table_b is None:
                side = "A" if table_a is None else "B"
                if table_a is None and table_b is None:
                    side = "A and B"
                missing_files.append(f"{assay}_py_{kind}.csv ({side})")
                continue
            tables[kind] = (table_a, table_b)

        if "lmer" in tables:
            tables["lmer"] = tuple(add_theta(t) for t in tables["lmer"])
        for kind in GENE_FILES:
            if kind in tables:
                differences.extend(compare_tables(assay, kind, *tables[kind]))
        if WEIGHTS_FILE in tables:
            differences.append(compare_weights(assay, *tables[WEIGHTS_FILE]))
        if STATUS_FILE in tables:
            rows, counts = status_changes(assay, *tables[STATUS_FILE])
            status_rows.extend(rows)
            status_counts.append(counts)
        if "ebayes" in tables:
            rows, counts = significance_changes(assay, *tables["ebayes"], alpha)
            sig_rows.extend(rows)
            sig_counts.extend(counts)
            prior_a, prior_b = prior_of(tables["ebayes"][0]), prior_of(tables["ebayes"][1])
            prior_rows.append(
                {
                    "assay": assay,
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
            )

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

    gates_a, gates_b = read_gates(dir_a, dataset), read_gates(dir_b, dataset)
    if gates_a is not None and gates_b is not None:
        gates, gates_note = compare_gates(gates_a, gates_b), ""
    else:
        absent = [s for s, g in (("A", gates_a), ("B", gates_b)) if g is None]
        who = "neither run has a" if len(absent) == 2 else f"{absent[0]} has no"
        gates = None
        gates_note = (
            f"Not compared: {who} {dataset}_validation_metrics.csv. "
            "A run with weights fitted by REML is not compared with R and writes none."
        )

    info_a, info_b = read_run_info(dir_a), read_run_info(dir_b)
    context = {
        "dataset": dataset,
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
        "gates": gates,
        "gates_note": gates_note,
        "alpha": alpha,
        "timings_a": timings_for(dataset_dir, dataset, info_a.get("label", "")),
        "timings_b": timings_for(dataset_dir, dataset, info_b.get("label", "")),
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
    differences.to_csv(out / "differences.csv", index=False)
    status_columns = [
        "assay", "gene", "status_a", "status_b",
        "boundary_components_a", "boundary_components_b", "message_a", "message_b",
    ]  # fmt: skip
    pd.DataFrame(status_rows).reindex(columns=status_columns).to_csv(
        out / "status_changes.csv", index=False
    )
    sig_columns = ["assay", "coefficient", "gene", "change", "adj_p_a", "adj_p_b", "t_a", "t_b"]
    pd.DataFrame(sig_rows).reindex(columns=sig_columns).to_csv(
        out / "significance_changes.csv", index=False
    )
    context["priors"].to_csv(out / "priors.csv", index=False)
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
    parser.add_argument("--dataset", required=True, help="for example wells2025")
    parser.add_argument("--a", required=True, help="first run: folder under the dataset, or a path")
    parser.add_argument("--b", required=True, help="second run")
    parser.add_argument(
        "--out", default=None, help="report folder (default: comparisons/<A>_vs_<B>)"
    )
    parser.add_argument("--alpha", type=float, default=ALPHA_DEFAULT, help="adjusted p threshold")
    args = parser.parse_args(argv)

    try:
        out, context = compare(args.dataset, args.a, args.b, out=args.out, alpha=args.alpha)
    except CompareError as error:
        print(f"compare_runs: {error}", file=sys.stderr)
        return 2

    diffs = context["differences"]
    n_not_same = int(diffs.loc[diffs["genes_compared"] > 0, "n_not_same"].sum())
    print(f"Compared {len(context['assays_a'])} and {len(context['assays_b'])} assays.")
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
