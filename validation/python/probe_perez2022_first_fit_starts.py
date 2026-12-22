"""
probe_perez2022_first_fit_starts.py — why some first fits stop short of R's.

probe_perez2022_weights.py classed every gene's first fit, the ML fit that
estimate_weights makes before the trend, by dreampy's criterion at its own
point and at R's. In 26 genes of the plasmablast assay (PB), 2 of pDC and 4
of Prolif, R's point is lower: dreampy stopped short. probe_perez2022_weights_by_class.py
showed that the 26 genes of PB carry most of the 7% by which dreampy's
weights there are below R's; one gene of PB that dreampy could not fit adds
to it. This script fits those genes again, with other settings and other
starting points, to see what takes them to R's point.

The genes, for each assay: those of the class "r_lower" and "py_no_theta" in
the first probe's gene table, and, as a control, the first CONTROLS genes of
the class "same_point".

Each gene is fitted by fit_lmm on R's log2 counts per million, unweighted, by
ML, as estimate_weights fits it, in these ways:
  as_estimate_weights   restart and the step boundary check, dreampy's start
  two_start             boundary_check="two_start"
  no_restart            restart=False, boundary_check="none"
  start_at_ones         dreampy's settings, starting from theta = 1, lme4's default start
  start_at_r            dreampy's settings, starting from R's own theta
  maxiter_1000          dreampy's settings, maxiter=1000 in place of 100
  grid_best             the lowest point of fits from every pair of
                        starting values in GRID, dreampy's settings

For each fit: theta, sigma, whether it converged, its message and iterations,
dreampy's ML criterion at its theta and the gap to the criterion at R's theta
(negative: below R's point). "as_estimate_weights" must give back the theta
the first probe recorded for the gene; the table says how far it is, and the
script reports it rather than stopping.

Inputs, as the first probe left them:
  weights_diagnosis/py_<assay>_genes.csv     classes and both thetas
  r_ref/<assay>_ref_log2cpm.csv              the response
  weights_inputs/<assay>_metadata.csv        the samples

Output, in the output folder (default weights_diagnosis/):
  py_first_fit_starts.csv   assay, gene, class, variant, start, theta per
                            grouping, sigma, converged, n_iter, message,
                            deviance, gap_to_r, error. Tracked.

The script stops with exit status 2 when an input is missing or its genes
and samples do not agree. A fit that raises is recorded with its error.

Usage, from the repository root:

    python validation/python/probe_perez2022_first_fit_starts.py
    python validation/python/probe_perez2022_first_fit_starts.py --assays PB
"""

from __future__ import annotations

import argparse
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import dreampy as dp
from dreampy import fitting

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_perez2022_weights as first

R_DIR = first.R_DIR
REF_DIR = first.REF_DIR
INPUT_DIR = first.INPUT_DIR
FORMULA = first.FORMULA

CLASSES = ["r_lower", "py_no_theta"]
CONTROLS = 5
GRID = (0.01, 0.3, 1.0, 3.0, 10.0)
SAME = 1e-6  # a gap in the deviance within this is R's point

# estimate_weights' first fit: its defaults, unweighted, by ML.
DEFAULT = dict(reml=False, restart=True, boundary_check="step", maxiter=100, tol=1e-8)


class ProbeError(Exception):
    """An input is missing or does not agree with the others."""


def load(assay: str, r_dir: Path, ref_dir: Path, input_dir: Path) -> dict:
    genes_path = r_dir / f"py_{assay}_genes.csv"
    if not genes_path.exists():
        raise ProbeError(f"{genes_path} was not found: run probe_perez2022_weights.py first.")
    table = pd.read_csv(genes_path, index_col="gene", dtype={"gene": str})
    log2cpm = first.read_matrix(ref_dir / f"{assay}_ref_log2cpm.csv")
    if list(log2cpm.index) != list(table.index):
        raise ProbeError(f"{assay}: the genes of the gene table are not those of R's log2 CPM.")
    metadata = first.read_csv(
        input_dir / f"{assay}_metadata.csv",
        dtype={"sample_id": str, "donor_id": str, "Processing_Cohort": str},
    )
    if list(metadata["sample_id"]) != list(log2cpm.columns):
        raise ProbeError(f"{assay}: the samples of the metadata are not those of R's log2 CPM.")
    metadata = metadata.set_index("sample_id")[["sle", *first.GROUPING]]
    metadata["sle"] = metadata["sle"].astype(int)
    design = dp.build_design(FORMULA, metadata)
    names = list(design.grouping_names)
    if sorted(names) != sorted(first.GROUPING):
        raise ProbeError(f"{assay}: the design has the random effects {names}.")
    for prefix in ("r_theta_", "py_theta_"):
        missing = [f"{prefix}{g}" for g in names if f"{prefix}{g}" not in table.columns]
        if missing:
            raise ProbeError(f"{genes_path} has no column(s) {missing}.")
    return {"table": table, "log2cpm": log2cpm, "design": design, "names": names}


def fit_once(y, design, names, **settings) -> dict:
    X = np.asarray(design.X, dtype=float)
    Z = np.asarray(design.Z, dtype=float)
    block_sizes = list(design.block_sizes)
    out = {"theta": np.full(len(names), np.nan), "sigma": np.nan, "converged": False,
           "n_iter": np.nan, "message": "", "error": "", "start": ""}  # fmt: skip
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fitting.fit_lmm(y, X, Z, block_sizes, weights=None, re_names=names, **settings)
    except Exception as error:  # one gene's failure must not stop the others
        out["error"] = f"{type(error).__name__}: {error}"
        return out
    out["theta"] = np.asarray(result.theta, dtype=float)
    out["sigma"] = float(result.sigma_e)
    out["converged"] = bool(result.converged)
    out["n_iter"] = result.n_iter
    out["message"] = str(result.message or "")
    used = getattr(result.diagnostics, "theta_init_used", None)
    if used is not None:
        out["start"] = ";".join(f"{v:.6g}" for v in np.asarray(used, dtype=float))
    return out


def deviance_at(theta, y, design) -> float:
    point = first.base.criterion_at(
        theta, y, np.asarray(design.X, dtype=float), np.asarray(design.Z, dtype=float),
        np.ones(len(y)), list(design.block_sizes), reml=False,
    )  # fmt: skip
    return point["deviance"] if not point["error"] else np.nan


def variants(r_theta: np.ndarray, k: int) -> dict[str, list[dict]]:
    """Each variant's fits: one, or the grid's many."""
    return {
        "as_estimate_weights": [dict(DEFAULT)],
        "two_start": [{**DEFAULT, "boundary_check": "two_start"}],
        "no_restart": [{**DEFAULT, "restart": False, "boundary_check": "none"}],
        "start_at_ones": [{**DEFAULT, "theta_init": np.ones(k)}],
        "start_at_r": [{**DEFAULT, "theta_init": np.maximum(r_theta, 0.0)}]
        if np.all(np.isfinite(r_theta))
        else [],
        "maxiter_1000": [{**DEFAULT, "maxiter": 1000}],
        "grid_best": [
            {**DEFAULT, "theta_init": np.array(start, dtype=float)}
            for start in itertools.product(GRID, repeat=k)
        ],
    }


def probe_assay(assay: str, inputs: dict) -> list[dict]:
    table, design, names = inputs["table"], inputs["design"], inputs["names"]
    classes = table["class"].astype(str)
    chosen = list(table.index[classes.isin(CLASSES)])
    controls = list(table.index[classes == "same_point"][:CONTROLS])
    rows = []
    for gene in chosen + controls:
        y = inputs["log2cpm"].loc[gene].to_numpy(dtype=float)
        r_theta = table.loc[gene, [f"r_theta_{g}" for g in names]].to_numpy(dtype=float)
        py_theta = table.loc[gene, [f"py_theta_{g}" for g in names]].to_numpy(dtype=float)
        r_dev = deviance_at(r_theta, y, design)
        print(f"  {assay} {gene} ({classes[gene]})", flush=True)
        for variant, settings_list in variants(r_theta, len(names)).items():
            fits = []
            for settings in settings_list:
                fit = fit_once(y, design, names, **settings)
                fit["deviance"] = (
                    deviance_at(fit["theta"], y, design) if not fit["error"] else np.nan
                )
                fits.append(fit)
            if not fits:
                continue
            finite = [f for f in fits if np.isfinite(f["deviance"])]
            best = min(finite, key=lambda f: f["deviance"]) if finite else fits[0]
            row = {"assay": assay, "gene": gene, "class": classes[gene], "variant": variant,
                   "n_fits": len(fits), "start": best["start"], "sigma": best["sigma"],
                   "converged": best["converged"], "n_iter": best["n_iter"],
                   "message": best["message"], "error": best["error"],
                   "deviance": best["deviance"], "r_deviance": r_dev,
                   "gap_to_r": best["deviance"] - r_dev}  # fmt: skip
            for j, g in enumerate(names):
                row[f"theta_{g}"] = best["theta"][j]
                row[f"r_theta_{g}"] = r_theta[j]
                row[f"recorded_py_theta_{g}"] = py_theta[j]
            if variant == "as_estimate_weights":
                both = np.isfinite(best["theta"]) & np.isfinite(py_theta)
                row["max_abs_diff_from_recorded_theta"] = (
                    float(np.max(np.abs(best["theta"][both] - py_theta[both])))
                    if both.any()
                    else np.nan
                )
            rows.append(row)
    return rows


def describe(rows: pd.DataFrame) -> str:
    """Per assay, class and variant: how many fits reach R's point or below it."""
    if rows.empty:
        return "No gene to fit."
    g = rows.assign(
        at_or_below_r=rows["gap_to_r"] <= SAME,
        below_r=rows["gap_to_r"] < -SAME,
    ).groupby(["assay", "class", "variant"], sort=False)
    out = g.agg(
        genes=("gene", "size"),
        at_or_below_r=("at_or_below_r", "sum"),
        below_r=("below_r", "sum"),
        median_gap=("gap_to_r", "median"),
        max_gap=("gap_to_r", "max"),
        errors=("error", lambda e: int((e.astype(str) != "").sum())),
    )
    return out.to_string()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--assays", nargs="+", default=["PB", "pDC", "Prolif"])
    parser.add_argument("--r-dir", type=Path, default=R_DIR)
    parser.add_argument("--ref-dir", type=Path, default=REF_DIR)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--out", type=Path, default=R_DIR)
    args = parser.parse_args(argv)

    rows = []
    for assay in args.assays:
        try:
            first.base.check_assay_name(assay)
            inputs = load(assay, args.r_dir, args.ref_dir, args.input_dir)
        except (ProbeError, first.ProbeError, first.base.ProbeError) as error:
            print(f"Stopped at {assay}, nothing written: {error}", file=sys.stderr)
            return 2
        rows += probe_assay(assay, inputs)

    table = pd.DataFrame(rows)
    print()
    print(describe(table))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "py_first_fit_starts.csv"
    table.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")
    print(f"\nWrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
