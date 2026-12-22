"""
probe_perez2022_weights_by_class.py — which first fits move the trend.

probe_perez2022_weights.py found that dreampy's precision weights part from
R's at the first fits: dreampy's trend points, the square roots of its first
fits' residual standard deviations, give a trend that lowers every weight of
the plasmablast assay (PB) by about 7%, while its lowess and its reading of
the trend are R's. It also gave every gene a class, from dreampy's ML
criterion at both programs' theta: the same point; the same value with theta
apart; dreampy lower (R stopped short); R lower (dreampy stopped short).

This script says which class carries the shift. It starts from R's trend
points and puts dreampy's point in place of R's for the genes of one class at
a time, runs dreampy's lowess, reads the line at R's fitted values, and
compares the weights with R's. It does the same for every class but one, so
that how far the classes add up can be seen. For each class it also reports
the gaps in the criterion and which way sigma moves.

Inputs, as the first probe left them:
  weights_diagnosis/py_<assay>_genes.csv    the first probe's gene table
  weights_diagnosis/py_probe_summary.csv    its summary
  weights_diagnosis/<assay>_weights.csv, <assay>_fitted.csv    R's
  r_ref/<assay>_ref_tmm_factors.csv          the effective library sizes

A swap of every gene's point, with dreampy's own x and y and the genes it left
out dropped, is dreampy's line; at R's fitted values it must give the first
probe's median ratio for that hybrid within 1e-9. If it does not, the files do
not belong together and the script stops with exit status 2.

Output, in the output folder (default weights_diagnosis/):
  py_by_class_summary.csv   assay, swap, key, value. Tracked.

Usage, from the repository root:

    python validation/python/probe_perez2022_weights_by_class.py
    python validation/python/probe_perez2022_weights_by_class.py --assays PB pDC Prolif
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dreampy.preprocessing import lowess_smooth

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_perez2022_weights as first

DATA_DIR = first.DATA_DIR
R_DIR = first.R_DIR
REF_DIR = first.REF_DIR

SPAN = first.SPAN
TOL_SELF_CHECK = 1e-9  # relative, against the first probe's median ratio
SIGMA_APART = 1e-6  # relative: sigma moved
SIGMA_FAR_APART = 1e-2  # relative: sigma moved by more than 1%


class ProbeError(Exception):
    """An input is missing or does not belong with the others."""


def load(assay: str, r_dir: Path, ref_dir: Path) -> dict:
    genes_path = r_dir / f"py_{assay}_genes.csv"
    if not genes_path.exists():
        raise ProbeError(f"{genes_path} was not found: run probe_perez2022_weights.py first.")
    table = pd.read_csv(genes_path, index_col="gene", dtype={"gene": str})
    needed = ["class", "gap", "r_x", "r_y", "py_x", "py_y", "py_in_trend", "r_sigma", "py_sigma"]
    missing = [c for c in needed if c not in table.columns]
    if missing:
        raise ProbeError(f"{genes_path} has no column(s) {missing}.")

    r_weights = first.read_matrix(r_dir / f"{assay}_weights.csv")
    r_fitted = first.read_matrix(r_dir / f"{assay}_fitted.csv")
    if list(r_weights.index) != list(table.index) or list(r_fitted.index) != list(table.index):
        raise ProbeError(f"{assay}: the genes of the gene table are not those of R's files.")
    if list(r_fitted.columns) != list(r_weights.columns):
        raise ProbeError(f"{assay}: R's fitted values and weights have other samples.")
    tmm = first.read_csv(ref_dir / f"{assay}_ref_tmm_factors.csv", dtype={"sample_id": str})
    if list(tmm["sample_id"]) != list(r_weights.columns):
        raise ProbeError(f"{assay}: the stored factors have other samples than R's weights.")

    summary_path = r_dir / "py_probe_summary.csv"
    summary = first.read_csv(summary_path, dtype=str)
    key = "w_pyline_rfit_median_ratio"
    found = summary.loc[(summary["assay"] == assay) & (summary["key"] == key), "value"]
    if len(found) != 1:
        raise ProbeError(f"{summary_path} has no single {key} for {assay}.")

    in_trend = table["py_in_trend"].astype(str).str.upper().eq("TRUE").to_numpy()
    return {
        "table": table,
        "in_trend": in_trend,
        "r_weights": r_weights.to_numpy(dtype=float),
        "r_fitted": r_fitted.to_numpy(dtype=float),
        "effective": tmm["effective_lib_size"].to_numpy(dtype=float),
        "first_probe_ratio": float(found.iloc[0]),
    }


def weights_with(x, y, inputs) -> np.ndarray:
    """dreampy's lowess of these points, read at R's fitted values, as dreampy reads it."""
    line_x, line_y = lowess_smooth(x, y, span=SPAN)
    return first.weights_from(
        np.asarray(line_x, dtype=float),
        np.asarray(line_y, dtype=float),
        inputs["r_fitted"],
        inputs["effective"],
        first.interpolate_as_dreampy,
    )


def compare(w, r_w) -> dict:
    rel = first.relative_difference(w, r_w)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.median(w / r_w, axis=1)
    return {
        "median_ratio": float(np.median(ratio)),
        "median_rel_diff": float(np.median(rel)),
        "max_rel_diff": float(np.max(rel)),
    }


def swapped_points(inputs: dict, chosen: np.ndarray):
    """R's points, with dreampy's y for the chosen genes; a chosen gene dreampy left out is dropped."""
    t = inputs["table"]
    x = t["r_x"].to_numpy(dtype=float).copy()
    y = t["r_y"].to_numpy(dtype=float).copy()
    take = chosen & inputs["in_trend"]
    y[take] = t["py_y"].to_numpy(dtype=float)[take]
    keep = ~(chosen & ~inputs["in_trend"])
    return x[keep], y[keep]


def class_rows(inputs: dict) -> list[tuple]:
    t = inputs["table"]
    r_w = inputs["r_weights"]
    r_sigma = t["r_sigma"].to_numpy(dtype=float)
    py_sigma = t["py_sigma"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        signed = (py_sigma - r_sigma) / r_sigma
    far = np.abs(signed) > SIGMA_FAR_APART

    # The self-check: every gene's point dreampy's own, x and y, as its line is made.
    in_trend = inputs["in_trend"]
    own = weights_with(
        t["py_x"].to_numpy(dtype=float)[in_trend], t["py_y"].to_numpy(dtype=float)[in_trend], inputs
    )
    own_ratio = compare(own, r_w)["median_ratio"]
    expected = inputs["first_probe_ratio"]
    check = abs(own_ratio - expected) / abs(expected)
    rows = [("all", "self_check_median_ratio", own_ratio), ("all", "self_check_rel_diff", check)]
    if not check <= TOL_SELF_CHECK:
        raise ProbeError(
            f"dreampy's own points give a median ratio of {own_ratio!r}, and the first probe "
            f"found {expected!r}: the files do not belong together."
        )

    groups = {
        f"class_{c}": (t["class"].astype(str) == c).to_numpy()
        for c in sorted(t["class"].astype(str).unique())
    }
    groups["sigma_far_apart"] = far
    groups["all_genes"] = np.ones(len(t), dtype=bool)
    for name, chosen in groups.items():
        gap = t["gap"].to_numpy(dtype=float)[chosen]
        gap = gap[np.isfinite(gap)]
        moved = chosen & (np.abs(signed) > SIGMA_APART)
        rows += [
            (name, "n_genes", int(chosen.sum())),
            (name, "n_sigma_far_apart", int((chosen & far).sum())),
            (name, "n_sigma_higher_in_dreampy", int((moved & (signed > 0)).sum())),
            (name, "n_sigma_lower_in_dreampy", int((moved & (signed < 0)).sum())),
            (name, "median_sigma_rel_diff_signed",
             float(np.nanmedian(signed[chosen])) if chosen.any() else np.nan),
            (name, "gap_min", float(gap.min()) if gap.size else np.nan),
            (name, "gap_median", float(np.median(gap)) if gap.size else np.nan),
            (name, "gap_max", float(gap.max()) if gap.size else np.nan),
            (name, "n_not_in_dreampy_trend", int((chosen & ~in_trend).sum())),
        ]  # fmt: skip
        alone = compare(weights_with(*swapped_points(inputs, chosen), inputs), r_w)
        others = compare(weights_with(*swapped_points(inputs, ~chosen), inputs), r_w)
        rows += [(name, f"swap_this_{key}", value) for key, value in alone.items()]
        rows += [(name, f"swap_all_but_this_{key}", value) for key, value in others.items()]
        shift = np.log(own_ratio)
        if shift != 0:
            rows.append(
                (name, "share_of_log_shift_this", float(np.log(alone["median_ratio"]) / shift))
            )
            rows.append(
                (
                    name,
                    "share_of_log_shift_all_but_this",
                    float(np.log(others["median_ratio"]) / shift),
                )
            )
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--assays", nargs="+", default=["PB"], help="default PB")
    parser.add_argument("--r-dir", type=Path, default=R_DIR)
    parser.add_argument("--ref-dir", type=Path, default=REF_DIR)
    parser.add_argument("--out", type=Path, default=R_DIR)
    args = parser.parse_args(argv)

    rows = []
    for assay in args.assays:
        try:
            first.base.check_assay_name(assay)
            inputs = load(assay, args.r_dir, args.ref_dir)
            assay_rows = class_rows(inputs)
        except (ProbeError, first.ProbeError, first.base.ProbeError) as error:
            print(f"Stopped at {assay}, nothing written: {error}", file=sys.stderr)
            return 2
        rows += [(assay, swap, key, value) for swap, key, value in assay_rows]

        table = pd.DataFrame(assay_rows, columns=["swap", "key", "value"])
        wide = table.pivot(index="swap", columns="key", values="value")
        shown = ["n_genes", "n_sigma_far_apart", "n_sigma_higher_in_dreampy",
                 "n_sigma_lower_in_dreampy", "swap_this_median_ratio",
                 "share_of_log_shift_this", "swap_all_but_this_median_ratio"]  # fmt: skip
        print(f"\n{assay}")
        print(
            wide.reindex(columns=[c for c in shown if c in wide.columns])
            .drop(index="all", errors="ignore")
            .to_string()
        )

    out = pd.DataFrame(rows, columns=["assay", "swap", "key", "value"])
    out["value"] = [
        repr(float(v)) if isinstance(v, (float, np.floating)) else str(v) for v in out["value"]
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out / "py_by_class_summary.csv", index=False, lineterminator="\n")
    print(f"\nWrote {args.out / 'py_by_class_summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
