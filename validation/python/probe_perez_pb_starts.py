"""
The Perez 2022 plasmablast assay: where a fit ends, by where it starts.

probe_perez_pb_at_r_inputs.py shows that, given R's own log2 counts per
million and weights, dreampy and R end at the same point for most genes of
this assay, and for the rest dreampy ends with the variance on donor_id and R
with it on Processing_Cohort. This script asks whether the start decides
that.

The two programs start a fit in different places:

  dreampy   each gene from its own method-of-moments estimate, one theta for
            each random effect, kept between 0.01 and 10.
  R         every gene from one common theta: that of dream's initial fit to
            a made-up response. validation/R/print_perez_pb_dream_start.R
            prints it and writes PB_dream_start.csv.

Each gene R has is fitted by dreampy's fit_lmm, on R's arrays, from five
configurations:

  own            dreampy's own start; what fit_models does
  r_start        R's common start
  r_solution     R's solution for the gene, to see whether dreampy's optimiser
                 stays there
  own_solution   the point "own" ended at, as a control: it should stay
  two_start      dreampy's own start with boundary_check="two_start"

Everything else is fit_models' default: REML, a restart after an unclean
exit, the step test at a theta of zero, no bound on theta.

For each gene and configuration the script records the start given, the start
the fit says it used, the theta it ends at, the criterion there, sigma and the
residual degrees of freedom, and whether the end is R's point, the point of
"own", both, or neither.

It is a diagnostic. It changes nothing in the package, and a fit that ends
below one residual degree of freedom is recorded like any other, not set
aside.

Limits
------
Py-BOBYQA is not the BOBYQA lme4 calls through nloptr, so the same start need
not lead to the same end. Ending at R's point from R's start supports the
start as the cause; not ending there does not rule it out.

Inputs
------
  --ref-dir    as for probe_perez_pb_at_r_inputs.py
  --metadata   as for probe_perez_pb_at_r_inputs.py
  --r-start    PB_dream_start.csv (default: in the output folder)
  --out        output folder (default validation/data/perez2022/pb_starts)

Outputs
-------
  pb_starts_fits.csv       one row for each gene and configuration
  pb_starts_genes.csv      one row for each gene: its group, the lowest
                           criterion found and which configurations reach it
  pb_starts_summary.csv    counts by group and configuration
  pb_starts_run_info.json  versions, thresholds, R's start

Usage
-----
    python validation/python/probe_perez_pb_starts.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import dreampy as dp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_perez_pb_at_r_inputs as base

CONFIGURATIONS = ["own", "r_start", "r_solution", "own_solution", "two_start"]

# R's row of PB_dream_start.csv: the fit every gene is refitted from.
R_START_ROW = "dream's start"

# A fit is below one residual degree of freedom, and fit_models would set it
# aside, under this.
LOW_DF_BELOW = 1.0 - 1e-8

GROUPS = [
    "same_point",
    "same_value_different_theta",
    "dreampy_lower",
    "r_lower",
    "r_point_not_usable",
    "own_fit_not_usable",
]


def read_r_start(path: Path, names: list[str]) -> np.ndarray:
    """R's common starting theta, in the order of the design's random effects."""
    if not path.exists():
        raise base.ProbeError(
            f"{path} was not found. Run validation/R/print_perez_pb_dream_start.R, "
            f"or give its output with --r-start."
        )
    table = pd.read_csv(path)
    rows = table[table["how"].astype(str).str.contains(R_START_ROW, regex=False)]
    if len(rows) != 1:
        raise base.ProbeError(
            f"{path} has {len(rows)} row(s) whose 'how' contains {R_START_ROW!r}; one is needed."
        )
    missing = [f"theta_{name}" for name in names if f"theta_{name}" not in table.columns]
    if missing:
        raise base.ProbeError(f"{path} has no column(s) {missing}.")
    start = np.array([float(rows.iloc[0][f"theta_{name}"]) for name in names])
    if not np.all(np.isfinite(start)) or np.any(start < 0):
        raise base.ProbeError(f"R's start {start.tolist()} is not a usable theta.")
    return start


def where_it_ends(end: dict, r_point: dict, theta_r, own: dict | None) -> str:
    """Whether a fit ended at R's point, at the point of "own", at both, or at neither."""
    if end["error"] or not np.isfinite(end["deviance"]):
        return "no_fit"

    def same(point: dict | None, theta) -> bool:
        if point is None or point["error"] or not np.isfinite(point["deviance"]):
            return False
        gap = abs(end["deviance"] - point["deviance"])
        return bool(gap <= base.GAP_TOL and base.thetas_agree(end["theta"], theta))

    at_r = same(r_point, theta_r)
    at_own = same(own, own["theta"]) if own is not None else False
    if at_r and at_own:
        return "both"
    if at_r:
        return "r_point"
    if at_own:
        return "own_point"
    return "other"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ref-dir", type=Path, default=base.DATA_DIR / "r_ref")
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=base.DATA_DIR / "pb_starts")
    parser.add_argument("--r-start", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        inputs = base.load_inputs(args.ref_dir, args.metadata)
        design = dp.build_design(base.FORMULA, inputs["metadata"])
        names = list(design.grouping_names)
        if sorted(names) != sorted(base.GROUPING):
            raise base.ProbeError(f"The design has the random effects {names}.")
        r_start = read_r_start(args.r_start or args.out / "PB_dream_start.csv", names)
    except base.ProbeError as error:
        print(f"Nothing fitted. {error}", file=sys.stderr)
        return 2

    logcpm, weights, lmer = inputs["logcpm"], inputs["weights"], inputs["lmer"]
    X = np.asarray(design.X, dtype=float)
    Z = np.asarray(design.Z, dtype=float)
    block_sizes = list(design.block_sizes)
    theta_r_all = base.r_thetas(lmer, names)

    print(f"Assay {base.ASSAY}: {len(lmer)} genes R has, {logcpm.shape[1]} samples.")
    print(f"R's common start: {dict(zip(names, r_start.tolist(), strict=True))}")

    fit_rows, gene_rows = [], []
    for gene in lmer.index:
        y = logcpm.loc[gene].to_numpy(dtype=float)
        w = weights.loc[gene].to_numpy(dtype=float)
        theta_r = theta_r_all.loc[gene, names].to_numpy(dtype=float)
        r_point = base.criterion_at(theta_r, y, X, Z, w, block_sizes)
        r_point["theta"] = theta_r
        if not r_point["error"]:
            beta_r = np.array(
                [lmer.loc[gene, f"coef_{r}"] for r in base.COEFFICIENTS.values()], dtype=float
            )
            ds, db = base.reproduced(r_point, float(lmer.loc[gene, "sigma"]), beta_r)
            if max(ds, db) > base.REPRODUCED_RTOL:
                r_point["error"] = "R's sigma and coefficients do not come back at R's theta"

        def fit(y=y, w=w, **settings):
            return base.fit_one(y, X, Z, w, block_sizes, names, np.inf, **settings)

        ends = {"own": fit()}
        own = ends["own"]
        own_usable = not own["error"] and np.isfinite(own["deviance"])
        ends["r_start"] = fit(theta_init=r_start.copy())
        ends["r_solution"] = (
            fit(theta_init=theta_r.copy()) if np.all(np.isfinite(theta_r)) else None
        )
        ends["own_solution"] = fit(theta_init=own["theta"].copy()) if own_usable else None
        ends["two_start"] = fit(boundary_check="two_start")
        given = {
            "own": None,
            "r_start": r_start,
            "r_solution": theta_r,
            "own_solution": own["theta"] if own_usable else None,
            "two_start": None,
        }

        # The gene's group: the point of "own" against R's point.
        if not own_usable:
            group = "own_fit_not_usable"
            gap_own = np.nan
        elif r_point["error"]:
            group = "r_point_not_usable"
            gap_own = np.nan
        else:
            gap_own = own["deviance"] - r_point["deviance"]
            group = base.class_by_gap(gap_own, base.thetas_agree(own["theta"], theta_r))

        usable = {c: e for c, e in ends.items() if e is not None and not e["error"]}
        deviances = {c: e["deviance"] for c, e in usable.items() if np.isfinite(e["deviance"])}
        best = min(deviances.values()) if deviances else np.nan
        reach = [c for c, d in deviances.items() if d - best <= base.GAP_TOL]
        gene_row = {
            "gene": gene,
            "group": group,
            "gap_own_minus_r": gap_own,
            "own_rdf": own["rdf"],
            "own_would_be_set_aside": bool(np.isfinite(own["rdf"]) and own["rdf"] < LOW_DF_BELOW),
            "r_rdf": float(lmer.loc[gene, "rdf"]),
            "r_deviance": r_point["deviance"],
            "best_deviance": best,
            "best_minus_r": best - r_point["deviance"] if not r_point["error"] else np.nan,
            "best_reached_by": "+".join(reach),
            "own_variance_on": base.where_the_variance_is(own["theta"], names),
            "r_variance_on": base.where_the_variance_is(theta_r, names),
        }
        gene_rows.append(gene_row)

        for configuration in CONFIGURATIONS:
            end = ends[configuration]
            row = {"gene": gene, "group": group, "configuration": configuration}
            start = given[configuration]
            for i, name in enumerate(names):
                row[f"start_given_{name}"] = np.nan if start is None else float(start[i])
            if end is None:
                row["ends_at"] = "not_run"
                fit_rows.append(row)
                continue
            for i, name in enumerate(names):
                row[f"start_used_{name}"] = float(end["theta_init_used"][i])
                row[f"theta_{name}"] = float(end["theta"][i])
            row["deviance"] = end["deviance"]
            row["sigma"] = end["sigma"]
            row["rdf"] = end["rdf"]
            row["would_be_set_aside"] = bool(np.isfinite(end["rdf"]) and end["rdf"] < LOW_DF_BELOW)
            row["converged"] = end["converged"]
            row["message"] = end["message"]
            row["error"] = end["error"]
            row["variance_on"] = base.where_the_variance_is(end["theta"], names)
            row["minus_r"] = (
                end["deviance"] - r_point["deviance"] if not r_point["error"] else np.nan
            )
            row["minus_own"] = end["deviance"] - own["deviance"] if own_usable else np.nan
            row["ends_at"] = where_it_ends(end, r_point, theta_r, own if own_usable else None)
            fit_rows.append(row)

    fits = pd.DataFrame(fit_rows)
    genes = pd.DataFrame(gene_rows).set_index("gene")

    # Counts by group and configuration.
    summary_rows = []
    for group in GROUPS:
        in_group = fits[fits["group"] == group]
        n_group = int((genes["group"] == group).sum())
        if not n_group:
            continue
        for configuration in CONFIGURATIONS:
            part = in_group[in_group["configuration"] == configuration]
            counts = part["ends_at"].value_counts()
            minus_own = part["minus_own"] if "minus_own" in part else pd.Series(dtype=float)
            minus_r = part["minus_r"] if "minus_r" in part else pd.Series(dtype=float)
            summary_rows.append(
                {
                    "group": group,
                    "n_genes": n_group,
                    "configuration": configuration,
                    "ends_at_r_point": int(counts.get("r_point", 0)),
                    "ends_at_own_point": int(counts.get("own_point", 0)),
                    "ends_at_both": int(counts.get("both", 0)),
                    "ends_elsewhere": int(counts.get("other", 0)),
                    "no_fit": int(counts.get("no_fit", 0) + counts.get("not_run", 0)),
                    "lower_than_own": int((minus_own < -base.GAP_TOL).sum()),
                    "higher_than_own": int((minus_own > base.GAP_TOL).sum()),
                    "lower_than_r": int((minus_r < -base.GAP_TOL).sum()),
                    "higher_than_r": int((minus_r > base.GAP_TOL).sum()),
                    "would_be_set_aside": int(part["would_be_set_aside"].fillna(False).sum()),
                }
            )
    summary = pd.DataFrame(summary_rows)

    args.out.mkdir(parents=True, exist_ok=True)
    fits.to_csv(args.out / "pb_starts_fits.csv", index=False)
    genes.to_csv(args.out / "pb_starts_genes.csv")
    summary.to_csv(args.out / "pb_starts_summary.csv", index=False)

    moved = fits.dropna(subset=[f"start_given_{names[0]}"]).copy()
    moved_any = False
    for name in names:
        difference = (moved[f"start_given_{name}"] - moved[f"start_used_{name}"]).abs()
        moved_any = moved_any or bool((difference > 0).any())
    n_moved = 0
    if moved_any:
        differs = np.zeros(len(moved), dtype=bool)
        for name in names:
            differs |= (
                (moved[f"start_given_{name}"] - moved[f"start_used_{name}"]).abs() > 0
            ).to_numpy()
        n_moved = int(differs.sum())

    info = {
        "assay": base.ASSAY,
        "formula": base.FORMULA,
        "dreampy": getattr(dp, "__version__", "unknown"),
        "numpy": np.__version__,
        "n_genes": len(genes),
        "r_start": dict(zip(names, r_start.tolist(), strict=True)),
        "thresholds": {"GAP_TOL": base.GAP_TOL, "THETA_RTOL": base.THETA_RTOL,
                       "THETA_ZERO": base.THETA_ZERO, "LOW_DF_BELOW": LOW_DF_BELOW},
        "groups": genes["group"].value_counts().to_dict(),
        "n_fits_whose_given_start_was_not_the_start_used": n_moved,
    }  # fmt: skip
    (args.out / "pb_starts_run_info.json").write_text(json.dumps(info, indent=2) + "\n")

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\nGenes by group (the point of 'own' against R's point):")
        print(genes["group"].value_counts().to_string())
        print("\nWhere each configuration ends, by group:")
        columns = ["group", "n_genes", "configuration", "ends_at_r_point", "ends_at_own_point",
                   "ends_at_both", "ends_elsewhere", "lower_than_own", "would_be_set_aside"]  # fmt: skip
        print(summary[columns].to_string(index=False))
    print(f"\nA start given and not used as given: {n_moved} fit(s).")
    print(f"Written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
