"""
How far REML biases the variance-explained table, against ML: a simulation.

Run from the repository root, after build_tutorial_weight_bank.py:

    python validation/python/simulate_reml_variance_fractions.py --jobs -1

The grid is 24 cells: n = 20, 50 or 150 samples, in donors of 5 (4, 10 or 30
donors); 1 or 3 fixed-effect covariates; one random intercept (donor) or two
(donor and batch, 4 batches); unweighted, or with empirical weights. Each cell
has 100 simulated genes with one design, fitted by fit_models by REML and by
ML (ddf=None), then dp.variance_explained, with fractions and without.

The truth. The covariates are drawn from a standard normal, once per cell, and
carry a fixed share of 0.2 of a total of 1, divided equally between them; the
donor intercept 0.3 (one random effect) or donor 0.2 and batch 0.1 (two); the
residual 0.5. A sample's error variance is sigma^2 / w, with w the gene's
weights rescaled to mean 1, or one. Each gene's true table is the table's own
rule at the true coefficients, random-effect variances and residual variance,
with the gene's weights: the fixed part then depends on the cell's covariates
and the gene's weights as the estimate does, and the error of an estimate is
the estimator's alone.

Batches are assigned cyclically: sample j of donor d is in batch (d + j) mod 4,
so with 5 samples a donor has one batch twice.

The weights. Each weighted gene takes the weights of one gene of the bank, at
random, resampled over samples with replacement to n, rescaled to mean 1.

At the optimum. For each fit that is usable (SUCCESS or BOUNDARY), dreampy's
criterion at the fit's theta is compared with a reference: with one random
intercept, the best of a grid of 50 values of theta (0 and 49 between 1e-3
and 50 on a log scale), polished by a bounded search between its neighbours;
with two, the best of a 15 by 15 grid (0 and 14 between 1e-3 and 30), polished
by L-BFGS-B from it, and of a refit by fit_lmm with boundary_check="two_start".
A fit is at the optimum when its criterion is within 1e-6 of the reference.

Writes, under --out (default validation/data/simulation/reml_variance_fractions):

    genes.csv           one row per cell, gene, estimator, kind (component or
                        fraction) and column: truth, estimate, error, the fit's
                        status, its gap to the reference (git-ignored)
    counts.csv          per cell and estimator: genes, SUCCESS, BOUNDARY,
                        FAILED, LOW_DF, usable fits not at the optimum, fits
                        whose criterion could not be computed
    summary_own.csv     per cell, estimator, kind and column, over that
                        estimator's usable fits, and over those at the optimum:
                        genes, mean signed error, its standard error, root mean
                        squared error, minimum detectable bias (2.8 standard
                        errors)
    summary_paired.csv  per cell, kind and column, over the genes both
                        estimators fitted, and those at the optimum under both:
                        genes, each estimator's mean error, and REML minus ML
                        with its standard error and minimum detectable bias
    run_info.json       settings, seeds, the bank's checksums, versions, and
                        the seconds of each cell

The column "fixed" is the sum of the covariates' columns, the fixed share.

Refuses an output folder that holds a summary unless --overwrite is given.
Stops if the bank's files do not match its manifest's checksums, or if the
bank has no usable weights. --cells runs some cells only, by number (1 to 24,
in the order of the grid); --genes-per-cell changes the 100 genes, for a check.
"""

import argparse
import hashlib
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

import dreampy as dp
from dreampy import fitting
from dreampy.variance_partition import _components

SEED = 11
GENES_PER_CELL = 100
SAMPLE_SIZES = (20, 50, 150)
N_COVARIATES = (1, 3)
N_RANDOM = (1, 2)
WEIGHTED = (False, True)
SAMPLES_PER_DONOR = 5
N_BATCHES = 4

FIXED_SHARE = 0.2
RESIDUAL = 0.5
RANDOM = {1: {"donor": 0.3}, 2: {"donor": 0.2, "batch": 0.1}}
INTERCEPT = 5.0

GAP_TOLERANCE = 1e-6
GRID_ONE = np.concatenate([[0.0], np.geomspace(1e-3, 50.0, 49)])
GRID_TWO = np.concatenate([[0.0], np.geomspace(1e-3, 30.0, 14)])
USABLE = {int(dp.FitStatus.SUCCESS), int(dp.FitStatus.BOUNDARY)}
ESTIMATORS = {"REML": True, "ML": False}

DEFAULT_BANK = Path("validation") / "data" / "simulation" / "weight_bank"
DEFAULT_OUT = Path("validation") / "data" / "simulation" / "reml_variance_fractions"


# =============================================================================
# The grid and the bank
# =============================================================================


def grid():
    """The 24 cells, numbered from 1, in a fixed order."""
    cells = []
    for number, (n, k, n_random, weighted) in enumerate(
        itertools.product(SAMPLE_SIZES, N_COVARIATES, N_RANDOM, WEIGHTED), start=1
    ):
        cells.append({"cell": number, "n": n, "k": k, "n_random": n_random, "weighted": weighted})
    return cells


def read_bank(folder: Path) -> list[np.ndarray]:
    """Every gene's weights in the bank, checked against the manifest's checksums."""
    manifest_path = folder / "manifest.csv"
    if not manifest_path.exists():
        sys.exit(f"Not found: {manifest_path}. Run build_tutorial_weight_bank.py first.")
    manifest = pd.read_csv(manifest_path)
    rows = []
    for entry in manifest.itertuples():
        path = folder / entry.file
        if not path.exists():
            sys.exit(f"Not found: {path}, which the manifest lists.")
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest != entry.md5:
            sys.exit(f"{path}: MD5 {digest}, where the manifest has {entry.md5}.")
        weights = pd.read_csv(path, index_col=0).to_numpy(dtype=np.float64)
        ok = np.all(np.isfinite(weights), axis=1) & np.all(weights > 0, axis=1)
        rows.extend(weights[ok])
    if not rows:
        sys.exit("The bank has no gene with weights that are all positive and finite.")
    return rows


# =============================================================================
# One cell's design and genes
# =============================================================================


def design(cell, rng):
    n, k = cell["n"], cell["k"]
    n_donors = n // SAMPLES_PER_DONOR
    donor = np.repeat(np.arange(n_donors), SAMPLES_PER_DONOR)
    position = np.tile(np.arange(SAMPLES_PER_DONOR), n_donors)
    batch = (donor + position) % N_BATCHES
    covariates = rng.standard_normal((n, k))
    names = [f"x{j + 1}" for j in range(k)]
    metadata = pd.DataFrame(covariates, columns=names)
    metadata["donor"] = [f"d{d + 1:02d}" for d in donor]
    metadata["batch"] = [f"b{b + 1}" for b in batch]
    metadata.index = [f"s{i + 1:03d}" for i in range(n)]
    groupings = list(RANDOM[cell["n_random"]])
    formula = "~ " + " + ".join(names) + "".join(f" + (1|{g})" for g in groupings)
    X = np.column_stack([np.ones(n), covariates])
    beta = np.concatenate([[INTERCEPT], np.full(k, np.sqrt(FIXED_SHARE / k))])
    indices = {"donor": donor, "batch": batch}
    Z = np.column_stack([np.eye(int(indices[g].max()) + 1)[indices[g]] for g in groupings])
    block_sizes = [int(indices[g].max()) + 1 for g in groupings]
    return {
        "metadata": metadata,
        "formula": formula,
        "names": names,
        "groupings": groupings,
        "X": X,
        "beta": beta,
        "Z": Z,
        "block_sizes": block_sizes,
        "indices": indices,
    }


def genes(cell, d, bank, rng, n_genes):
    """Response and weights, genes by samples; weights are ones when unweighted."""
    n = cell["n"]
    Y = np.empty((n_genes, n))
    W = np.ones((n_genes, n))
    fixed = d["X"] @ d["beta"]
    for i in range(n_genes):
        if cell["weighted"]:
            row = bank[int(rng.integers(len(bank)))]
            w = rng.choice(row, size=n, replace=True)
            W[i] = w / w.mean()
        y = fixed.copy()
        for g in d["groupings"]:
            levels = int(d["indices"][g].max()) + 1
            y += rng.normal(0.0, np.sqrt(RANDOM[cell["n_random"]][g]), size=levels)[d["indices"][g]]
        y += rng.normal(0.0, np.sqrt(RESIDUAL / W[i]))
        Y[i] = y
    return Y, W


def truth(cell, d, w):
    """The table's rule at the true parameters: components and fractions."""
    order = sorted(RANDOM[cell["n_random"]])
    components = _components(
        d["X"],
        d["beta"],
        np.sqrt(RESIDUAL),
        w if cell["weighted"] else None,
        mixed=True,
        fixed_columns=[[j + 1] for j in range(cell["k"])],
        sigma_u=[np.sqrt(RANDOM[cell["n_random"]][g]) for g in order],
    )
    return components, components / components.sum()


# =============================================================================
# At the optimum
# =============================================================================


def deviance(theta, y, d, w, reml):
    try:
        result = fitting.profile_loglik(
            np.asarray(theta, dtype=float), y, d["X"], d["Z"], w, d["block_sizes"], reml=reml
        )
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return np.inf
    value = float(result.deviance)
    return value if np.isfinite(value) else np.inf


def reference(y, d, w, reml):
    """The lowest criterion found by the reference search."""
    if len(d["groupings"]) == 1:
        values = [deviance([t], y, d, w, reml) for t in GRID_ONE]
        best = int(np.argmin(values))
        low = GRID_ONE[max(best - 1, 0)]
        high = GRID_ONE[min(best + 1, len(GRID_ONE) - 1)]
        candidates = [values[best]]
        if high > low:
            polished = minimize_scalar(
                lambda t: deviance([t], y, d, w, reml),
                bounds=(low, high),
                method="bounded",
                options={"xatol": 1e-10},
            )
            candidates.append(float(polished.fun))
        return min(candidates)
    pairs = list(itertools.product(GRID_TWO, GRID_TWO))
    values = [deviance(p, y, d, w, reml) for p in pairs]
    best = pairs[int(np.argmin(values))]
    candidates = [min(values)]
    polished = minimize(
        lambda t: deviance(t, y, d, w, reml),
        x0=np.asarray(best),
        method="L-BFGS-B",
        bounds=[(0.0, None)] * 2,
    )
    candidates.append(float(polished.fun))
    try:
        refit = fitting.fit_lmm(
            y,
            d["X"],
            d["Z"],
            d["block_sizes"],
            weights=w,
            re_names=d["groupings"],
            reml=reml,
            boundary_check="two_start",
        )
        candidates.append(deviance(refit.theta, y, d, w, reml))
    except (np.linalg.LinAlgError, ValueError, FloatingPointError, RuntimeError):
        pass
    return min(candidates)


# =============================================================================
# Summaries
# =============================================================================


def describe(errors: pd.Series) -> dict:
    errors = errors.dropna()
    n = len(errors)
    mean = errors.mean() if n else np.nan
    se = errors.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    rmse = np.sqrt((errors**2).mean()) if n else np.nan
    return {"genes": n, "mean_error": mean, "se": se, "rmse": rmse, "mdb": 2.8 * se}


def summaries(long: pd.DataFrame):
    keys = ["cell", "n", "k", "n_random", "weighted"]
    own = []
    for subset, mask in (("usable", long["usable"]), ("at_optimum", long["at_optimum"])):
        chosen = long[mask]
        for group, rows in chosen.groupby([*keys, "estimator", "kind", "column"], sort=False):
            own.append(
                {
                    **dict(zip([*keys, "estimator", "kind", "column"], group, strict=True)),
                    "subset": subset,
                    **describe(rows["error"]),
                }
            )
    paired = []
    index = [*keys, "gene", "kind", "column"]
    reml = long[long["estimator"] == "REML"].set_index(index)
    ml = long[long["estimator"] == "ML"].set_index(index)
    both = reml.join(ml, lsuffix="_reml", rsuffix="_ml", how="inner")
    for subset, flag in (("usable", "usable"), ("at_optimum", "at_optimum")):
        chosen = both[both[f"{flag}_reml"] & both[f"{flag}_ml"]].reset_index()
        for group, rows in chosen.groupby([*keys, "kind", "column"], sort=False):
            difference = describe(rows["estimate_reml"] - rows["estimate_ml"])
            paired.append(
                {
                    **dict(zip([*keys, "kind", "column"], group, strict=True)),
                    "subset": subset,
                    "genes": difference["genes"],
                    "mean_error_reml": rows["error_reml"].mean(),
                    "mean_error_ml": rows["error_ml"].mean(),
                    "reml_minus_ml": difference["mean_error"],
                    "se": difference["se"],
                    "mdb": difference["mdb"],
                }
            )
    return pd.DataFrame(own), pd.DataFrame(paired)


# =============================================================================
# The run
# =============================================================================


def run_cell(cell, bank, seed, n_genes, jobs):
    rng = np.random.default_rng(seed)
    d = design(cell, rng)
    Y, W = genes(cell, d, bank, rng, n_genes)
    gene_names = np.array([f"g{i + 1:03d}" for i in range(n_genes)])
    columns = [*sorted(d["groupings"]), *d["names"], "Residuals"]
    truths = [truth(cell, d, W[i]) for i in range(n_genes)]

    long_rows, counts = [], []
    for estimator, reml in ESTIMATORS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = dp.fit_models(
                Y,
                d["formula"],
                d["metadata"],
                weights=W if cell["weighted"] else None,
                gene_names=gene_names,
                reml=reml,
                ddf=None,
                n_jobs=jobs,
            )
        if not np.array_equal(np.asarray(fit.design_matrix), d["X"]):
            sys.exit(f"Cell {cell['cell']}: the fit's design is not the simulated one.")
        tables = {
            "component": dp.variance_explained(fit, fractions=False),
            "fraction": dp.variance_explained(fit, fractions=True),
        }
        if list(tables["component"].columns[:-1]) != columns:
            sys.exit(
                f"Cell {cell['cell']}: the table's columns are {list(tables['component'].columns)}."
            )
        status = np.asarray(fit.fit_status, dtype=int)
        n_not_at, n_no_criterion = 0, 0
        for i, gene in enumerate(gene_names):
            usable = int(status[i]) in USABLE
            gap = np.nan
            if usable:
                theta = [fit.theta[g][i] for g in d["groupings"]]
                at_fit = deviance(theta, Y[i], d, W[i], reml)
                best = reference(Y[i], d, W[i], reml)
                gap = at_fit - best if np.isfinite(at_fit) and np.isfinite(best) else np.nan
                if not np.isfinite(gap):
                    n_no_criterion += 1
                elif gap > GAP_TOLERANCE:
                    n_not_at += 1
            at_optimum = bool(usable and np.isfinite(gap) and gap <= GAP_TOLERANCE)
            for kind, position in (("component", 0), ("fraction", 1)):
                true_values = dict(zip(columns, truths[i][position], strict=True))
                true_values["fixed"] = sum(true_values[x] for x in d["names"])
                row = tables[kind].loc[gene]
                estimates = {c: float(row[c]) for c in columns}
                estimates["fixed"] = sum(estimates[x] for x in d["names"])
                for column, true_value in true_values.items():
                    long_rows.append(
                        {
                            **{
                                key: cell[key] for key in ("cell", "n", "k", "n_random", "weighted")
                            },
                            "gene": gene,
                            "estimator": estimator,
                            "status": dp.FitStatus(int(status[i])).name,
                            "usable": usable,
                            "gap": gap,
                            "at_optimum": at_optimum,
                            "kind": kind,
                            "column": column,
                            "truth": true_value,
                            "estimate": estimates[column],
                            "error": estimates[column] - true_value if usable else np.nan,
                        }
                    )
        counts.append(
            {
                **{key: cell[key] for key in ("cell", "n", "k", "n_random", "weighted")},
                "estimator": estimator,
                "genes": n_genes,
                **{
                    s.name: int((status == int(s)).sum())
                    for s in (
                        dp.FitStatus.SUCCESS,
                        dp.FitStatus.BOUNDARY,
                        dp.FitStatus.FAILED,
                        dp.FitStatus.LOW_DF,
                    )
                },
                "not_at_optimum": n_not_at,
                "no_criterion": n_no_criterion,
            }
        )
    return long_rows, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--genes-per-cell", type=int, default=GENES_PER_CELL)
    parser.add_argument("--cells", type=str, default="", help="Cell numbers, e.g. 1,5,24")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.genes_per_cell < 2:
        sys.exit("--genes-per-cell must be at least 2, for a standard error.")
    cells = grid()
    if args.cells:
        try:
            wanted = {int(c) for c in args.cells.split(",") if c.strip()}
        except ValueError:
            sys.exit(f"--cells takes numbers separated by commas; got {args.cells!r}.")
        unknown = wanted - {c["cell"] for c in cells}
        if unknown:
            sys.exit(f"No cell numbered {sorted(unknown)}; the cells are 1 to {len(cells)}.")
        chosen = [c for c in cells if c["cell"] in wanted]
    else:
        chosen = cells
    if (args.out / "summary_own.csv").exists() and not args.overwrite:
        sys.exit(f"{args.out} holds a summary already; pass --overwrite to write over it.")

    bank = read_bank(args.bank) if any(c["weighted"] for c in chosen) else []
    seeds = np.random.SeedSequence(SEED).spawn(len(cells))

    long_rows, counts, seconds = [], [], {}
    for cell in chosen:
        start = time.perf_counter()
        rows, cell_counts = run_cell(
            cell, bank, seeds[cell["cell"] - 1], args.genes_per_cell, args.jobs
        )
        long_rows.extend(rows)
        counts.extend(cell_counts)
        seconds[cell["cell"]] = round(time.perf_counter() - start, 1)
        print(f"cell {cell['cell']:2d} of {len(cells)}: {seconds[cell['cell']]} s", flush=True)

    long = pd.DataFrame(long_rows)
    own, paired = summaries(long)
    args.out.mkdir(parents=True, exist_ok=True)
    long.to_csv(args.out / "genes.csv", index=False, float_format="%.10g")
    pd.DataFrame(counts).to_csv(args.out / "counts.csv", index=False)
    own.to_csv(args.out / "summary_own.csv", index=False, float_format="%.6g")
    paired.to_csv(args.out / "summary_paired.csv", index=False, float_format="%.6g")

    import scipy

    bank_manifest = (
        pd.read_csv(args.bank / "manifest.csv")[["file", "md5"]].to_dict("records") if bank else []
    )
    info = {
        "seed": SEED,
        "genes_per_cell": args.genes_per_cell,
        "cells_run": [c["cell"] for c in chosen],
        "grid": cells,
        "truth": {
            "fixed_share": FIXED_SHARE,
            "residual": RESIDUAL,
            "random": {str(k): v for k, v in RANDOM.items()},
            "samples_per_donor": SAMPLES_PER_DONOR,
            "batches": N_BATCHES,
        },
        "gap_tolerance": GAP_TOLERANCE,
        "bank": bank_manifest,
        "bank_genes": len(bank),
        "fit": {"ddf": None, "jobs": args.jobs},
        "versions": {
            "dreampy": dp.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "seconds": seconds,
    }
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(pd.DataFrame(counts).to_string(index=False))
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
