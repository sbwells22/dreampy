"""
probe_perez2022_weights.py — where dreampy's precision weights part from R's.

dreampy's weights differ from R's on the plasmablast (PB), pDC and Prolif
assays of Perez 2022; B, whose weights agree, is a baseline. A weight is made
in three steps: a first fit of every gene by maximum likelihood (ML), a lowess
trend of the square root of each fit's residual standard deviation against
the gene's mean, and the trend read off at each fitted value. R's result of
each step is in validation/data/perez2022/weights_diagnosis/, written by
validation/R/voom_trend_perez2022.R. This script makes dreampy's, from the
same inputs, and compares them step by step.

The inputs, the same for both programs: R's log2 counts per million (CPM) and
effective library sizes from the stored reference (r_ref/), which the R run
reproduced to 5e-14, and the sample metadata from weights_inputs/. dreampy's
weights are made by estimate_weights in array mode, as the validation makes
them: ML, span 0.5, restart and the step boundary check.

What is compared, for each assay
--------------------------------
  The inputs. If the counts files of weights_inputs/ are present, dreampy's
      own TMM factors and log2 CPM, made from the counts, against R's. A
      report: the weights below are made from R's log2 CPM either way.

  1. The first fit, gene by gene: the mean, sigma, theta and the fitted
     values; whether dreampy kept the gene in its trend (it keeps a gene
     whose fit converged with a sigma above zero; R keeps every gene it
     returned). Where the two fits differ, dreampy's ML criterion is
     evaluated at both programs' theta, so that a fit that stopped at
     another point can be told from a different function: each gene is
     given a class, as the 0.2.0 probe gives one.

  2. The trend: the points of each program, and dreampy's lowess run on R's
     own points against R's line.

  3. Reading the trend: dreampy's interpolation run on R's line at R's
     fitted values, against R's weights. R reads the line with
     approxfun(rule = 2), which averages the y of tied x; dreampy with
     scipy's interp1d. The tied x of each line are counted.

  Hybrids: the weights made with one part of dreampy's in place of R's,
  each against R's weights:
     rline_pyfit       R's line at dreampy's fitted values
     pyline_rfit       dreampy's line at R's fitted values
     rpoints_rfit      dreampy's lowess of R's points, at R's fitted values
     interp_only       dreampy's interpolation of R's line at R's fitted values
     dreampy           dreampy's weights, all three steps its own

  The gates. The two comparisons of the validation that fail on a share of
  genes, the intercept's moderated t-statistics in pDC and the p-values of
  sle in Prolif, are computed again for every assay and both coefficients:
  fit_models and ebayes on R's log2 CPM, once with R's stored weights and
  once with dreampy's, each against the stored reference's eBayes file, at
  the validation's tolerances. Reported, not gated.

The script stops, with exit status 2, only when an input is broken: a file
missing; the genes or samples of R's files not the same, in order; R's line,
read off at R's fitted values as approxfun reads it, not giving back R's
weights within 1e-10; or this script's copy of dreampy's interpolation not
giving back dreampy's own weights within 1e-12. Everything else is reported.

Outputs, in the output folder (default validation/data/perez2022/weights_diagnosis/):
  py_<assay>_genes.csv     one row per gene: both first fits, the class, the
                           trend points, and each hybrid's largest relative
                           difference from R's weights. Git-ignored.
  py_probe_summary.csv     assay, key, value: the counts and differences of
                           every step, the gates and the settings. Tracked.

Usage, from the repository root:

    python validation/python/probe_perez2022_weights.py
    python validation/python/probe_perez2022_weights.py --assays PB pDC --jobs 4
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

import dreampy as dp
from dreampy.preprocessing import lowess_smooth

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_perez_pb_at_r_inputs as base

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "validation" / "data" / "perez2022"
R_DIR = DATA_DIR / "weights_diagnosis"
REF_DIR = DATA_DIR / "r_ref"
INPUT_DIR = DATA_DIR / "weights_inputs"

ASSAYS = ["B", "PB", "pDC", "Prolif"]
FORMULA = "~ sle + (1 | donor_id) + (1 | Processing_Cohort)"
GROUPING = ["donor_id", "Processing_Cohort"]
COEFFICIENTS = ["(Intercept)", "sle"]  # the same names in dreampy and in R

# As validate_perez2022.py makes the weights and the final fit.
SPAN = 0.5
FIT_SETTINGS = dict(restart=True, boundary_check="step")

# The validation's gates on the moderated t-statistics and the p-values.
GATES = {
    "t": dict(corr_min=0.999, atol=0.05, frac_max=0.01),
    "p": dict(corr_min=0.999, atol=1e-3, frac_max=0.01),
}

# The checks of broken inputs.
TOL_R_WEIGHTS = 1e-10  # R's line at R's fitted values against R's weights
TOL_COPY = 1e-12  # this script's interpolation against dreampy's own weights

# The relative differences that are counted.
COUNTED = (1e-6, 1e-2)


class ProbeError(Exception):
    """An input is missing or broken."""


# =============================================================================
# Reading
# =============================================================================


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise ProbeError(f"{path} was not found.")
    return pd.read_csv(path, **kwargs)


def read_matrix(path: Path) -> pd.DataFrame:
    """A genes-by-samples file with the genes in its first column."""
    table = read_csv(path, index_col=0)
    table.index = table.index.astype(str)
    table.columns = table.columns.astype(str)
    if table.index.duplicated().any():
        raise ProbeError(f"{path} names a gene twice.")
    values = table.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ProbeError(f"{path} has a value that is not finite.")
    return table


def load(assay: str, r_dir: Path, ref_dir: Path, input_dir: Path) -> dict:
    """Every input of one assay, checked for agreement of genes and samples."""
    r_weights = read_matrix(r_dir / f"{assay}_weights.csv")
    genes = list(r_weights.index)
    samples = list(r_weights.columns)
    if (r_weights.to_numpy() <= 0).any():
        raise ProbeError(f"{assay}: R's weights file has a weight that is not positive.")

    fitted = read_matrix(r_dir / f"{assay}_fitted.csv")
    log2cpm = read_matrix(ref_dir / f"{assay}_ref_log2cpm.csv")
    stored = read_matrix(ref_dir / f"{assay}_ref_voom_weights.csv")
    for name, table in (("fitted values", fitted), ("log2 CPM", log2cpm),
                        ("stored weights", stored)):  # fmt: skip
        if list(table.index) != genes:
            raise ProbeError(f"{assay}: the genes of R's {name} are not those of its weights.")
        if list(table.columns) != samples:
            raise ProbeError(f"{assay}: the samples of R's {name} are not those of its weights.")

    first = read_csv(r_dir / f"{assay}_first_fit.csv", dtype={"gene": str})
    needed = ["gene", "amean", "sigma", "is_singular", *[f"theta_{g}" for g in GROUPING]]
    missing = [c for c in needed if c not in first.columns]
    if missing:
        raise ProbeError(f"{assay}: R's first-fit file has no column(s) {missing}.")
    if list(first["gene"]) != genes:
        raise ProbeError(f"{assay}: the genes of R's first fits are not those of its weights.")
    first = first.set_index("gene")

    xy = read_csv(r_dir / f"{assay}_voom_xy.csv", dtype={"gene": str})
    line = read_csv(r_dir / f"{assay}_voom_line.csv")
    for name, table, columns in (("trend points", xy, ["gene", "x", "y"]),
                                 ("trend line", line, ["x", "y"])):  # fmt: skip
        absent = [c for c in columns if c not in table.columns]
        if absent:
            raise ProbeError(f"{assay}: R's {name} file has no column(s) {absent}.")
        if not np.all(np.isfinite(table[["x", "y"]].to_numpy(dtype=float))):
            raise ProbeError(f"{assay}: R's {name} have a value that is missing or not finite.")
    if sorted(xy["gene"]) != sorted(genes):
        raise ProbeError(f"{assay}: R's trend points are not one for each gene it returned.")
    if len(line) != len(xy):
        raise ProbeError(f"{assay}: R's line has {len(line)} points and its trend {len(xy)}.")
    if np.any(np.diff(line["x"].to_numpy(dtype=float)) < 0):
        raise ProbeError(f"{assay}: R's line is not sorted by x.")

    tmm = read_csv(ref_dir / f"{assay}_ref_tmm_factors.csv", dtype={"sample_id": str})
    if list(tmm["sample_id"]) != samples:
        raise ProbeError(
            f"{assay}: the samples of the stored factors are not those of R's weights."
        )
    effective = tmm["effective_lib_size"].to_numpy(dtype=float)
    if not (np.all(np.isfinite(effective)) and np.all(effective > 0)):
        raise ProbeError(f"{assay}: an effective library size is not positive and finite.")

    metadata = read_csv(input_dir / f"{assay}_metadata.csv",
                        dtype={"sample_id": str, "donor_id": str, "Processing_Cohort": str})  # fmt: skip
    if list(metadata["sample_id"]) != samples:
        raise ProbeError(f"{assay}: the samples of the metadata are not those of R's weights.")
    metadata = metadata.set_index("sample_id")[["sle", *GROUPING]]
    if metadata.isna().any().any():
        raise ProbeError(f"{assay}: the metadata has a missing value.")
    metadata["sle"] = metadata["sle"].astype(int)

    ebayes = read_csv(ref_dir / f"{assay}_ref_ebayes.csv", dtype={"gene": str})
    if "gene" not in ebayes.columns or ebayes["gene"].duplicated().any():
        raise ProbeError(f"{assay}: the stored eBayes file has no unique gene column.")

    counts_path = input_dir / f"{assay}_counts.csv"
    counts = read_matrix(counts_path) if counts_path.exists() else None
    if counts is not None and list(counts.columns) != samples:
        raise ProbeError(
            f"{assay}: the samples of the exported counts are not those of R's weights."
        )

    return {
        "assay": assay,
        "genes": genes,
        "samples": samples,
        "r_weights": r_weights.to_numpy(dtype=float),
        "r_fitted": fitted.to_numpy(dtype=float),
        "log2cpm": log2cpm.to_numpy(dtype=float),
        "stored_weights": stored,
        "r_first": first,
        "r_xy": xy.set_index("gene").loc[genes],
        "r_line_x": line["x"].to_numpy(dtype=float),
        "r_line_y": line["y"].to_numpy(dtype=float),
        "tmm": tmm,
        "effective": effective,
        "metadata": metadata,
        "ebayes": ebayes.set_index("gene"),
        "counts": counts,
    }


# =============================================================================
# The steps of the weights
# =============================================================================


def interpolate_as_r(line_x, line_y, x):
    """approxfun(line, rule = 2): tied x averaged, the ends held."""
    unique_x, inverse = np.unique(line_x, return_inverse=True)
    sums = np.bincount(inverse, weights=line_y)
    counts = np.bincount(inverse)
    return np.interp(x, unique_x, sums / counts)


def interpolate_as_dreampy(line_x, line_y, x):
    """dreampy's reading of the line, as estimate_weights does it at this commit."""
    f_interp = interp1d(
        line_x, line_y, kind="linear", bounds_error=False, fill_value=(line_y[0], line_y[-1])
    )
    return f_interp(x)


def weights_from(line_x, line_y, fitted, effective, interpolate):
    """1 / trend(fitted log count)^4, as both programs compute it."""
    fitted_count = 1e-6 * (2.0**fitted) * (effective + 1)[np.newaxis, :]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return 1.0 / interpolate(line_x, line_y, np.log2(fitted_count)) ** 4


def relative_difference(a, b):
    """|a - b| / |b|, elementwise."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(a - b) / np.abs(b)


def per_gene_max(matrix):
    """The largest finite value of each row, NaN for a row with none."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(np.where(np.isfinite(matrix), matrix, np.nan), axis=1)


def n_tied(x) -> int:
    """How many values of x repeat an earlier one."""
    return int(len(x) - len(np.unique(x)))


# =============================================================================
# One assay
# =============================================================================


def dreampy_weights(inputs: dict, jobs: int):
    """estimate_weights on R's log2 CPM, as the validation calls it."""
    counts = None
    if inputs["counts"] is not None:
        counts = inputs["counts"].loc[inputs["genes"]].to_numpy(dtype=float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        weights, info = dp.estimate_weights(
            inputs["log2cpm"],
            FORMULA,
            inputs["metadata"],
            lib_size=inputs["effective"],
            norm_factors=np.ones(len(inputs["samples"])),
            counts=counts,
            span=SPAN,
            reml=False,
            n_jobs=jobs,
            **FIT_SETTINGS,
        )
    if not info:
        raise ProbeError(f"{inputs['assay']}: estimate_weights fitted no trend: too few genes.")
    return weights, info, [str(w.message) for w in caught]


def input_parity(inputs: dict) -> dict:
    """dreampy's own TMM factors and log2 CPM from the exported counts, against R's."""
    if inputs["counts"] is None:
        return {"counts_files_present": False}
    # As edgeR's DGEList(remove.zeros = TRUE): a gene with no count in any
    # sample is dropped before the factors, since the reference sample is
    # chosen from a quantile over the genes.
    table = inputs["counts"]
    table = table.loc[table.to_numpy(dtype=float).sum(axis=1) > 0]
    counts = table.to_numpy(dtype=float)
    lib_size = counts.sum(axis=0)
    factors = np.asarray(dp.compute_tmm_factors(counts, lib_size=lib_size), dtype=float)
    kept = table.index.get_indexer(inputs["genes"])
    if (kept < 0).any():
        return {"counts_files_present": True, "note": "a gene of R's is not in the counts"}
    own = dp.log2cpm(counts[kept], lib_size=lib_size, norm_factors=factors)
    r_factors = inputs["tmm"]["norm_factors"].to_numpy(dtype=float)
    return {
        "counts_files_present": True,
        "norm_factors_max_rel_diff": float(np.max(relative_difference(factors, r_factors))),
        "effective_lib_size_max_rel_diff": float(
            np.max(relative_difference(lib_size * factors, inputs["effective"]))
        ),
        "log2cpm_max_abs_diff": float(np.max(np.abs(np.asarray(own) - inputs["log2cpm"]))),
    }


def first_fit_classes(inputs: dict, info: dict, design) -> pd.DataFrame:
    """Both programs' ML criterion at both thetas, for every gene."""
    names = list(design.grouping_names)
    X = np.asarray(design.X, dtype=float)
    Z = np.asarray(design.Z, dtype=float)
    block_sizes = list(design.block_sizes)
    ones = np.ones(len(inputs["samples"]))
    r_theta = inputs["r_first"][[f"theta_{g}" for g in names]].to_numpy(dtype=float)
    py_theta = (
        np.column_stack([info["theta"][g] for g in names])
        if info.get("theta")
        else np.full_like(r_theta, np.nan)
    )
    rows = []
    for i, gene in enumerate(inputs["genes"]):
        y = inputs["log2cpm"][i]
        at_r = base.criterion_at(r_theta[i], y, X, Z, ones, block_sizes, reml=False)
        at_py = base.criterion_at(py_theta[i], y, X, Z, ones, block_sizes, reml=False)
        r_sigma = float(inputs["r_first"]["sigma"].iloc[i])
        reproduced = (
            abs(at_r["sigma"] - r_sigma) / r_sigma
            if np.isfinite(at_r["sigma"]) and r_sigma > 0
            else np.nan
        )
        if at_r["error"]:
            label = "r_point_criterion_fails"
        elif not np.all(np.isfinite(py_theta[i])):
            label = "py_no_theta"
        elif at_py["error"]:
            label = "py_point_criterion_fails"
        else:
            label = base.class_by_gap(
                at_py["deviance"] - at_r["deviance"], base.thetas_agree(py_theta[i], r_theta[i])
            )
        row = {"gene": gene, "class": label, "gap": at_py["deviance"] - at_r["deviance"]}
        row["r_point_sigma_rel_diff"] = reproduced
        for j, g in enumerate(names):
            row[f"r_theta_{g}"] = r_theta[i, j]
            row[f"py_theta_{g}"] = py_theta[i, j]
        rows.append(row)
    return pd.DataFrame(rows).set_index("gene")


def gate_rows(inputs: dict, weights: np.ndarray, source: str, jobs: int) -> list[tuple]:
    """The validation's t and p comparisons, from a fit on R's log2 CPM with these weights."""
    assay = inputs["assay"]
    fit = dp.fit_models(
        inputs["log2cpm"],
        FORMULA,
        inputs["metadata"],
        weights=weights,
        gene_names=np.asarray(inputs["genes"]),
        assay_name=assay,
        reml=True,
        ddf="Satterthwaite",
        n_jobs=jobs,
        **FIT_SETTINGS,
    )
    fit_eb = dp.ebayes(fit)
    ref = inputs["ebayes"]
    genes = np.asarray(inputs["genes"])
    shared = [g for g in genes if g in ref.index]
    rows_of = {g: i for i, g in enumerate(genes)}
    idx = np.array([rows_of[g] for g in shared], dtype=int)
    out = []
    for c, coef in enumerate(fit_eb.coef_names):
        if coef not in COEFFICIENTS:
            continue
        for quantity, values in (("t", fit_eb.t), ("p", fit_eb.p_value)):
            column = f"{quantity}_{coef}"
            if column not in ref.columns:
                raise ProbeError(f"{assay}: the stored eBayes file has no column {column}.")
            py = np.asarray(values, dtype=float)[idx, c]
            r = ref.loc[shared, column].to_numpy(dtype=float)
            finite = np.isfinite(py) & np.isfinite(r)
            gate = GATES[quantity]
            n = int(finite.sum())
            share = float(np.mean(np.abs(py[finite] - r[finite]) > gate["atol"])) if n else np.nan
            corr = float(np.corrcoef(py[finite], r[finite])[0, 1]) if n > 1 else np.nan
            passes = bool(n and corr >= gate["corr_min"] and share <= gate["frac_max"])
            stem = f"gate_{source}_{quantity}_{coef}"
            out += [
                (f"{stem}_n_compared", n),
                (f"{stem}_share_past_atol", share),
                (f"{stem}_correlation", corr),
                (f"{stem}_would_pass", passes),
            ]
    return out


def probe_assay(inputs: dict, jobs: int) -> tuple[pd.DataFrame, list[tuple]]:
    assay = inputs["assay"]
    genes, effective = inputs["genes"], inputs["effective"]
    r_w, r_fit = inputs["r_weights"], inputs["r_fitted"]
    r_line_x, r_line_y = inputs["r_line_x"], inputs["r_line_y"]
    summary: list[tuple] = [("n_genes", len(genes)), ("n_samples", len(inputs["samples"]))]

    # The broken-input check: R's line, read as approxfun reads it, at R's
    # fitted values, gives back R's weights.
    w_check = weights_from(r_line_x, r_line_y, r_fit, effective, interpolate_as_r)
    check = float(np.max(relative_difference(w_check, r_w)))
    summary.append(("r_line_at_r_fitted_max_rel_diff_from_r_weights", check))
    if not check <= TOL_R_WEIGHTS:
        raise ProbeError(
            f"{assay}: R's line at R's fitted values gives R's weights only to {check:.2e}; "
            f"the R files do not belong together."
        )

    summary += list(input_parity(inputs).items())

    print(f"  {assay}: estimate_weights on {len(genes)} genes ...", flush=True)
    py_w, info, caught = dreampy_weights(inputs, jobs)
    summary.append(("estimate_weights_warnings", len(caught)))
    in_trend = ~np.asarray(info["no_weights"], dtype=bool)
    converged = np.asarray(info["converged"], dtype=bool)
    py_sigma = np.asarray(info["sigma"], dtype=float)
    py_amean = np.asarray(info["Amean"], dtype=float)
    py_fit = np.asarray(info["fitted_vals"], dtype=float)
    py_line_x = np.asarray(info["line"]["x"], dtype=float)
    py_line_y = np.asarray(info["line"]["y"], dtype=float)

    # This script's copy of dreampy's interpolation gives back dreampy's own weights.
    copy = weights_from(py_line_x, py_line_y, py_fit[in_trend], effective, interpolate_as_dreampy)
    copy_diff = float(np.max(relative_difference(copy, py_w[in_trend]))) if in_trend.any() else 0.0
    summary.append(("copy_of_dreampy_interpolation_max_rel_diff", copy_diff))
    if not copy_diff <= TOL_COPY:
        raise ProbeError(
            f"{assay}: this script's copy of dreampy's interpolation does not give back "
            f"dreampy's weights ({copy_diff:.2e}); the copy is out of date."
        )

    # -- 1. The first fit --
    r_first = inputs["r_first"]
    r_sigma = r_first["sigma"].to_numpy(dtype=float)
    r_amean = r_first["amean"].to_numpy(dtype=float)
    r_singular = r_first["is_singular"].astype(str).str.upper().eq("TRUE").to_numpy()
    sigma_rel = relative_difference(py_sigma, r_sigma)
    fitted_abs = per_gene_max(np.abs(py_fit - r_fit))
    excluded = ~in_trend
    print(f"  {assay}: the ML criterion at both points ...", flush=True)
    design = dp.build_design(FORMULA, inputs["metadata"])
    if sorted(design.grouping_names) != sorted(GROUPING):
        raise ProbeError(
            f"{assay}: the design has the random effects {list(design.grouping_names)}."
        )
    classes = first_fit_classes(inputs, info, design)

    r_x = inputs["r_xy"]["x"].to_numpy(dtype=float)
    summary += [
        ("n_r_singular_first_fits", int(r_singular.sum())),
        ("n_py_not_converged", int((~converged).sum())),
        ("n_py_sigma_not_positive", int(np.sum(~(np.isfinite(py_sigma) & (py_sigma > 0))))),
        ("n_py_excluded_from_trend", int(excluded.sum())),
        ("median_r_x_all", float(np.median(r_x))),
        ("median_r_x_excluded", float(np.median(r_x[excluded])) if excluded.any() else np.nan),
        ("share_of_excluded_in_lowest_tenth_of_r_x",
         float(np.mean(r_x[excluded] <= np.quantile(r_x, 0.1))) if excluded.any() else np.nan),
        ("amean_max_abs_diff", float(np.nanmax(np.abs(py_amean - r_amean)))),
        ("sigma_median_rel_diff", float(np.nanmedian(sigma_rel))),
        ("sigma_max_rel_diff", float(np.nanmax(sigma_rel))),
        *[(f"n_sigma_rel_diff_above_{t:g}", int(np.sum(sigma_rel > t))) for t in COUNTED],
        ("fitted_max_abs_diff", float(np.nanmax(fitted_abs))),
        ("r_point_sigma_max_rel_diff_from_r_sigma",
         float(np.nanmax(classes["r_point_sigma_rel_diff"]))),
    ]  # fmt: skip
    for label, n in classes["class"].value_counts().sort_index().items():
        summary.append((f"first_fit_class_{label}", int(n)))

    # -- 2. The trend --
    r_y = inputs["r_xy"]["y"].to_numpy(dtype=float)
    py_x = np.full(len(genes), np.nan)
    py_y = np.full(len(genes), np.nan)
    py_x[in_trend] = np.asarray(info["xy"]["x"], dtype=float)
    py_y[in_trend] = np.asarray(info["xy"]["y"], dtype=float)
    lowess_x, lowess_y = lowess_smooth(r_x, r_y, span=SPAN)
    lowess_x, lowess_y = np.asarray(lowess_x, dtype=float), np.asarray(lowess_y, dtype=float)
    same_x = len(lowess_x) == len(r_line_x) and np.array_equal(lowess_x, r_line_x)
    summary += [
        ("n_trend_points_r", len(r_x)),
        ("n_trend_points_py", int(in_trend.sum())),
        ("trend_x_max_abs_diff", float(np.nanmax(np.abs(py_x - r_x)))),
        ("trend_y_max_abs_diff", float(np.nanmax(np.abs(py_y - r_y)))),
        ("lowess_of_r_points_x_equal_to_r_line", same_x),
        ("lowess_of_r_points_y_max_abs_diff_from_r_line",
         float(np.max(np.abs(lowess_y - r_line_y))) if same_x else np.nan),
        ("r_line_tied_x", n_tied(r_line_x)),
        ("py_line_tied_x", n_tied(py_line_x)),
    ]  # fmt: skip

    # -- 3 and the hybrids: each against R's weights --
    variants = {
        "interp_only": weights_from(r_line_x, r_line_y, r_fit, effective, interpolate_as_dreampy),
        "rpoints_rfit": weights_from(lowess_x, lowess_y, r_fit, effective, interpolate_as_dreampy),
        "pyline_rfit": weights_from(py_line_x, py_line_y, r_fit, effective, interpolate_as_dreampy),
        "rline_pyfit": weights_from(r_line_x, r_line_y, py_fit, effective, interpolate_as_dreampy),
        "dreampy": py_w,
    }
    table = pd.DataFrame(
        {
            "r_amean": r_amean,
            "py_amean": py_amean,
            "r_sigma": r_sigma,
            "py_sigma": py_sigma,
            "sigma_rel_diff": sigma_rel,
            "r_singular": r_singular,
            "py_converged": converged,
            "py_in_trend": in_trend,
            "fitted_max_abs_diff": fitted_abs,
            "r_x": r_x,
            "r_y": r_y,
            "py_x": py_x,
            "py_y": py_y,
        },
        index=pd.Index(genes, name="gene"),
    ).join(classes)
    for name, w in variants.items():
        rel = relative_difference(w, r_w)
        gene_max = per_gene_max(rel)
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ratio = np.nanmedian(np.where(np.isfinite(w), w / r_w, np.nan), axis=1)
        table[f"w_{name}_max_rel_diff"] = gene_max
        table[f"w_{name}_median_ratio"] = ratio
        finite = rel[np.isfinite(rel)]
        summary += [
            (f"w_{name}_median_rel_diff", float(np.median(finite)) if finite.size else np.nan),
            (f"w_{name}_max_rel_diff", float(np.max(finite)) if finite.size else np.nan),
            (f"w_{name}_median_ratio", float(np.nanmedian(ratio))),
            (f"w_{name}_n_genes_without_weights", int(np.sum(~np.isfinite(w).all(axis=1)))),
            *[(f"w_{name}_n_genes_above_{t:g}", int(np.sum(gene_max > t))) for t in COUNTED],
        ]
    stored = inputs["stored_weights"].to_numpy(dtype=float)
    stored_rel = relative_difference(py_w, stored)
    stored_rel = stored_rel[np.isfinite(stored_rel)]
    summary += [
        ("w_dreampy_vs_stored_median_rel_diff", float(np.median(stored_rel))),
        ("w_dreampy_vs_stored_max_rel_diff", float(np.max(stored_rel))),
        ("w_r_vs_stored_max_rel_diff", float(np.max(relative_difference(r_w, stored)))),
    ]

    # -- The gates, with R's stored weights and with dreampy's --
    print(f"  {assay}: the final fits for the gates ...", flush=True)
    summary += gate_rows(inputs, stored, "r_stored_weights", jobs)
    summary += gate_rows(inputs, py_w, "dreampy_weights", jobs)
    return table, summary


# =============================================================================
# Main
# =============================================================================


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--assays", nargs="+", default=ASSAYS, help=f"default {' '.join(ASSAYS)}")
    parser.add_argument("--r-dir", type=Path, default=R_DIR)
    parser.add_argument("--ref-dir", type=Path, default=REF_DIR)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--out", type=Path, default=R_DIR)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)

    for assay in args.assays:
        try:
            base.check_assay_name(assay)
        except base.ProbeError as error:
            print(f"Nothing run. {error}", file=sys.stderr)
            return 2
    if args.jobs == 0:
        print("Nothing run. --jobs must not be 0.", file=sys.stderr)
        return 2

    rows = [
        ("all", "dreampy_version", dp.__version__),
        ("all", "numpy_version", np.__version__),
        ("all", "pandas_version", pd.__version__),
        ("all", "formula", FORMULA),
        ("all", "span", SPAN),
        ("all", "first_fit_estimator", "ML"),
        ("all", "fit_settings", ";".join(f"{k}={v}" for k, v in FIT_SETTINGS.items())),
        ("all", "tol_r_weights", TOL_R_WEIGHTS),
        ("all", "tol_copy", TOL_COPY),
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    for assay in args.assays:
        print(f"{assay}")
        try:
            inputs = load(assay, args.r_dir, args.ref_dir, args.input_dir)
            table, summary = probe_assay(inputs, args.jobs)
        except ProbeError as error:
            print(f"Stopped at {assay}, its files not written: {error}", file=sys.stderr)
            return 2
        table.to_csv(args.out / f"py_{assay}_genes.csv")
        rows += [(assay, key, value) for key, value in summary]
        for key in ("n_py_excluded_from_trend", "w_dreampy_median_ratio",
                    "w_interp_only_max_rel_diff", "w_rpoints_rfit_max_rel_diff"):  # fmt: skip
            print(f"    {key}: {dict(summary).get(key)}")

    summary_df = pd.DataFrame(rows, columns=["assay", "key", "value"])
    summary_df["value"] = [
        repr(float(v)) if isinstance(v, (float, np.floating)) else str(v)
        for v in summary_df["value"]
    ]
    summary_df.to_csv(args.out / "py_probe_summary.csv", index=False, lineterminator="\n")
    print(f"Wrote py_probe_summary.csv and {len(args.assays)} gene table(s) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
