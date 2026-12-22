"""
An assay of Perez 2022, fitted by dreampy at R's own inputs.

Written for the plasmablast assay (PB), which is the default; --assay names
another, such as pDC or Prolif, to find the genes behind a failing gate.

The plasmablast assay (PB) fails every gate of validate_perez2022.py. Two
things could be behind that: dreampy's weights differ from R's, and the two
optimisers stop at different points. This script takes the weights out of the
question. It gives dreampy R's own log2 counts per million and R's own
weights, fits the validation's model, and judges each gene on the fitting
criterion, so that what still differs from R is the optimiser alone.

It is a diagnostic, not a test: differences are expected and nothing is gated
but the inputs.

What it does
------------
  1. Reads R's log2 CPM, weights and fits for the assay, and the metadata of
     its samples.
  2. Fits ``~ sle + (1 | donor_id) + (1 | Processing_Cohort)`` by REML, with
     Satterthwaite degrees of freedom, twice: with no bound on theta, which is
     dreampy's default, and with theta_upper=100, the bound of 0.1.2.
  3. Takes R's theta for each random effect as sqrt(varComp) / sigma.
  4. Checks the inputs. dreampy's criterion, evaluated at R's theta on R's
     arrays, must give back R's sigma and coefficients. Where it does, the two
     programs minimise the same function of the same data. A gene where it
     does not is labelled and kept. If more than MAX_SHARE_NOT_REPRODUCED of
     R's genes fail the check, the inputs or the encoding are wrong: the
     tables are written and the script exits with an error.
  5. Compares the REML criterion at dreampy's theta with the criterion at R's
     theta and gives each gene one class.
  6. For the genes at the same point, compares sigma, the coefficients, the
     unscaled standard deviations and the degrees of freedom with R's.
  7. Fits again, one at a time, the genes dreampy set aside or failed, whose
     thetas the fit object does not keep, and says where each stands against
     R's point (the columns that begin with ``refit_``). A sample of ordinary
     genes is fitted the same way first, to show that this gives back what
     fit_models gave.

Classes of a gene R has
-----------------------
  same_point                  criterion within GAP_TOL, thetas within THETA_RTOL
  same_value_different_theta  criterion within GAP_TOL, thetas apart
  dreampy_lower               dreampy's criterion lower by more than GAP_TOL
  r_lower                     R's criterion lower by more than GAP_TOL
  py_low_df                   dreampy set the fit aside: under one residual
                              degree of freedom
  py_failed                   dreampy has no fit
  r_point_cholesky_fail       the criterion cannot be evaluated at R's theta
  r_point_not_reproduced      at R's theta the criterion does not give back
                              R's sigma and coefficients
  py_point_cholesky_fail      the criterion cannot be evaluated at dreampy's
                              own theta: a fault of the package or this script
  py_point_not_reproduced     at dreampy's own theta the criterion does not
                              give back the fit: likewise a fault

A gene dreampy fits and R does not have is ``not_in_r``, with its status.

A gene that was set aside keeps its class, ``py_low_df``. The column
``refit_class`` says what its class would be if it had been reported:
same_point, same_value_different_theta, dreampy_lower or r_lower.

The thresholds are below, as constants. The tables hold the raw gaps and
differences, so a threshold can be moved without fitting again.

Inputs
------
  --assay      the assay, as R's reference files name it (default PB)
  --ref-dir    folder with <assay>_ref_log2cpm.csv, <assay>_ref_voom_weights.csv,
               <assay>_ref_lmer.csv and <assay>_ref_satterthwaite.csv
               (default validation/data/perez2022/r_ref)
  --metadata   a CSV with sample_id, sle, donor_id and Processing_Cohort. If
               not given, the cell table of perez2022_filtered.h5ad is read.
  --out        output folder (default validation/data/perez2022/<stem>, where
               <stem> is the assay in lower case and _at_r_inputs:
               pb_at_r_inputs, pdc_at_r_inputs)
  --jobs       worker processes for the fits (default 1)

Outputs
-------
  <stem>_genes_<run>.csv    one row for each gene, for each run
  <stem>_summary.csv        the counts by class, for each run
  <stem>_same_point.csv     dreampy against R on the same-point genes
  <stem>_run_info.json      versions, thresholds and counts

Usage
-----
    python validation/python/probe_perez_pb_at_r_inputs.py
    python validation/python/probe_perez_pb_at_r_inputs.py --assay pDC --jobs 4
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import dreampy as dp
from dreampy import fitting

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "validation" / "data" / "perez2022"

ASSAY = "PB"  # the default; --assay names another
ASSAY_COLUMN = "author_cell_type"
FORMULA = "~ sle + (1 | donor_id) + (1 | Processing_Cohort)"
GROUPING = ["donor_id", "Processing_Cohort"]
METADATA_COLUMNS = ["sample_id", "sle", *GROUPING]

# dreampy's name of each coefficient, and R's.
COEFFICIENTS = {"(Intercept)": "(Intercept)", "sle": "sle"}

# The two runs: the label of each and its bound on theta.
RUNS = {"no_bound": np.inf, "bound_100": 100.0}

# Two points have the same criterion value within this, in units of the
# deviance (minus twice the restricted log-likelihood).
GAP_TOL = 1e-6

# Two thetas agree within this share of the larger, or when both are below
# THETA_ZERO.
THETA_RTOL = 1e-3
THETA_ZERO = 1e-4

# The criterion gives back a sigma or a coefficient within this, relative to
# max(1, |value|) for a coefficient and to the value for sigma.
REPRODUCED_RTOL = 1e-6

# The share of R's genes that may fail the input check before the script
# treats the inputs as wrong.
MAX_SHARE_NOT_REPRODUCED = 0.05

# An R fit is flagged as collapsed where its sigma is below this share of the
# standard deviation of the gene's response, or a theta is above the limit.
R_COLLAPSED_SIGMA_SHARE = 1e-6
R_LARGE_THETA = 1e6

# How many ordinary genes are fitted one at a time to check the refit.
N_REFIT_CHECK = 50

# The absolute tolerances validate_perez2022.py gates each quantity at.
GATE_ATOL = {
    "sigma": 0.05,
    "coefficient": 0.01,
    "stdev_unscaled": 0.01,
    "df_resid_test": 0.5,
    "df_resid_eb": 0.5,
}

R_CLASSES = [
    "same_point",
    "same_value_different_theta",
    "dreampy_lower",
    "r_lower",
    "py_low_df",
    "py_failed",
    "r_point_cholesky_fail",
    "r_point_not_reproduced",
    "py_point_cholesky_fail",
    "py_point_not_reproduced",
]


class ProbeError(Exception):
    """The inputs are not what the script needs."""


# =============================================================================
# Inputs
# =============================================================================


def output_stem(assay: str) -> str:
    """The folder and file stem of an assay's outputs: pb_at_r_inputs for PB."""
    return f"{assay.lower()}_at_r_inputs"


def check_assay_name(assay: str) -> None:
    """An assay name becomes part of file names, so it is letters, digits, _ or -."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", assay or ""):
        raise ProbeError(
            f"{assay!r} is not an assay name: letters, digits, underscores and hyphens only."
        )


def assays_in(ref_dir: Path) -> list[str]:
    """The assays that have a log2 CPM file in the reference folder."""
    if not ref_dir.is_dir():
        return []
    return sorted(p.name[: -len("_ref_log2cpm.csv")] for p in ref_dir.glob("*_ref_log2cpm.csv"))


def read_reference(ref_dir: Path, assay: str, name: str, index_col=None) -> pd.DataFrame:
    path = ref_dir / f"{assay}_ref_{name}.csv"
    if not path.exists():
        found = assays_in(ref_dir)
        hint = f" The folder has these assays: {found}." if found else ""
        raise ProbeError(f"The R reference file {path} was not found.{hint}")
    return pd.read_csv(path, index_col=index_col)


def read_metadata(path: Path | None, assay: str) -> pd.DataFrame:
    """The sample table: one row for each pseudobulk sample of the assay."""
    if path is not None:
        if not path.exists():
            raise ProbeError(f"The metadata file {path} was not found.")
        table = pd.read_csv(path, dtype={"donor_id": str})
    else:
        import anndata

        h5ad = DATA_DIR / "perez2022_filtered.h5ad"
        if not h5ad.exists():
            raise ProbeError(
                f"{h5ad} was not found. Give the sample table with --metadata: a CSV "
                f"with the columns {METADATA_COLUMNS}."
            )
        obs = anndata.read_h5ad(h5ad, backed="r").obs
        missing = [c for c in [ASSAY_COLUMN, *METADATA_COLUMNS] if c not in obs.columns]
        if missing:
            raise ProbeError(f"{h5ad} has no obs column(s) {missing}.")
        table = obs.loc[obs[ASSAY_COLUMN].astype(str) == assay, METADATA_COLUMNS]
        if table.empty:
            known = sorted(str(a) for a in pd.unique(obs[ASSAY_COLUMN]))
            raise ProbeError(
                f"{h5ad} has no cell with {ASSAY_COLUMN} equal to {assay!r}. It has {known}."
            )

    missing = [c for c in METADATA_COLUMNS if c not in table.columns]
    if missing:
        raise ProbeError(f"The metadata has no column(s) {missing}.")

    table = table[METADATA_COLUMNS].astype({"sample_id": str}).drop_duplicates()
    repeated = table["sample_id"][table["sample_id"].duplicated()].unique().tolist()
    if repeated:
        raise ProbeError(
            f"{len(repeated)} sample(s) have more than one value of sle, donor_id or "
            f"Processing_Cohort, for example {repeated[:3]}."
        )
    return table.set_index("sample_id")


def load_inputs(ref_dir: Path, metadata_path: Path | None, assay: str = ASSAY) -> dict:
    check_assay_name(assay)
    logcpm = read_reference(ref_dir, assay, "log2cpm", index_col=0)
    weights = read_reference(ref_dir, assay, "voom_weights", index_col=0)
    lmer = read_reference(ref_dir, assay, "lmer")
    satterthwaite = read_reference(ref_dir, assay, "satterthwaite")

    if list(logcpm.columns) != list(weights.columns):
        raise ProbeError("The log2 CPM and weights files do not have the same samples in order.")
    if list(logcpm.index) != list(weights.index):
        raise ProbeError("The log2 CPM and weights files do not have the same genes in order.")
    if logcpm.index.duplicated().any():
        raise ProbeError("The log2 CPM file names a gene twice.")
    for name, table in (("log2 CPM", logcpm), ("weights", weights)):
        if not np.isfinite(table.to_numpy(dtype=float)).all():
            raise ProbeError(f"The {name} file has a value that is not finite.")
    if (weights.to_numpy(dtype=float) <= 0).any():
        raise ProbeError("The weights file has a weight that is not positive.")

    needed = ["gene", "sigma", "rdf", *[f"varComp_{g}" for g in GROUPING]]
    needed += [f"{kind}_{r}" for kind in ("coef", "stdev_unscaled") for r in COEFFICIENTS.values()]
    missing = [c for c in needed if c not in lmer.columns]
    if missing:
        raise ProbeError(f"{assay}_ref_lmer.csv has no column(s) {missing}.")
    if lmer["gene"].duplicated().any():
        raise ProbeError(f"{assay}_ref_lmer.csv names a gene twice.")
    lmer = lmer.set_index("gene")

    needed = ["gene", *[f"df_residual_{r}" for r in COEFFICIENTS.values()]]
    missing = [c for c in needed if c not in satterthwaite.columns]
    if missing:
        raise ProbeError(f"{assay}_ref_satterthwaite.csv has no column(s) {missing}.")
    satterthwaite = satterthwaite.set_index("gene")

    not_fitted_on = sorted(set(lmer.index) - set(logcpm.index))
    if not_fitted_on:
        raise ProbeError(
            f"{len(not_fitted_on)} gene(s) of {assay}_ref_lmer.csv are not in the log2 CPM "
            f"file, for example {not_fitted_on[:3]}."
        )
    only_in_one = sorted(set(lmer.index) ^ set(satterthwaite.index))

    metadata = read_metadata(metadata_path, assay)
    absent = [s for s in logcpm.columns if s not in metadata.index]
    if absent:
        raise ProbeError(
            f"{len(absent)} sample(s) of the log2 CPM file are not in the metadata, for "
            f"example {absent[:3]}."
        )
    metadata = metadata.loc[list(logcpm.columns)].copy()
    if metadata.isna().any().any():
        raise ProbeError("The metadata of the assay's samples has a missing value.")
    if not set(pd.unique(metadata["sle"])) <= {0, 1}:
        raise ProbeError("sle is expected to be 0 or 1.")
    metadata["sle"] = metadata["sle"].astype(int)
    # A grouping variable is a label. Read from a CSV, the cohort is a number.
    for column in GROUPING:
        metadata[column] = metadata[column].astype(str)

    return {
        "assay": assay,
        "logcpm": logcpm,
        "weights": weights,
        "lmer": lmer,
        "satterthwaite": satterthwaite,
        "metadata": metadata,
        "genes_in_one_r_file_only": only_in_one,
    }


def r_thetas(lmer: pd.DataFrame, grouping_names: list[str]) -> pd.DataFrame:
    """R's theta for each random effect: sqrt(varComp) / sigma."""
    sigma = lmer["sigma"].to_numpy(dtype=float)
    out = {}
    for name in grouping_names:
        component = lmer[f"varComp_{name}"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[name] = np.sqrt(np.maximum(component, 0.0)) / sigma
    return pd.DataFrame(out, index=lmer.index)


# =============================================================================
# The criterion at a point
# =============================================================================


def criterion_at(theta, y, X, Z, weights, block_sizes, reml: bool = True) -> dict:
    """
    dreampy's criterion at theta, with the sigma and coefficients it implies.

    The criterion is the restricted likelihood's by default, and the
    likelihood's with ``reml=False``. The weights are rescaled to mean one, as
    the fitter rescales them.
    """
    scaled = weights / np.mean(weights)
    blank = {
        "deviance": np.nan,
        "sigma": np.nan,
        "beta": np.full(X.shape[1], np.nan),
        "rdf": np.nan,
    }
    if not np.all(np.isfinite(theta)):
        return {**blank, "error": "theta is not finite"}
    try:
        result = fitting.profile_loglik(
            np.asarray(theta, dtype=float), y, X, Z, scaled, block_sizes, reml=reml
        )
    except np.linalg.LinAlgError as error:
        return {**blank, "error": f"LinAlgError: {error}"}
    except (ValueError, FloatingPointError) as error:
        return {**blank, "error": f"{type(error).__name__}: {error}"}

    deviance = float(result.deviance)
    variance = float(result.sigma_e_sq)
    if not np.isfinite(deviance) or not np.isfinite(variance) or variance < 0:
        return {**blank, "error": "the criterion is not finite"}
    # The residual degrees of freedom at this point, as the fitter has them.
    try:
        products = fitting.precompute_weighted_products(y, X, Z, scaled)
        rdf = float(
            fitting.compute_rdf(
                theta=np.asarray(theta, dtype=float),
                factors=result.factors,
                precomputed=products,
                block_sizes=block_sizes,
                n=len(y),
                p=X.shape[1],
            )
        )
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        rdf = np.nan
    return {
        "deviance": deviance,
        "sigma": float(np.sqrt(variance)),
        "beta": np.asarray(result.beta, dtype=float),
        "rdf": rdf,
        "error": "",
    }


def fit_one(y, X, Z, weights, block_sizes, names, theta_upper, **settings) -> dict:
    """
    One gene fitted by fit_lmm, as fit_models fits it, with the point it ends at.

    ``settings`` are passed to fit_lmm: theta_init, boundary_check. An error
    of the fit is caught and returned as text.
    """
    scaled = weights / np.mean(weights)
    k = len(block_sizes)
    out = {
        "theta": np.full(k, np.nan),
        "theta_init_used": np.full(k, np.nan),
        "converged": False,
        "message": "",
        "error": "",
    }
    try:
        result = fitting.fit_lmm(
            y, X, Z, block_sizes,
            weights=scaled, re_names=names, reml=True, theta_upper=theta_upper, **settings,
        )  # fmt: skip
    except Exception as error:  # the fit of one gene must not stop the others
        out["error"] = f"{type(error).__name__}: {error}"
        return {**out, **criterion_at(out["theta"], y, X, Z, weights, block_sizes)}

    out["theta"] = np.asarray(result.theta, dtype=float)
    out["converged"] = bool(result.converged)
    out["message"] = str(result.message or "")
    used = getattr(result.diagnostics, "theta_init_used", None)
    if used is not None:
        out["theta_init_used"] = np.asarray(used, dtype=float)
    point = criterion_at(out["theta"], y, X, Z, weights, block_sizes)
    if point["error"]:
        out["error"] = point["error"]
    return {**out, **{key: point[key] for key in ("deviance", "sigma", "beta", "rdf")}}


def reproduced(point: dict, sigma: float, beta: np.ndarray) -> tuple[float, float]:
    """How far the criterion's sigma and coefficients are from those given."""
    sigma_difference = abs(point["sigma"] - sigma) / abs(sigma) if sigma != 0 else np.inf
    beta_difference = float(np.max(np.abs(point["beta"] - beta) / np.maximum(1.0, np.abs(beta))))
    return sigma_difference, beta_difference


def thetas_agree(a: np.ndarray, b: np.ndarray) -> bool:
    larger = np.maximum(np.abs(a), np.abs(b))
    return bool(np.all((larger < THETA_ZERO) | (np.abs(a - b) <= THETA_RTOL * larger)))


def where_the_variance_is(theta: np.ndarray, names: list[str]) -> str:
    """Which random effects have a theta that is not zero, as text."""
    if not np.all(np.isfinite(theta)):
        return "unknown"
    held = [name for name, value in zip(names, theta, strict=True) if value >= THETA_ZERO]
    return "+".join(held) if held else "none"


# =============================================================================
# One run
# =============================================================================


def fit_run(inputs: dict, theta_upper: float, n_jobs: int):
    return dp.fit_models(
        inputs["logcpm"].to_numpy(dtype=float),
        FORMULA,
        inputs["metadata"],
        weights=inputs["weights"].to_numpy(dtype=float),
        gene_names=np.asarray(inputs["logcpm"].index),
        assay_name=inputs["assay"],
        reml=True,
        ddf="Satterthwaite",
        theta_upper=theta_upper,
        n_jobs=n_jobs,
    )


def class_by_gap(gap: float, agree: bool) -> str:
    """The class of two usable points, from the gap in the criterion."""
    if not np.isfinite(gap):
        return "unknown"
    if abs(gap) <= GAP_TOL:
        return "same_point" if agree else "same_value_different_theta"
    return "dreampy_lower" if gap < 0 else "r_lower"


def classify(row: dict) -> str:
    """The class of a gene R has. The order of the tests is the order of precedence."""
    if row["py_status"] == "low_df":
        return "py_low_df"
    if row["py_status"] not in ("success", "boundary"):
        return "py_failed"
    if row["py_point_error"]:
        return "py_point_cholesky_fail"
    if not row["py_point_reproduced"]:
        return "py_point_not_reproduced"
    if row["r_point_error"]:
        return "r_point_cholesky_fail"
    if not row["r_point_reproduced"]:
        return "r_point_not_reproduced"
    return class_by_gap(row["gap_py_minus_r"], row["thetas_agree"])


def gene_table(
    inputs: dict, fit, design, theta_r: pd.DataFrame, theta_upper: float
) -> tuple[pd.DataFrame, dict]:
    logcpm, weights, lmer = inputs["logcpm"], inputs["weights"], inputs["lmer"]
    satterthwaite = inputs["satterthwaite"]
    names = list(design.grouping_names)
    X = np.asarray(design.X, dtype=float)
    Z = np.asarray(design.Z, dtype=float)
    block_sizes = list(design.block_sizes)

    tested = list(fit.test_names)
    column_of = {name: tested.index(name) for name in COEFFICIENTS}
    statuses = [dp.FitStatus(int(s)).name.lower() for s in fit.fit_status]
    messages = dict(fit.fit_messages or {})

    # Before a gene without thetas is fitted again, the same call is shown to
    # give back the fits fit_models made, on a sample of ordinary genes.
    ordinary = [i for i, s in enumerate(statuses) if s in ("success", "boundary")]
    step = max(1, len(ordinary) // N_REFIT_CHECK)
    check = {"n": 0, "max_theta_diff": 0.0, "max_deviance_diff": 0.0}
    for i in ordinary[::step][:N_REFIT_CHECK]:
        y = logcpm.iloc[i].to_numpy(dtype=float)
        w = weights.iloc[i].to_numpy(dtype=float)
        theta_fit = np.array([fit.theta[name][i] for name in names], dtype=float)
        again = fit_one(y, X, Z, w, block_sizes, names, theta_upper)
        at_fit = criterion_at(theta_fit, y, X, Z, w, block_sizes)
        check["n"] += 1
        check["max_theta_diff"] = max(
            check["max_theta_diff"], float(np.max(np.abs(again["theta"] - theta_fit)))
        )
        check["max_deviance_diff"] = max(
            check["max_deviance_diff"], abs(again["deviance"] - at_fit["deviance"])
        )

    rows = []
    for i, gene in enumerate(logcpm.index):
        y = logcpm.iloc[i].to_numpy(dtype=float)
        w = weights.iloc[i].to_numpy(dtype=float)
        theta_py = np.array([fit.theta[name][i] for name in names], dtype=float)
        beta_py = np.array([fit.coefficients[i, column_of[c]] for c in COEFFICIENTS], dtype=float)

        row = {"gene": gene, "in_r": gene in lmer.index, "py_status": statuses[i]}
        row["py_message"] = str(messages.get(gene, ""))
        row["py_sigma"] = float(fit.sigma[i])
        row["py_df_resid_eb"] = float(fit.df_resid_eb[i])
        for name, value in zip(names, theta_py, strict=True):
            row[f"py_theta_{name}"] = value
        for c in COEFFICIENTS:
            row[f"py_coef_{c}"] = float(fit.coefficients[i, column_of[c]])
            row[f"py_stdev_unscaled_{c}"] = float(fit.stdev_unscaled[i, column_of[c]])
            row[f"py_df_resid_test_{c}"] = float(fit.df_resid_test[i, column_of[c]])
        row["py_variance_on"] = where_the_variance_is(theta_py, names)

        # dreampy's own point. A fit that was set aside may have no theta.
        fitted = row["py_status"] in ("success", "boundary")
        at_py = criterion_at(theta_py, y, X, Z, w, block_sizes)
        row["py_deviance"] = at_py["deviance"]
        row["py_point_error"] = at_py["error"] if fitted else ""
        if fitted and not at_py["error"]:
            ds, db = reproduced(at_py, row["py_sigma"], beta_py)
            row["py_point_sigma_reldiff"], row["py_point_coef_diff"] = ds, db
            row["py_point_reproduced"] = bool(max(ds, db) <= REPRODUCED_RTOL)
        else:
            row["py_point_sigma_reldiff"] = row["py_point_coef_diff"] = np.nan
            row["py_point_reproduced"] = False

        # A gene without a reported fit is fitted again, to see its point.
        refit = None
        if not fitted:
            refit = fit_one(y, X, Z, w, block_sizes, names, theta_upper)
            for name, value in zip(names, refit["theta"], strict=True):
                row[f"refit_theta_{name}"] = value
            row["refit_deviance"] = refit["deviance"]
            row["refit_sigma"] = refit["sigma"]
            row["refit_rdf"] = refit["rdf"]
            row["refit_converged"] = refit["converged"]
            row["refit_error"] = refit["error"]
            row["refit_variance_on"] = where_the_variance_is(refit["theta"], names)

        if not row["in_r"]:
            row["class"] = "not_in_r"
            rows.append(row)
            continue

        ref = lmer.loc[gene]
        theta_ref = theta_r.loc[gene, names].to_numpy(dtype=float)
        beta_ref = np.array([ref[f"coef_{r}"] for r in COEFFICIENTS.values()], dtype=float)
        row["r_sigma"] = float(ref["sigma"])
        row["r_rdf"] = float(ref["rdf"])
        for name, value in zip(names, theta_ref, strict=True):
            row[f"r_theta_{name}"] = value
        for c, r in COEFFICIENTS.items():
            row[f"r_coef_{c}"] = float(ref[f"coef_{r}"])
            row[f"r_stdev_unscaled_{c}"] = float(ref[f"stdev_unscaled_{r}"])
            row[f"r_df_resid_test_{c}"] = (
                float(satterthwaite.loc[gene, f"df_residual_{r}"])
                if gene in satterthwaite.index
                else np.nan
            )
        row["r_variance_on"] = where_the_variance_is(theta_ref, names)
        spread = float(np.std(y))
        row["r_collapsed"] = bool(
            row["r_sigma"] < R_COLLAPSED_SIGMA_SHARE * spread
            or not np.all(np.isfinite(theta_ref))
            or np.max(theta_ref) > R_LARGE_THETA
        )

        at_r = criterion_at(theta_ref, y, X, Z, w, block_sizes)
        row["r_deviance"] = at_r["deviance"]
        row["r_point_error"] = at_r["error"]
        if not at_r["error"]:
            ds, db = reproduced(at_r, row["r_sigma"], beta_ref)
            row["r_point_sigma_reldiff"], row["r_point_coef_diff"] = ds, db
            row["r_point_reproduced"] = bool(max(ds, db) <= REPRODUCED_RTOL)
        else:
            row["r_point_sigma_reldiff"] = row["r_point_coef_diff"] = np.nan
            row["r_point_reproduced"] = False

        row["gap_py_minus_r"] = row["py_deviance"] - row["r_deviance"]
        row["thetas_agree"] = (
            thetas_agree(theta_py, theta_ref)
            if np.all(np.isfinite(theta_py)) and np.all(np.isfinite(theta_ref))
            else False
        )
        row["class"] = classify(row)
        if refit is not None:
            usable = not refit["error"] and not at_r["error"] and row["r_point_reproduced"]
            row["refit_gap_py_minus_r"] = (
                refit["deviance"] - row["r_deviance"] if usable else np.nan
            )
            agree = bool(
                np.all(np.isfinite(refit["theta"])) and thetas_agree(refit["theta"], theta_ref)
            )
            row["refit_class"] = class_by_gap(row["refit_gap_py_minus_r"], agree)
        rows.append(row)

    return pd.DataFrame(rows).set_index("gene"), check


# =============================================================================
# Summaries
# =============================================================================


def summarise(run: str, genes: pd.DataFrame) -> list[dict]:
    in_r = genes[genes["in_r"]]
    rows = []
    for name in R_CLASSES:
        part = in_r[in_r["class"] == name]
        gap = part["gap_py_minus_r"].abs()
        gap = gap[np.isfinite(gap)]
        rows.append(
            {
                "run": run,
                "group": "in_r",
                "class": name,
                "n_genes": len(part),
                "share": len(part) / len(in_r) if len(in_r) else np.nan,
                "median_abs_gap": float(gap.median()) if len(gap) else np.nan,
                "max_abs_gap": float(gap.max()) if len(gap) else np.nan,
                "n_r_collapsed": int(part["r_collapsed"].astype(bool).sum()) if len(part) else 0,
            }
        )
    other = genes[~genes["in_r"]]
    for status, part in other.groupby("py_status"):
        rows.append(
            {
                "run": run,
                "group": "not_in_r",
                "class": f"status_{status}",
                "n_genes": len(part),
                "share": len(part) / len(other),
            }
        )
    return rows


def compare_same_point(run: str, genes: pd.DataFrame) -> list[dict]:
    """dreampy against R, quantity by quantity, on the genes at the same point."""
    same = genes[genes["class"] == "same_point"]
    pairs = [("sigma", "py_sigma", "r_sigma", "sigma")]
    pairs.append(("df_resid_eb", "py_df_resid_eb", "r_rdf", "df_resid_eb"))
    for c in COEFFICIENTS:
        pairs.append((f"coef_{c}", f"py_coef_{c}", f"r_coef_{c}", "coefficient"))
        pairs.append(
            (f"stdev_unscaled_{c}", f"py_stdev_unscaled_{c}", f"r_stdev_unscaled_{c}",
             "stdev_unscaled")
        )  # fmt: skip
        pairs.append(
            (f"df_resid_test_{c}", f"py_df_resid_test_{c}", f"r_df_resid_test_{c}",
             "df_resid_test")
        )  # fmt: skip

    rows = []
    for quantity, py_column, r_column, kind in pairs:
        if not len(same):
            rows.append({"run": run, "quantity": quantity, "n_compared": 0})
            continue
        py = same[py_column].to_numpy(dtype=float)
        r = same[r_column].to_numpy(dtype=float)
        ok = np.isfinite(py) & np.isfinite(r)
        difference = np.abs(py[ok] - r[ok])
        relative = difference / np.maximum(1.0, np.abs(r[ok]))
        rows.append(
            {
                "run": run,
                "quantity": quantity,
                "n_compared": int(ok.sum()),
                "n_not_finite": int((~ok).sum()),
                "max_abs_diff": float(difference.max()) if ok.any() else np.nan,
                "max_rel_diff": float(relative.max()) if ok.any() else np.nan,
                "correlation": float(np.corrcoef(py[ok], r[ok])[0, 1]) if ok.sum() > 1 else np.nan,
                "gate_atol": GATE_ATOL[kind],
                "n_beyond_gate_atol": int((difference > GATE_ATOL[kind]).sum()),
            }
        )
    return rows


# =============================================================================
# Main
# =============================================================================


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--assay", default=ASSAY, help="default PB")
    parser.add_argument("--ref-dir", type=Path, default=DATA_DIR / "r_ref")
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="default <assay>_at_r_inputs")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    assay = args.assay

    try:
        inputs = load_inputs(args.ref_dir, args.metadata, assay)
    except ProbeError as error:
        print(f"Nothing fitted. {error}", file=sys.stderr)
        return 2

    stem = output_stem(assay)
    if args.out is None:
        args.out = DATA_DIR / stem
    logcpm, lmer, metadata = inputs["logcpm"], inputs["lmer"], inputs["metadata"]
    design = dp.build_design(FORMULA, metadata)
    names = list(design.grouping_names)
    if sorted(names) != sorted(GROUPING):
        print(
            f"Nothing fitted. The design has the random effects {names}, not {GROUPING}: "
            f"{list(design.messages) if hasattr(design, 'messages') else ''}",
            file=sys.stderr,
        )
        return 2

    theta_r = r_thetas(lmer, names)

    print(f"Assay {assay}: {logcpm.shape[0]} genes, {logcpm.shape[1]} samples; R has {len(lmer)}.")
    print(f"Samples by {GROUPING[0]}: {metadata[GROUPING[0]].nunique()} levels; "
          f"by {GROUPING[1]}: {metadata[GROUPING[1]].nunique()} levels.")  # fmt: skip
    if inputs["genes_in_one_r_file_only"]:
        print(f"In one of R's two fit files only: {inputs['genes_in_one_r_file_only'][:10]}")

    args.out.mkdir(parents=True, exist_ok=True)
    summary_rows, same_rows, info_runs = [], [], {}
    worst_share = 0.0

    for run, theta_upper in RUNS.items():
        print(f"\n== Run {run} (theta_upper={theta_upper}) ==")
        fit = fit_run(inputs, theta_upper, args.jobs)
        genes, refit_check = gene_table(inputs, fit, design, theta_r, theta_upper)
        genes.to_csv(args.out / f"{stem}_genes_{run}.csv")
        print(f"Refit check on {refit_check['n']} ordinary genes: largest difference from "
              f"fit_models {refit_check['max_theta_diff']:.2e} in theta, "
              f"{refit_check['max_deviance_diff']:.2e} in the criterion.")  # fmt: skip

        in_r = genes[genes["in_r"]]
        # The columns hold missing values for the genes R lacks, so they are not
        # boolean columns until those rows are gone.
        failed_at_r = in_r["r_point_error"].fillna("").astype(str) != ""
        not_reproduced = failed_at_r | ~in_r["r_point_reproduced"].astype(bool)
        share = float(not_reproduced.mean())
        worst_share = max(worst_share, share)
        print(f"Input check: R's sigma and coefficients come back at R's theta for "
              f"{int((~not_reproduced).sum())} of {len(in_r)} genes.")  # fmt: skip

        rows = summarise(run, genes)
        summary_rows += rows
        same_rows += compare_same_point(run, genes)
        for row in rows:
            if row["n_genes"]:
                print(f"  {row['group']:9s} {row['class']:28s} {row['n_genes']:5d}")
        if "refit_class" in genes.columns:
            aside = genes[genes["in_r"] & genes["refit_class"].notna()]
            if len(aside):
                counts = aside["refit_class"].value_counts().to_dict()
                print(f"  Set aside or failed, in R, by where the refit stands: {counts}")
        failed = genes[genes["py_status"] == "failed"]
        for gene, message in failed["py_message"].items():
            print(f"  failed: {gene}: {message}")
        info_runs[run] = {
            "theta_upper": None if np.isinf(theta_upper) else theta_upper,
            "share_r_point_not_usable": share,
            "refit_check": refit_check,
            "classes": {r["class"]: r["n_genes"] for r in rows if r["group"] == "in_r"},
        }

    pd.DataFrame(summary_rows).to_csv(args.out / f"{stem}_summary.csv", index=False)
    pd.DataFrame(same_rows).to_csv(args.out / f"{stem}_same_point.csv", index=False)
    info = {
        "assay": assay,
        "formula": FORMULA,
        "dreampy": getattr(dp, "__version__", "unknown"),
        "numpy": np.__version__,
        "n_genes": int(logcpm.shape[0]),
        "n_genes_in_r": len(lmer),
        "n_samples": int(logcpm.shape[1]),
        "thresholds": {
            "GAP_TOL": GAP_TOL,
            "THETA_RTOL": THETA_RTOL,
            "THETA_ZERO": THETA_ZERO,
            "REPRODUCED_RTOL": REPRODUCED_RTOL,
            "MAX_SHARE_NOT_REPRODUCED": MAX_SHARE_NOT_REPRODUCED,
        },
        "runs": info_runs,
    }
    (args.out / f"{stem}_run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"\nWritten to {args.out}")

    if worst_share > MAX_SHARE_NOT_REPRODUCED:
        print(
            f"\nThe input check failed for {worst_share:.1%} of R's genes, above "
            f"{MAX_SHARE_NOT_REPRODUCED:.0%}. The inputs or the encoding of the model are "
            f"not R's, and the classes above are not to be read.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
