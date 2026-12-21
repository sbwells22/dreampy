"""
validate_cd4_treg.py — dreampy against the R reference on the cd4_treg assay
of Wells 2025: contrasts, residuals, and Kenward-Roger degrees of freedom.

The reference is made by validation/R/reference_cd4_treg.R and is in
validation/data/wells2025/cd4_treg/r_ref/. Two models, four runs:

  tissue_age   ~ 0 + tissue_age + (1|donor_id), with eleven contrasts: old
               minus young in each of ten tissues, and their average
  sex_age      ~ sex + age_groups + (1|donor_id) + (1|tissue_abbrev)

  tissue_age_satterthwaite    every gene that passes the filter (layer B) or
                              the genes of the subset (layer A)
  tissue_age_kenward_roger    the genes of the subset
  sex_age_satterthwaite       the genes of the subset; residuals
  sex_age_kenward_roger       the genes of the subset

Two layers.

  Layer A, at R's inputs. dreampy is given R's own log2 counts per million
  and R's own weights for the genes of the subset, and makes the fits only.
  Everything is compared at one tolerance, TOL_A: a value passes when it is
  within TOL_A * max(1, |R's value|) of R's. A value past it is a finding to
  classify, not a reason to widen the tolerance.

  Layer B, end to end. dreampy starts from the counts: normalisation
  factors, gene filter, log2 counts per million, weights by maximum
  likelihood, then the fits. The gates are those of validate_wells2025.py:
  a correlation, and a fraction of values allowed past an absolute tolerance.

It reads the committed counts and metadata of
validation/data/wells2025/cd4_treg/inputs/, written by
export_cd4_treg_inputs.py, and does not need the h5ad. Arrays are given to
dreampy, genes in rows and samples in columns, so anndata is not needed
either. With span 0.5 the trend of the weights is dreampy's own lowess.

What is reported and not held to R value by value:

  - Boundary fits. R calls a fit singular below a theta of 1e-4, dreampy
    below 1e-5, and a theta near zero can land a little elsewhere. A table of
    R's status against dreampy's is written for every run, with the genes
    that disagree and both thetas. Theta is compared only for genes that are
    singular in neither. A cap holds the number that disagree.
  - Leaving Kenward-Roger. R leaves on an eigenvalue of the adjusted matrix
    at or below 1e-8, or a kappa above 1e6; dreampy where the adjusted matrix
    is not positive definite, or the condition number of its correlation
    matrix is above 1e6. The genes on which the two differ are listed and
    left out of the comparisons that depend on the matrix. A cap holds their
    number. In layer A the one gene on which R leaves, CORO1B of the
    tissue_age model, must leave in dreampy too.
  - The p-values of the coefficients of the tissue_age model test expression
    against zero and go down to 1e-244. They are not compared; their t
    statistics and degrees of freedom are.

A gene without a usable fit in dreampy (failed, or fewer than one residual
degree of freedom) is listed and left out of the numeric comparisons. In
layer A there must be none.

Files written, to the folder named by CD4_TREG_OUT, or by default to
validation/data/wells2025/cd4_treg/v<version>/, the version being that of the
installed dreampy (v0_2_1 for 0.2.1). A development version, such as
0.2.1.dev0, names no folder: set CD4_TREG_OUT. Until the version is bumped at a
release the default is the folder of the release before, which holds outputs
and is refused: a development run sets CD4_TREG_OUT.

Before anything is written the run stops if the output folder is, or is inside,
the R reference, the inputs or the R references of Wells 2025, or is the
cd4_treg folder itself; and if it is, or is inside, the folder of a release
(v and three numbers, such as v0_2_0) that holds anything, unless
CD4_TREG_OVERWRITE=1. A new or empty release folder is written to. The check is
that of run_folders.py.

  cd4_treg_py_metrics.csv        one row per comparison: layer, run, quantity,
                                 how many values, the largest difference, the
                                 gate and whether it passed
  cd4_treg_py_status.csv         R's status against dreampy's, counts by run
  cd4_treg_py_disagreements.csv  the genes behind every count that is not on
                                 the diagonal, and the Kenward-Roger ones
  cd4_treg_py_fit_<layer>_<run>.csv
                                 dreampy's table in the layout of R's
                                 fit_<run>.csv, with R's column names
  cd4_treg_py_gene_<layer>_<run>.csv
                                 per gene: status, sigma, rdf, s2_post, theta,
                                 the method used
  cd4_treg_py_weights_layer_b_<model>.csv
                                 layer B's weights for the genes of the subset,
                                 genes by samples, one file per model
  cd4_treg_py_residuals_<layer>_sex_age.csv
                                 the residuals of the sex_age model, genes by
                                 samples, from its Satterthwaite run
  cd4_treg_py_priors.csv         the empirical Bayes prior of every run made:
                                 layer, run, s2_prior, df_prior
  run_info.json                  the settings of the run, the versions, the
                                 layers run, their times and gene counts

In the committed folder of a release the weights and residuals are left out
(.gitignore): they are large, and a run on the author's machine keeps them.

Usage, from the repository root:

  pytest validation/python/validate_cd4_treg.py -v

  # one layer
  pytest validation/python/validate_cd4_treg.py -v -k layer_a
  pytest validation/python/validate_cd4_treg.py -v -k layer_b

  # worker processes for the fits (default: all)
  CD4_TREG_JOBS=4 pytest validation/python/validate_cd4_treg.py -v

  # a development run, into a folder of its own
  CD4_TREG_OUT=validation/data/wells2025/cd4_treg/dev \
      pytest validation/python/validate_cd4_treg.py -v

Two runs are compared with validation/python/compare_runs.py.
"""

from __future__ import annotations

import inspect
import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from run_folders import check_output_folder, release_folder_name

import dreampy as dp
from dreampy.de_types import FitStatus

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
DATA_DIR = REPO_ROOT / "validation" / "data" / "wells2025"
ASSAY = "cd4_treg"
INPUT_DIR = DATA_DIR / ASSAY / "inputs"
REF_DIR = DATA_DIR / ASSAY / "r_ref"
DREAMLET_REF_DIR = DATA_DIR / "r_ref"
OVERWRITE_SWITCH = "CD4_TREG_OVERWRITE"


def _default_out_dir() -> Path:
    """The folder of the installed release, such as cd4_treg/v0_2_1."""
    try:
        name = release_folder_name(dp.__version__)
    except ValueError as error:
        raise ValueError(f"{error} Set CD4_TREG_OUT.") from error
    return DATA_DIR / ASSAY / name


# An empty CD4_TREG_OUT is taken as unset, not as the current folder.
OUT_DIR = Path(os.environ.get("CD4_TREG_OUT") or _default_out_dir())
N_JOBS = int(os.environ.get("CD4_TREG_JOBS", "-1"))

# The settings of the R reference and of validate_wells2025.py.
MIN_COUNT = 5
MIN_PROP = 0.4
SPAN = 0.5

MODELS = {
    "tissue_age": dict(
        formula="~ 0 + tissue_age + (1|donor_id)",
        variables=("tissue_age",),
        grouping=("donor_id",),
    ),
    "sex_age": dict(
        formula="~ sex + age_groups + (1|donor_id) + (1|tissue_abbrev)",
        variables=("sex", "age_groups"),
        grouping=("donor_id", "tissue_abbrev"),
    ),
}
RUNS = {
    "tissue_age_satterthwaite": dict(model="tissue_age", ddf="Satterthwaite"),
    "tissue_age_kenward_roger": dict(model="tissue_age", ddf="Kenward-Roger"),
    "sex_age_satterthwaite": dict(model="sex_age", ddf="Satterthwaite"),
    "sex_age_kenward_roger": dict(model="sex_age", ddf="Kenward-Roger"),
}
RUN_NAMES = list(RUNS)
KR_RUNS = [r for r in RUN_NAMES if RUNS[r]["ddf"] == "Kenward-Roger"]
LAYERS = ["layer_a", "layer_b"]
# The run of layer B that takes every gene that passes the filter.
ALL_GENES_RUN = "tissue_age_satterthwaite"

# Layer A: one tolerance for everything, relative to max(1, |R's value|).
TOL_A = 1e-4

# Layer B: the gates of validate_wells2025.py, unchanged.
# corr_min: the least Pearson correlation; atol and frac_max: at most frac_max
# of the values may differ from R's by more than atol.
TOL_TMM = dict(rtol=1e-5)
TOL_LOG2CPM = dict(rtol=1e-6)
AGREE_VOOM_WEIGHTS = dict(corr_min=0.99, atol=None, frac_max=None)
AGREE_COEF = dict(corr_min=0.999, atol=0.01, frac_max=0.01)
AGREE_STDEV_UNSCALED = dict(corr_min=0.999, atol=0.01, frac_max=0.01)
AGREE_SIGMA = dict(corr_min=0.999, atol=0.05, frac_max=0.02)
AGREE_THETA = dict(corr_min=0.999, atol=0.01, frac_max=0.02)
AGREE_RDF = dict(corr_min=0.999, atol=0.5, frac_max=0.01)
AGREE_TEST_DF = dict(corr_min=0.999, atol=0.5, frac_max=0.01)
AGREE_S2_POST = dict(corr_min=0.999, atol=0.01, frac_max=0.01)
AGREE_DF_TOTAL = dict(corr_min=0.999, atol=1.0, frac_max=0.01)
AGREE_T = dict(corr_min=0.999, atol=0.05, frac_max=0.01)
AGREE_P = dict(corr_min=0.999, atol=1e-3, frac_max=0.01)
AGREE_LODS = dict(corr_min=0.999, atol=0.5, frac_max=0.02)
TOL_S2_PRIOR = dict(rtol=0.005)
TOL_DF_PRIOR = dict(rtol=0.005)
# The residuals have no gate in validate_wells2025.py. They are on the scale
# of the log2 counts per million, as the coefficients are, and take their gate.
AGREE_RESIDUALS = AGREE_COEF

# A fit is singular for R below this theta (lme4::isSingular, tol 1e-4), and
# at the boundary for dreampy below 1e-5 (its fit_status).
R_SINGULAR_TOL = 1e-4

# Caps on what is reported and not compared value by value.
MAX_BOUNDARY_DISAGREEMENT = 0.02  # of the genes of a run: 10 of 500
MAX_KR_DISAGREEMENT = 0.01  # of the genes of a run: 5 of 500
KR_GENE_R_LEAVES = ("tissue_age_kenward_roger", "CORO1B")

# In layer A the run that R made on every gene is made on the genes of the
# subset, so its prior is that of the subset. The prior depends on sigma and
# the residual degrees of freedom only, which the Kenward-Roger run of the
# same model shares: its prior and its s2_post are the reference. The
# moderated statistics of this run have no reference in layer A; layer B
# compares them, and layer A compares them for the other three runs.
LAYER_A_PRIOR_FROM = {"tissue_age_satterthwaite": "tissue_age_kenward_roger"}
MODERATED_QUANTITIES = ("df_total", "t", "p_value", "lods")

# Per-column quantities of a fit: the name in R's fit_<run>.csv, and the gate
# of layer B.
COLUMN_QUANTITIES = {
    "estimate": AGREE_COEF,
    "stdev_unscaled": AGREE_STDEV_UNSCALED,
    "df_residual": AGREE_TEST_DF,
    "df_total": AGREE_DF_TOTAL,
    "t": AGREE_T,
    "p_value": AGREE_P,
    "lods": AGREE_LODS,
}
# These depend on which covariance matrix a Kenward-Roger fit used.
MATRIX_QUANTITIES = ("stdev_unscaled", "df_residual", "df_total", "t", "p_value", "lods")
GENE_QUANTITIES = {"sigma": AGREE_SIGMA, "rdf": AGREE_RDF, "s2_post": AGREE_S2_POST}

skip_no_reference = pytest.mark.skipif(
    not (REF_DIR / f"{ASSAY}_scalars.csv").exists()
    or not (INPUT_DIR / f"{ASSAY}_counts.csv").exists(),
    reason=f"The R reference or the inputs of {ASSAY} were not found under {DATA_DIR}",
)

METRICS: list[dict] = []
STATUS_ROWS: list[dict] = []
DISAGREEMENTS: list[dict] = []
# For run_info.json: the seconds of each layer run, and its genes by run.
LAYER_SECONDS: dict[str, float] = {}
LAYER_GENES: dict[str, dict[str, int]] = {}
# The empirical Bayes prior of each run made, for cd4_treg_py_priors.csv.
PRIOR_ROWS: list[dict] = []


# =============================================================================
# Reading the reference
# =============================================================================


def _ref(name: str) -> Path:
    path = REF_DIR / f"{ASSAY}_{name}"
    if not path.exists():
        raise FileNotFoundError(f"The reference file {path} was not found.")
    return path


def r_name_of(py_name: str, variables: tuple[str, ...]) -> str:
    """dreampy's coefficient name as R writes it: 'sex_male' is 'sexmale'."""
    for variable in sorted(variables, key=len, reverse=True):
        if py_name.startswith(variable + "_"):
            return variable + py_name[len(variable) + 1 :]
    return py_name


def read_matrix(path: Path, samples: list[str]) -> pd.DataFrame:
    """A genes-by-samples file, checked to have the samples in their order."""
    frame = pd.read_csv(path, index_col=0)
    frame.index = frame.index.astype(str)
    if list(frame.columns) != samples:
        raise ValueError(f"The columns of {path.name} are not the samples, in their order.")
    if frame.index.has_duplicates:
        raise ValueError(f"{path.name} names a gene twice.")
    return frame


def load_reference() -> dict:
    """Everything of the R reference the comparisons read."""
    design = pd.read_csv(_ref("design.csv"), dtype=str)
    samples = list(design["sample"])
    metadata = design[["donor_id", "tissue_abbrev", "age_groups", "sex", "tissue_age"]].copy()
    metadata.index = samples
    for column in metadata.columns:
        metadata[column] = pd.Categorical(
            metadata[column], categories=sorted(set(metadata[column]))
        )

    subset = list(pd.read_csv(INPUT_DIR / f"{ASSAY}_gene_subset.csv", dtype=str)["gene"])
    genes = pd.read_csv(_ref("genes.csv"), dtype={"gene": str})
    contrasts = pd.read_csv(_ref("contrasts.csv"))
    scalars = pd.read_csv(_ref("scalars.csv"), dtype=str).fillna("")

    ref = dict(
        samples=samples,
        metadata=metadata,
        subset=subset,
        kept_genes=list(genes["gene"]),
        lib_size=design["lib_size"].astype(float).to_numpy(),
        norm_factors=design["norm_factors"].astype(float).to_numpy(),
        contrasts=contrasts.pivot(index="coefficient", columns="contrast", values="weight"),
        contrast_order=list(dict.fromkeys(contrasts["contrast"])),
        logcpm=read_matrix(_ref("logcpm_subset.csv"), samples),
        weights={m: read_matrix(_ref(f"weights_{m}_subset.csv"), samples) for m in MODELS},
        residuals=read_matrix(_ref("residuals_sex_age.csv"), samples),
        fit={},
        gene={},
        scalar={},
    )
    if len(set(subset)) != len(subset) or not set(subset) <= set(ref["kept_genes"]):
        raise ValueError("The gene subset names a gene twice, or one that R did not keep.")
    for run, spec in RUNS.items():
        fit = pd.read_csv(_ref(f"fit_{run}.csv"), dtype={"gene": str})
        # The columns in the order R wrote them: the contrasts, then the coefficients.
        order = list(dict.fromkeys(fit["column"]))
        ref["fit"][run] = {
            q: fit.pivot(index="gene", columns="column", values=q)[order] for q in COLUMN_QUANTITIES
        }
        ref["fit"][run]["kind"] = fit.drop_duplicates("column").set_index("column")["kind"]
        gene = pd.read_csv(_ref(f"gene_{run}.csv"), dtype={"gene": str}).set_index("gene")
        for grouping in MODELS[spec["model"]]["grouping"]:
            # theta is the standard deviation of a random effect over sigma.
            gene[f"theta_{grouping}"] = np.sqrt(gene[f"varcomp_{grouping}"]) / gene["sigma"]
        ref["gene"][run] = gene
        rows = scalars[scalars["run"] == run].set_index("key")["value"]
        ref["scalar"][run] = dict(
            s2_prior=float(rows["s2_prior"]), df_prior=float(rows["df_prior"])
        )
    return ref


# =============================================================================
# Running dreampy
# =============================================================================


def contrast_definitions(metadata: pd.DataFrame) -> dict:
    """The eleven contrasts, in dreampy's coefficient names."""
    tissues = list(metadata["tissue_abbrev"].cat.categories)
    definitions = {f"{t}_old_minus_young": f"tissue_age_{t}_1 - tissue_age_{t}_0" for t in tissues}
    weight = 1.0 / len(tissues)
    average = {f"tissue_age_{t}_1": weight for t in tissues}
    average.update({f"tissue_age_{t}_0": -weight for t in tissues})
    definitions["average_old_minus_young"] = average
    return definitions


def run_fits(Y: dict, W: dict, genes: dict, ref: dict, layer: str) -> dict:
    """
    The four runs. Y, W and genes are by run: genes-by-samples arrays of the
    response and the weights, and the gene names of their rows.
    """
    metadata = ref["metadata"]
    out = {}
    for run, spec in RUNS.items():
        model = MODELS[spec["model"]]
        contrasts = None
        if spec["model"] == "tissue_age":
            contrasts = dp.make_contrasts(
                model["formula"], metadata, contrasts=contrast_definitions(metadata)
            )
        keep = ["residuals"] if run == "sex_age_satterthwaite" else None
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = dp.fit_models(
                Y[run],
                model["formula"],
                metadata,
                weights=W[run],
                gene_names=np.asarray(genes[run]),
                assay_name=ASSAY,
                reml=True,
                ddf=spec["ddf"],
                n_jobs=N_JOBS,
                contrasts=contrasts,
                keep=keep,
            )
            fit_eb = dp.ebayes(fit)
        seconds = time.perf_counter() - started
        messages = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
        print(f"  {layer} {run}: {len(genes[run])} genes, {seconds:.1f} s")
        for message in messages:
            print(f"    warning: {message[:200]}")
        out[run] = dict(fit=fit, fit_eb=fit_eb, contrasts=contrasts, Y=Y[run], warnings=messages)
    return out


def tidy_run(result: dict, run: str, ref: dict) -> dict:
    """dreampy's results of a run as frames by gene, with R's column names."""
    fit, fit_eb = result["fit"], result["fit_eb"]
    model = MODELS[RUNS[run]["model"]]
    genes = [str(g) for g in fit.gene_names]
    columns = [r_name_of(name, model["variables"]) for name in fit.test_names]
    expected = list(ref["fit"][run]["estimate"].columns)
    if sorted(columns) != sorted(expected):
        raise AssertionError(
            f"{run}: dreampy's columns, as R names them, are {columns}; R has {expected}."
        )

    def frame(values):
        return pd.DataFrame(np.asarray(values, dtype=float), index=genes, columns=columns)

    status = pd.Series([FitStatus(int(s)).name.lower() for s in fit.fit_status], index=genes)
    by_gene = pd.DataFrame(
        {
            "status": status,
            "sigma": np.asarray(fit.sigma, dtype=float),
            "rdf": np.asarray(fit.df_resid_eb, dtype=float),
            "s2_post": np.asarray(fit_eb.s2_post, dtype=float),
            "ddf_method_used": [None if m is None else str(m) for m in fit.ddf_method_used],
        },
        index=genes,
    )
    for grouping in model["grouping"]:
        by_gene[f"theta_{grouping}"] = np.asarray(fit.theta[grouping], dtype=float)
    out = dict(
        genes=genes,
        columns=columns,
        gene=by_gene,
        s2_prior=float(fit_eb.s2_prior),
        df_prior=float(fit_eb.df_prior),
        estimate=frame(fit.coefficients),
        stdev_unscaled=frame(fit.stdev_unscaled),
        df_residual=frame(fit.df_resid_test),
        df_total=frame(fit_eb.df_total),
        t=frame(fit_eb.t),
        p_value=frame(fit_eb.p_value),
        lods=frame(fit_eb.lods),
    )
    if result["contrasts"] is not None:
        L = result["contrasts"].copy()
        L.index = [r_name_of(name, model["variables"]) for name in L.index]
        out["contrast_matrix"] = L
    if run == "sex_age_satterthwaite":
        if fit.residuals is None:
            raise AssertionError(f"{run}: the fit holds no residuals though keep named them.")
        out["residuals"] = pd.DataFrame(
            np.asarray(fit.residuals, dtype=float), index=genes, columns=ref["samples"]
        )
    return out


def classify(tidy: dict, run: str, ref: dict, layer: str) -> dict:
    """
    Which genes of a run are compared, and the tables of what is only
    reported: status against R's, and the Kenward-Roger method against R's.
    """
    model = MODELS[RUNS[run]["model"]]
    r_gene = ref["gene"][run]
    py_gene = tidy["gene"]
    shared = [g for g in tidy["genes"] if g in r_gene.index]
    not_in_r = [g for g in tidy["genes"] if g not in r_gene.index]
    not_in_py = [g for g in r_gene.index if g not in set(tidy["genes"])]

    status = py_gene.loc[shared, "status"]
    usable = status.isin(["success", "boundary"])
    theta_columns = [f"theta_{g}" for g in model["grouping"]]
    r_singular = (r_gene.loc[shared, theta_columns] < R_SINGULAR_TOL).any(axis=1)

    for r_state in (False, True):
        for py_state in sorted(set(status)):
            count = int(((r_singular == r_state) & (status == py_state)).sum())
            STATUS_ROWS.append(
                dict(
                    layer=layer,
                    run=run,
                    r_status="singular" if r_state else "not_singular",
                    dreampy_status=py_state,
                    n_genes=count,
                )
            )
    py_boundary = status == "boundary"
    boundary_disagree = [g for g in shared if usable[g] and r_singular[g] != py_boundary[g]]
    unusable = [g for g in shared if not usable[g]]
    for gene in boundary_disagree + unusable:
        row = dict(
            layer=layer,
            run=run,
            gene=gene,
            kind="no_usable_fit" if gene in unusable else "boundary",
            r="singular" if r_singular[gene] else "not_singular",
            dreampy=status[gene],
        )
        for column in theta_columns:
            row[f"r_{column}"] = r_gene.loc[gene, column]
            row[f"dreampy_{column}"] = py_gene.loc[gene, column]
        DISAGREEMENTS.append(row)

    kr_disagree, df_not_computed, py_left, r_left = [], [], [], []
    if RUNS[run]["ddf"] == "Kenward-Roger":
        labels = py_gene.loc[shared, "ddf_method_used"].fillna("")
        used = r_gene.loc[shared, "covariance_dream_used"]
        known = used.isin(["adjusted", "unadjusted"])
        py_left = [g for g in shared if usable[g] and labels[g].startswith("Satterthwaite")]
        r_left = [g for g in shared if used[g] == "unadjusted"]
        df_not_computed = [g for g in shared if "df not computed" in labels[g]]
        kr_disagree = [
            g for g in shared if usable[g] and known[g] and ((g in py_left) != (g in r_left))
        ]
        for gene in sorted(set(kr_disagree) | set(df_not_computed)):
            DISAGREEMENTS.append(
                dict(
                    layer=layer,
                    run=run,
                    gene=gene,
                    kind="kenward_roger" if gene in kr_disagree else "df_not_computed",
                    r=used[gene],
                    dreampy=labels[gene],
                )
            )

    compared = [g for g in shared if usable[g]]
    interior = [g for g in compared if not r_singular[g] and not py_boundary[g]]
    return dict(
        compared=compared,
        compared_matrix=[g for g in compared if g not in set(kr_disagree)],
        interior=interior,
        unusable=unusable,
        not_in_r=not_in_r,
        not_in_py=not_in_py,
        boundary_disagree=boundary_disagree,
        kr_disagree=kr_disagree,
        df_not_computed=df_not_computed,
        py_left=py_left,
        r_left=r_left,
        n_shared=len(shared),
    )


def write_run(tidy: dict, run: str, ref: dict, layer: str) -> None:
    """dreampy's tables of a run, in the layout of R's files."""
    kind = ref["fit"][run]["kind"]
    subset = set(ref["subset"])
    frames = []
    for column in list(ref["fit"][run]["estimate"].columns):
        genes = [g for g in tidy["genes"] if kind[column] == "contrast" or g in subset]
        frame = pd.DataFrame({"run": run, "gene": genes, "column": column, "kind": kind[column]})
        for quantity in COLUMN_QUANTITIES:
            frame[quantity] = tidy[quantity].loc[genes, column].to_numpy()
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(
        OUT_DIR / f"{ASSAY}_py_fit_{layer}_{run}.csv", index=False, float_format="%.17g"
    )
    by_gene = tidy["gene"].copy()
    by_gene.insert(0, "run", run)
    by_gene.to_csv(
        OUT_DIR / f"{ASSAY}_py_gene_{layer}_{run}.csv", index_label="gene", float_format="%.17g"
    )
    if "residuals" in tidy:
        model = RUNS[run]["model"]
        tidy["residuals"].to_csv(
            OUT_DIR / f"{ASSAY}_py_residuals_{layer}_{model}.csv",
            index_label="gene",
            float_format="%.17g",
        )


def finish_layer(results: dict, ref: dict, layer: str) -> dict:
    out = {}
    for run in RUN_NAMES:
        tidy = tidy_run(results[run], run, ref)
        tidy["classes"] = classify(tidy, run, ref, layer)
        tidy["warnings"] = results[run]["warnings"]
        write_run(tidy, run, ref, layer)
        PRIOR_ROWS.append(
            dict(layer=layer, run=run, s2_prior=tidy["s2_prior"], df_prior=tidy["df_prior"])
        )
        out[run] = tidy
    LAYER_GENES[layer] = {run: len(out[run]["genes"]) for run in RUN_NAMES}
    return out


def _check_out_dir() -> None:
    """
    Stop before anything is written to a folder the run must not write into.

    See run_folders.check_output_folder. The R reference, the inputs and the R
    references of Wells 2025 are refused whatever the switch says.
    """
    check_output_folder(
        OUT_DIR,
        DATA_DIR / ASSAY,
        OVERWRITE_SWITCH,
        refused=[
            (REF_DIR, f"the R reference of {ASSAY}"),
            (INPUT_DIR, f"the inputs of {ASSAY}"),
            (DREAMLET_REF_DIR, "the R references of Wells 2025"),
        ],
    )


def _run_info() -> dict:
    """The settings of the run, beside its outputs."""
    defaults = inspect.signature(dp.fit_models).parameters
    return {
        "dataset": "wells2025",
        "assay": ASSAY,
        "config": "default",
        "restart": defaults["restart"].default,
        "boundary_check": defaults["boundary_check"].default,
        # None: no upper bound on theta.
        "theta_upper": None
        if np.isinf(defaults["theta_upper"].default)
        else float(defaults["theta_upper"].default),
        "weights_estimator": "ML",
        "fit_estimator": "REML",
        "span": SPAN,
        "min_count": MIN_COUNT,
        "min_prop": MIN_PROP,
        "models": {name: model["formula"] for name, model in MODELS.items()},
        "runs": {name: dict(run) for name, run in RUNS.items()},
        "layers_run": sorted(LAYER_SECONDS),
        "n_jobs": N_JOBS,
        "dreampy_version": getattr(dp, "__version__", "unknown"),
        "ref_dir": str(REF_DIR),
        "input_dir": str(INPUT_DIR),
        "out_dir": str(OUT_DIR),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seconds": {layer: round(seconds, 1) for layer, seconds in LAYER_SECONDS.items()},
        "n_genes": LAYER_GENES,
    }


def _write_reports() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "run_info.json").write_text(json.dumps(_run_info(), indent=2) + "\n")
    if METRICS:
        pd.DataFrame(METRICS).to_csv(OUT_DIR / f"{ASSAY}_py_metrics.csv", index=False)
    if STATUS_ROWS:
        pd.DataFrame(STATUS_ROWS).to_csv(OUT_DIR / f"{ASSAY}_py_status.csv", index=False)
    if PRIOR_ROWS:
        pd.DataFrame(PRIOR_ROWS).to_csv(
            OUT_DIR / f"{ASSAY}_py_priors.csv", index=False, float_format="%.17g"
        )
    columns = ["layer", "run", "gene", "kind", "r", "dreampy"]
    frame = pd.DataFrame(DISAGREEMENTS) if DISAGREEMENTS else pd.DataFrame(columns=columns)
    frame.to_csv(OUT_DIR / f"{ASSAY}_py_disagreements.csv", index=False)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture(scope="session")
def reference():
    _check_out_dir()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref = load_reference()
    yield ref
    _write_reports()


@pytest.fixture(scope="session")
def layer_a(reference):
    """The four runs at R's own log2 counts per million and weights."""
    ref = reference
    started = time.perf_counter()
    subset = list(ref["logcpm"].index)
    Y, W, genes = {}, {}, {}
    for run, spec in RUNS.items():
        weights = ref["weights"][spec["model"]]
        if list(weights.index) != subset:
            raise ValueError("R's weights and log2 counts per million list different genes.")
        Y[run] = ref["logcpm"].to_numpy()
        W[run] = weights.to_numpy()
        genes[run] = subset
    print(f"\nLayer A: {len(subset)} genes at R's inputs")
    out = finish_layer(run_fits(Y, W, genes, ref, "layer_a"), ref, "layer_a")
    LAYER_SECONDS["layer_a"] = time.perf_counter() - started
    return out


@pytest.fixture(scope="session")
def layer_b(reference):
    """From the counts: normalisation, filter, weights, the four runs."""
    ref = reference
    samples = ref["samples"]
    counts_frame = read_matrix(INPUT_DIR / f"{ASSAY}_counts.csv", samples)
    counts = counts_frame.to_numpy(dtype=float)
    all_genes = list(counts_frame.index)
    print(f"\nLayer B: {counts.shape[0]} genes, {counts.shape[1]} samples")

    started = time.perf_counter()
    lib_size = counts.sum(axis=0)
    norm_factors = np.asarray(dp.compute_tmm_factors(counts, lib_size=lib_size), dtype=float)
    keep = np.asarray(
        dp.filter_by_expr(
            counts,
            lib_size=lib_size,
            norm_factors=norm_factors,
            min_count=MIN_COUNT,
            min_prop=MIN_PROP,
        ),
        dtype=bool,
    )
    kept = [g for g, k in zip(all_genes, keep, strict=True) if k]
    kept_counts = counts[keep, :]
    logcpm = np.asarray(
        dp.log2cpm(kept_counts, lib_size=lib_size, norm_factors=norm_factors), dtype=float
    )
    pre = dict(
        all_genes=all_genes,
        keep=keep,
        kept=kept,
        lib_size=lib_size,
        norm_factors=norm_factors,
        logcpm=pd.DataFrame(logcpm, index=kept, columns=samples),
        weights={},
        no_weights={},
    )
    for model_name, model in MODELS.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            weights, info = dp.estimate_weights(
                logcpm,
                model["formula"],
                ref["metadata"],
                lib_size=lib_size,
                norm_factors=norm_factors,
                counts=kept_counts,
                span=SPAN,
                reml=False,
                n_jobs=N_JOBS,
            )
        for message in sorted({f"{w.category.__name__}: {w.message}" for w in caught}):
            print(f"    warning ({model_name} weights): {message[:200]}")
        pre["weights"][model_name] = pd.DataFrame(weights, index=kept, columns=samples)
        pre["no_weights"][model_name] = [
            g
            for g, flag in zip(kept, np.asarray(info["no_weights"], dtype=bool), strict=True)
            if flag
        ]
    print(f"  preprocessing and weights: {time.perf_counter() - started:.1f} s")

    in_subset = [g for g in kept if g in set(ref["subset"])]
    for model_name, weights in pre["weights"].items():
        weights.loc[in_subset].to_csv(
            OUT_DIR / f"{ASSAY}_py_weights_layer_b_{model_name}.csv",
            index_label="gene",
            float_format="%.17g",
        )
    Y, W, genes = {}, {}, {}
    for run, spec in RUNS.items():
        chosen = kept if run == ALL_GENES_RUN else in_subset
        Y[run] = pre["logcpm"].loc[chosen].to_numpy()
        W[run] = pre["weights"][spec["model"]].loc[chosen].to_numpy()
        genes[run] = chosen
    out = finish_layer(run_fits(Y, W, genes, ref, "layer_b"), ref, "layer_b")
    out["pre"] = pre
    LAYER_SECONDS["layer_b"] = time.perf_counter() - started
    return out


@pytest.fixture(scope="session")
def layers(request):
    """A layer by name, run only when a test asks for it."""

    def get(name):
        return request.getfixturevalue(name)

    return get


# =============================================================================
# Comparing
# =============================================================================


def _record(layer, run, quantity, n, max_abs, max_rel, gate, n_past, corr, passed):
    METRICS.append(
        dict(
            layer=layer,
            run=run,
            quantity=quantity,
            n_values=n,
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            pearson_r=corr,
            gate=gate,
            n_past_tolerance=n_past,
            passed=passed,
        )
    )


def _pair(py, r):
    py = np.asarray(py, dtype=float).ravel()
    r = np.asarray(r, dtype=float).ravel()
    if py.shape != r.shape:
        pytest.fail(f"Shapes differ: dreampy {py.shape}, R {r.shape}")
    return py, r


def compare(layer, run, quantity, py, r, gate, labels=None):
    """
    One comparison, by the rule of its layer. py and r are aligned arrays;
    labels, if given, names each value for the failure message.
    """
    py, r = _pair(py, r)
    if py.size == 0:
        pytest.fail(f"{layer} {run} {quantity}: nothing to compare")
    both_missing = ~np.isfinite(py) & ~np.isfinite(r)
    one_missing = np.isfinite(py) != np.isfinite(r)
    finite = np.isfinite(py) & np.isfinite(r)
    diff = np.abs(py[finite] - r[finite])
    scale = np.maximum(1.0, np.abs(r[finite]))
    max_abs = float(diff.max()) if diff.size else float("nan")
    max_rel = float((diff / scale).max()) if diff.size else float("nan")
    corr = float("nan")
    if diff.size > 2 and np.std(py[finite]) > 0 and np.std(r[finite]) > 0:
        corr = float(np.corrcoef(py[finite], r[finite])[0, 1])

    problems = []
    if one_missing.any():
        problems.append(f"{int(one_missing.sum())} values are finite in one and not the other")
    if layer == "layer_a":
        past = diff > TOL_A * scale
        n_past = int(past.sum())
        gate_text = f"|diff| <= {TOL_A} * max(1, |R|)"
        if n_past:
            where = np.flatnonzero(finite)[past]
            worst = where[np.argsort(-(diff / scale)[past])][:10]
            named = (
                ", ".join(f"{labels[i]} ({py[i]:.6g} vs {r[i]:.6g})" for i in worst)
                if labels is not None
                else ""
            )
            problems.append(f"{n_past} of {diff.size} values past the tolerance: {named}")
    else:
        n_past = 0
        gate_text = ", ".join(f"{k}={v}" for k, v in gate.items() if v is not None)
        if "rtol" in gate:
            past = diff > gate["rtol"] * np.abs(r[finite])
            n_past = int(past.sum())
            if n_past:
                problems.append(f"{n_past} of {diff.size} values past rtol={gate['rtol']}")
        if gate.get("corr_min") is not None and not (corr >= gate["corr_min"]):
            problems.append(f"correlation {corr:.6f} below {gate['corr_min']}")
        if gate.get("atol") is not None and gate.get("frac_max") is not None:
            n_past = int((diff > gate["atol"]).sum())
            fraction = n_past / diff.size
            if fraction > gate["frac_max"]:
                problems.append(
                    f"{fraction:.4%} of values past atol={gate['atol']}, "
                    f"more than {gate['frac_max']:.2%}"
                )
    passed = not problems
    _record(layer, run, quantity, int(diff.size), max_abs, max_rel, gate_text, n_past, corr, passed)
    print(
        f"  {layer} {run} {quantity}: n={diff.size}, max |diff|={max_abs:.3g}, "
        f"max relative={max_rel:.3g}, r={corr:.6f}, both missing={int(both_missing.sum())}"
    )
    if problems:
        pytest.fail(f"{layer} {run} {quantity}: " + "; ".join(problems))


def aligned(py_frame, r_frame, genes, columns):
    """Values of the two frames for the same genes and columns, with labels."""
    genes = [g for g in genes if g in r_frame.index]
    py = py_frame.loc[genes, columns].to_numpy(dtype=float)
    r = r_frame.loc[genes, columns].to_numpy(dtype=float)
    labels = [f"{g}/{c}" for g in genes for c in columns]
    return py, r, labels


def columns_compared(run, quantity, ref):
    """The columns of a run a quantity is compared on."""
    kind = ref["fit"][run]["kind"]
    columns = list(ref["fit"][run]["estimate"].columns)
    if quantity == "p_value" and RUNS[run]["model"] == "tissue_age":
        # The coefficients of this model test expression against zero.
        columns = [c for c in columns if kind[c] == "contrast"]
    return columns


# =============================================================================
# Tests: what both layers share
# =============================================================================


@skip_no_reference
class TestFits:
    @pytest.mark.parametrize("layer", LAYERS)
    def test_contrast_matrix_is_r_matrix(self, layers, reference, layer):
        tidy = layers(layer)["tissue_age_satterthwaite"]
        L = tidy["contrast_matrix"]
        R = reference["contrasts"]
        assert sorted(L.index) == sorted(R.index)
        assert sorted(L.columns) == sorted(R.columns)
        gap = np.abs(L.loc[R.index, R.columns].to_numpy() - R.to_numpy()).max()
        assert gap <= 1e-12, f"The contrast matrix differs from R's by up to {gap}"

    @pytest.mark.parametrize("layer", LAYERS)
    @pytest.mark.parametrize("run", RUN_NAMES)
    def test_contrasts_come_before_coefficients_as_in_r(self, layers, reference, layer, run):
        tidy = layers(layer)[run]
        assert tidy["columns"] == list(reference["fit"][run]["estimate"].columns)

    @pytest.mark.parametrize("layer", LAYERS)
    @pytest.mark.parametrize("run", RUN_NAMES)
    def test_same_genes_as_r(self, layers, reference, layer, run):
        classes = layers(layer)[run]["classes"]
        assert not classes["not_in_r"], f"Genes R did not fit: {classes['not_in_r'][:10]}"
        expected = set(reference["gene"][run].index)
        if layer == "layer_a":
            expected &= set(reference["subset"])
        missing = [g for g in classes["not_in_py"] if g in expected]
        assert not missing, f"Genes R fitted and dreampy was not given: {missing[:10]}"

    @pytest.mark.parametrize("layer", LAYERS)
    @pytest.mark.parametrize("run", RUN_NAMES)
    @pytest.mark.parametrize("quantity", list(COLUMN_QUANTITIES))
    def test_column_quantity(self, layers, reference, layer, run, quantity):
        if layer == "layer_a" and run in LAYER_A_PRIOR_FROM and quantity in MODERATED_QUANTITIES:
            pytest.skip("R made this run on every gene: its prior is not that of the subset")
        tidy = layers(layer)[run]
        classes = tidy["classes"]
        genes = classes["compared_matrix"] if quantity in MATRIX_QUANTITIES else classes["compared"]
        r_frame = reference["fit"][run][quantity]
        kind = reference["fit"][run]["kind"]
        columns = columns_compared(run, quantity, reference)
        subset = set(reference["subset"])
        py_all, r_all, labels = [], [], []
        # R wrote the coefficient columns for the genes of the subset only.
        for group in ("contrast", "coefficient"):
            group_columns = [c for c in columns if kind[c] == group]
            group_genes = genes if group == "contrast" else [g for g in genes if g in subset]
            if not group_columns or not group_genes:
                continue
            py, r, names = aligned(tidy[quantity], r_frame, group_genes, group_columns)
            py_all.append(py.ravel())
            r_all.append(r.ravel())
            labels.extend(names)
        compare(
            layer,
            run,
            quantity,
            np.concatenate(py_all),
            np.concatenate(r_all),
            COLUMN_QUANTITIES[quantity],
            labels,
        )

    @pytest.mark.parametrize("layer", LAYERS)
    @pytest.mark.parametrize("run", RUN_NAMES)
    @pytest.mark.parametrize("quantity", list(GENE_QUANTITIES))
    def test_gene_quantity(self, layers, reference, layer, run, quantity):
        tidy = layers(layer)[run]
        genes = tidy["classes"]["compared"]
        r_run = run
        if layer == "layer_a" and quantity == "s2_post":
            r_run = LAYER_A_PRIOR_FROM.get(run, run)
        py = tidy["gene"].loc[genes, quantity].to_numpy()
        r = reference["gene"][r_run].loc[genes, quantity].to_numpy()
        compare(layer, run, quantity, py, r, GENE_QUANTITIES[quantity], genes)

    @pytest.mark.parametrize("layer", LAYERS)
    @pytest.mark.parametrize("run", RUN_NAMES)
    def test_theta_where_neither_fit_is_singular(self, layers, reference, layer, run):
        tidy = layers(layer)[run]
        genes = tidy["classes"]["interior"]
        for grouping in MODELS[RUNS[run]["model"]]["grouping"]:
            column = f"theta_{grouping}"
            py = tidy["gene"].loc[genes, column].to_numpy()
            r = reference["gene"][run].loc[genes, column].to_numpy()
            compare(layer, run, column, py, r, AGREE_THETA, genes)

    @pytest.mark.parametrize("layer", LAYERS)
    @pytest.mark.parametrize("run", RUN_NAMES)
    @pytest.mark.parametrize("scalar", ["s2_prior", "df_prior"])
    def test_prior(self, layers, reference, layer, run, scalar):
        tidy = layers(layer)[run]
        gate = TOL_S2_PRIOR if scalar == "s2_prior" else TOL_DF_PRIOR
        r_run = LAYER_A_PRIOR_FROM.get(run, run) if layer == "layer_a" else run
        compare(
            layer, run, scalar, [tidy[scalar]], [reference["scalar"][r_run][scalar]], gate, [scalar]
        )

    @pytest.mark.parametrize("layer", LAYERS)
    def test_residuals(self, layers, reference, layer):
        run = "sex_age_satterthwaite"
        tidy = layers(layer)[run]
        genes = tidy["classes"]["compared"]
        py, r, labels = aligned(
            tidy["residuals"], reference["residuals"], genes, reference["samples"]
        )
        compare(layer, run, "residuals", py, r, AGREE_RESIDUALS, labels)


# =============================================================================
# Tests: what is reported, with its caps
# =============================================================================


@skip_no_reference
class TestReported:
    @pytest.mark.parametrize("layer", LAYERS)
    @pytest.mark.parametrize("run", RUN_NAMES)
    def test_boundary_status_differs_from_r_for_few_genes(self, layers, layer, run):
        classes = layers(layer)[run]["classes"]
        n = len(classes["boundary_disagree"])
        cap = int(np.floor(MAX_BOUNDARY_DISAGREEMENT * classes["n_shared"]))
        print(
            f"  {layer} {run}: boundary status differs for {n} genes (cap {cap}): "
            f"{classes['boundary_disagree'][:20]}"
        )
        assert n <= cap, (
            f"{n} genes differ from R in boundary status, more than {cap}: "
            f"{classes['boundary_disagree'][:20]}"
        )

    @pytest.mark.parametrize("layer", LAYERS)
    @pytest.mark.parametrize("run", KR_RUNS)
    def test_kenward_roger_is_left_as_in_r_for_all_but_few_genes(self, layers, layer, run):
        classes = layers(layer)[run]["classes"]
        n = len(classes["kr_disagree"])
        cap = int(np.floor(MAX_KR_DISAGREEMENT * classes["n_shared"]))
        print(
            f"  {layer} {run}: R leaves Kenward-Roger for {classes['r_left']}, dreampy for "
            f"{classes['py_left']}; they differ on {n} genes (cap {cap})"
        )
        assert n <= cap, (
            f"R and dreampy differ on leaving Kenward-Roger for {n} genes, more than {cap}: "
            f"{classes['kr_disagree'][:20]}"
        )

    def test_layer_a_leaves_kenward_roger_for_the_gene_r_leaves_it_for(self, layer_a):
        run, gene = KR_GENE_R_LEAVES
        classes = layer_a[run]["classes"]
        assert gene in classes["r_left"], f"The reference does not leave Kenward-Roger for {gene}."
        label = layer_a[run]["gene"].loc[gene, "ddf_method_used"]
        assert gene in classes["py_left"], (
            f"{gene}: R leaves Kenward-Roger, its adjusted matrix not being positive definite; "
            f"dreampy reports '{label}'."
        )

    @pytest.mark.parametrize("run", KR_RUNS)
    def test_layer_a_computes_every_kenward_roger_degree_of_freedom(self, layer_a, run):
        genes = layer_a[run]["classes"]["df_not_computed"]
        assert not genes, f"Degrees of freedom not computed for: {genes[:20]}"

    @pytest.mark.parametrize("run", RUN_NAMES)
    def test_layer_a_has_a_usable_fit_for_every_gene(self, layer_a, run):
        genes = layer_a[run]["classes"]["unusable"]
        assert not genes, f"No usable fit for: {genes[:20]}"

    @pytest.mark.parametrize("run", RUN_NAMES)
    def test_layer_b_genes_without_a_usable_fit_are_listed(self, layer_b, run):
        classes = layer_b[run]["classes"]
        print(
            f"  layer_b {run}: no usable fit for {len(classes['unusable'])} genes: "
            f"{classes['unusable'][:20]}; degrees of freedom not computed for "
            f"{len(classes['df_not_computed'])}"
        )
        # At most the share of values a gate lets differ.
        assert len(classes["unusable"]) <= 0.01 * classes["n_shared"]


# =============================================================================
# Tests: the steps before the fits, layer B only
# =============================================================================


@skip_no_reference
class TestLayerBInputs:
    def test_layer_b_norm_factors(self, layer_b, reference):
        compare(
            "layer_b",
            "inputs",
            "norm_factors",
            layer_b["pre"]["norm_factors"],
            reference["norm_factors"],
            TOL_TMM,
            reference["samples"],
        )

    def test_layer_b_lib_size(self, layer_b, reference):
        compare(
            "layer_b",
            "inputs",
            "lib_size",
            layer_b["pre"]["lib_size"],
            reference["lib_size"],
            TOL_TMM,
            reference["samples"],
        )

    def test_layer_b_gene_filter(self, layer_b, reference):
        kept, r_kept = set(layer_b["pre"]["kept"]), set(reference["kept_genes"])
        assert kept == r_kept, (
            f"Kept only by dreampy: {sorted(kept - r_kept)[:10]}; "
            f"only by R: {sorted(r_kept - kept)[:10]}"
        )

    def test_layer_b_log2cpm(self, layer_b, reference):
        genes = list(reference["logcpm"].index)
        py, r, labels = aligned(
            layer_b["pre"]["logcpm"], reference["logcpm"], genes, reference["samples"]
        )
        compare("layer_b", "inputs", "log2cpm", py, r, TOL_LOG2CPM, labels)

    @pytest.mark.parametrize("model", list(MODELS))
    def test_layer_b_every_gene_has_weights(self, layer_b, model):
        without = layer_b["pre"]["no_weights"][model]
        assert not without, f"{model}: no weights for {without[:20]}"

    @pytest.mark.parametrize("model", list(MODELS))
    def test_layer_b_weights(self, layer_b, reference, model):
        r_frame = reference["weights"][model]
        py, r, labels = aligned(
            layer_b["pre"]["weights"][model], r_frame, list(r_frame.index), reference["samples"]
        )
        compare("layer_b", f"weights_{model}", "weights", py, r, AGREE_VOOM_WEIGHTS, labels)
