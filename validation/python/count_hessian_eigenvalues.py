"""
count_hessian_eigenvalues.py — on the validation data, how many fitted features
have a Satterthwaite Hessian with an eigenvalue its inverse leaves out?

A diagnostic, not a test and not part of the package. It changes nothing in
dreampy, computes no Hessian of its own and compares nothing with R.

Why
---
The Satterthwaite degrees of freedom need the inverse of the Hessian of the
deviance in the variance parameters. dreampy inverts it as lmerTest does: over
its eigenvalues above 1e-8 only. An eigenvalue below -1e-8 ("negative") or
within 1e-8 of zero ("near zero") marks a direction that is left out.

fit_models() already records, for every mixed-model feature whose Hessian was
computed, how many eigenvalues of each kind there were:

  fit.diagnostics[feature].hessian_negative
  fit.diagnostics[feature].hessian_near_zero

and, from the end of the same calculation, over the coefficients:

  fit.diagnostics[feature].df_not_computed     degrees of freedom that are NaN
  fit.diagnostics[feature].df_at_lower_limit   degrees of freedom held at 1

The validation scripts do not read these. This script runs the same pipeline
and tallies them, to answer one question: does the inversion rule act on any
feature of the two validation datasets?

What it does
------------
It runs the pipeline of validate_wells2025.py / validate_perez2022.py with the
default ("proposed") settings:

  pseudobulk -> filter_samples -> TMM -> filter_by_expr -> log2CPM ->
  weights (fitted by ML) -> fit (REML, Satterthwaite)

and reads the four counts of every feature from the fit. Nothing is recomputed.

Outputs, in --out (default validation/data/<dataset>/hessian_counts)
--------------------------------------------------------------------
  <dataset>_hessian_counts_by_assay.csv   one row per assay: the features by
                                          status, and how many have a count
                                          above zero
  <dataset>_hessian_counts_flagged.csv    one row per feature with any of the
                                          four counts above zero, and per
                                          feature with a usable fit and no
                                          counts. A header alone if there is
                                          none
  <dataset>_hessian_counts_run_info.json  the settings, the versions, the
                                          assays dropped by the sample filter,
                                          and the rows of the genes named with
                                          --genes

The rows of the genes named with --genes (default: BSG) are also printed,
whether or not they are flagged.

Reading the tally
-----------------
  n_hessian_negative, n_hessian_near_zero   features with that count above 0
  n_hessian_either                          features with either above 0: the
                                            features the inversion rule acts on
  n_without_counts                          features whose Hessian was not
                                            computed. Expected for a feature
                                            with no usable fit (low_df, failed)
  n_usable_without_counts                   features with a usable fit (success
                                            or boundary) and no counts. Not
                                            expected: each is listed in the
                                            flagged file with reason
                                            "usable fit without counts"

The limit of 1e-8 is absolute, as lmerTest's is, so the counts depend on the
units of the response. Both datasets are in log2 counts per million.

Usage
-----
  python validation/python/count_hessian_eigenvalues.py --dataset perez2022
  python validation/python/count_hessian_eigenvalues.py --dataset wells2025
  python validation/python/count_hessian_eigenvalues.py --dataset perez2022 --assays PB

Each takes about the time of one validation fit of that dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# Constants
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent

# The pipeline constants of the two validation scripts. They must stay equal to
# those in validate_wells2025.py and validate_perez2022.py.
DATASETS = {
    "wells2025": dict(
        formula="~ age_groups + (1|donor_id) + (1|tissue_abbrev)",
        groupby=["MMoCHi_annotation", "donor_id", "tissue_abbrev"],
    ),
    "perez2022": dict(
        formula="~ sle + (1 | donor_id) + (1 | Processing_Cohort)",
        groupby=["author_cell_type", "sample_id"],
    ),
}
ASSAY_COL = "assays"
MIN_CELLS = 20
MIN_SAMPLES = 4
MIN_COUNT = 5
MIN_PROP = 0.4
WEIGHTS_SPAN = 0.5
WEIGHTS_REML = False  # the weights are fitted by ML, as in the R references
FIT_REML = True
FIT_SETTINGS = dict(restart=True, boundary_check="step")  # the "proposed" config

# The four counts read from each feature's diagnostics.
COUNT_FIELDS = ("hessian_negative", "hessian_near_zero", "df_not_computed", "df_at_lower_limit")

# Statuses of a fit that is reported. A feature with one of these is expected
# to carry the counts.
USABLE_STATUSES = ("success", "boundary")

DEFAULT_GENES = ("BSG",)

BY_ASSAY_COLUMNS = [
    "dataset",
    "assay",
    "n_samples",
    "n_features",
    "n_success",
    "n_boundary",
    "n_low_df",
    "n_failed",
    "n_other_status",
    "n_with_counts",
    "n_hessian_negative",
    "n_hessian_near_zero",
    "n_hessian_either",
    "n_df_not_computed",
    "n_df_at_lower_limit",
    "n_without_counts",
    "n_usable_without_counts",
]


# =============================================================================
# Reading one fit
# =============================================================================


def _count(record, name: str) -> float:
    """One count of a feature's diagnostics as a number; NaN where there is none."""
    value = getattr(record, name, None) if record is not None else None
    if value is None:
        return float("nan")
    value = float(value)
    if not np.isfinite(value) or value < 0 or value != int(value):
        raise ValueError(f"{name} is {value!r}; a count was expected")
    return value


def feature_table(fit, dataset: str, assay: str) -> pd.DataFrame:
    """
    One row per feature of a mixed-model fit: its status, its four counts, its
    variance parameters and its residual degrees of freedom.

    Raises
    ------
    ValueError
        If the fit has no random effect, has no diagnostics at all, or its
        arrays do not have one entry per feature.
    """
    import dreampy as dp

    names = [str(g) for g in np.asarray(fit.gene_names)]
    n_features = len(names)
    if len(set(names)) != n_features:
        raise ValueError(f"{assay}: the fit has feature names that are not unique")
    if fit.method != "lmm" or fit.theta is None:
        raise ValueError(f"{assay}: the fit has no random effect, so there is no Hessian to count")
    if not fit.diagnostics:
        raise ValueError(
            f"{assay}: the fit has no diagnostics for any feature. The counts are "
            f"written by fit_models() for a mixed model; this is not the pipeline expected."
        )
    status = np.asarray(fit.fit_status)
    if status.shape != (n_features,):
        raise ValueError(f"{assay}: fit_status has shape {status.shape}, not ({n_features},)")

    table = pd.DataFrame(
        dict(
            dataset=dataset,
            assay=assay,
            feature=names,
            status=[dp.FitStatus(int(s)).name.lower() for s in status],
            has_diagnostics=[name in fit.diagnostics for name in names],
        )
    )
    for field in COUNT_FIELDS:
        table[field] = [_count(fit.diagnostics.get(name), field) for name in names]

    for grouping, values in fit.theta.items():
        values = np.asarray(values, dtype=float)
        if values.shape != (n_features,):
            raise ValueError(f"{assay}: theta of {grouping} has shape {values.shape}")
        table[f"theta_{grouping}"] = values
    rdf = np.asarray(fit.df_resid_eb, dtype=float)
    table["df_residual"] = rdf if rdf.shape == (n_features,) else np.nan
    return table


def flag_reasons(table: pd.DataFrame) -> pd.Series:
    """
    Why each feature is listed, as text; empty for a feature that is not.

    A feature is listed for each count above zero, and for a usable fit that
    carries no Hessian counts.
    """
    reasons = pd.Series([""] * len(table), index=table.index, dtype=object)
    for field in COUNT_FIELDS:
        hit = table[field] > 0  # NaN compares false
        reasons[hit] = reasons[hit] + field + "; "
    usable = table["status"].isin(USABLE_STATUSES)
    no_counts = table["hessian_negative"].isna() | table["hessian_near_zero"].isna()
    orphan = usable & no_counts
    reasons[orphan] = reasons[orphan] + "usable fit without counts; "
    return reasons.str.rstrip("; ")


def tally(table: pd.DataFrame, n_samples: int) -> dict:
    """The row of one assay for the by-assay file."""
    status = table["status"]
    with_counts = table["hessian_negative"].notna() & table["hessian_near_zero"].notna()
    negative = table["hessian_negative"] > 0
    near_zero = table["hessian_near_zero"] > 0
    known = ("success", "boundary", "low_df", "failed")
    return dict(
        dataset=table["dataset"].iloc[0],
        assay=table["assay"].iloc[0],
        n_samples=int(n_samples),
        n_features=len(table),
        n_success=int((status == "success").sum()),
        n_boundary=int((status == "boundary").sum()),
        n_low_df=int((status == "low_df").sum()),
        n_failed=int((status == "failed").sum()),
        n_other_status=int((~status.isin(known)).sum()),
        n_with_counts=int(with_counts.sum()),
        n_hessian_negative=int(negative.sum()),
        n_hessian_near_zero=int(near_zero.sum()),
        n_hessian_either=int((negative | near_zero).sum()),
        n_df_not_computed=int((table["df_not_computed"] > 0).sum()),
        n_df_at_lower_limit=int((table["df_at_lower_limit"] > 0).sum()),
        n_without_counts=int((~with_counts).sum()),
        n_usable_without_counts=int((status.isin(USABLE_STATUSES) & ~with_counts).sum()),
    )


def _json_ready(row: dict) -> dict:
    """A table row with NaN as None and numpy numbers as Python numbers."""
    out = {}
    for key, value in row.items():
        if isinstance(value, (np.floating, float)):
            out[key] = None if not np.isfinite(value) else float(value)
        elif isinstance(value, (np.integer,)):
            out[key] = int(value)
        elif isinstance(value, (np.bool_,)):
            out[key] = bool(value)
        else:
            out[key] = value
    return out


# =============================================================================
# The run
# =============================================================================


def _assay_names(pb) -> list[str]:
    """The assays of a pseudobulk object, or an empty list if it has no such column."""
    obs = getattr(pb, "obs", None)
    if obs is None or ASSAY_COL not in obs:
        return []
    return sorted(str(a) for a in pd.unique(obs[ASSAY_COL]))


def _shown(path: Path) -> str:
    """A path relative to the repository where it is inside it."""
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def run(dataset: str, out_dir: Path, assays, genes, n_jobs: int, input_h5ad: Path) -> None:
    if not Path(input_h5ad).exists():
        raise FileNotFoundError(
            f"{input_h5ad} not found. Run preprocess_{dataset}.py first, or pass --input."
        )

    import scanpy as sc

    import dreampy as dp

    settings = DATASETS[dataset]
    formula = settings["formula"]
    data_dir = REPO_ROOT / "validation" / "data" / dataset
    protected = [data_dir] + [
        data_dir / name for name in ("r_ref", "v0_1_2", "v0_2_0", "timing", "comparisons")
    ]
    for folder in protected:
        if out_dir.resolve() == folder.resolve():
            raise RuntimeError(f"{out_dir} holds other outputs. Pass another folder with --out.")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"dataset {dataset}; formula {formula}; settings {FIT_SETTINGS}; outputs {out_dir}")
    started = time.perf_counter()

    ad = sc.read_h5ad(input_h5ad)
    pb = dp.aggregate_pseudobulk(ad, groupby=settings["groupby"])
    assays_before = _assay_names(pb)
    with warnings.catch_warnings():
        # filter_samples warns of each assay it drops; they are listed below.
        warnings.simplefilter("ignore", UserWarning)
        pb = dp.filter_samples(pb, min_cells=MIN_CELLS, min_samples=MIN_SAMPLES)
    pb = dp.compute_tmm_factors(pb, assay_col=ASSAY_COL)
    assays_dict = dp.filter_by_expr(pb, assay_col=ASSAY_COL, min_count=MIN_COUNT, min_prop=MIN_PROP)
    dropped = sorted(set(assays_before) - {str(name) for name in assays_dict})
    if dropped:
        print(f"assays dropped by the sample or gene filter: {dropped}")

    if assays:
        unknown = sorted(set(assays) - set(assays_dict))
        if unknown:
            raise ValueError(f"no such assay: {unknown}. The assays are {sorted(assays_dict)}")
        assays_dict = {name: assays_dict[name] for name in assays}
    if not assays_dict:
        raise RuntimeError("no assay is left after the filters")

    tables = []
    rows = []
    for assay_name, assay_pb in assays_dict.items():
        t0 = time.perf_counter()
        assay_pb = dp.log2cpm(assay_pb)
        assay_pb = dp.estimate_weights(
            assay_pb,
            formula=formula,
            reml=WEIGHTS_REML,
            n_jobs=n_jobs,
            span=WEIGHTS_SPAN,
            **FIT_SETTINGS,
        )
        fit = dp.fit_models(
            assay_pb,
            formula=formula,
            n_jobs=n_jobs,
            reml=FIT_REML,
            assay_name=assay_name,
            ddf="Satterthwaite",
            **FIT_SETTINGS,
        )
        table = feature_table(fit, dataset, str(assay_name))
        table["reason"] = flag_reasons(table)
        row = tally(table, n_samples=np.asarray(fit.design_matrix).shape[0])
        tables.append(table)
        rows.append(row)
        print(
            f"  {assay_name}: {row['n_samples']} samples, {row['n_features']} features; "
            f"negative {row['n_hessian_negative']}, near zero {row['n_hessian_near_zero']}, "
            f"without counts {row['n_without_counts']} "
            f"(usable among them {row['n_usable_without_counts']}); "
            f"{time.perf_counter() - t0:.0f} s"
        )

    features = pd.concat(tables, ignore_index=True)
    by_assay = pd.DataFrame(rows, columns=BY_ASSAY_COLUMNS)
    flagged = features[features["reason"] != ""].drop(columns=["has_diagnostics"])

    genes = [str(g) for g in (genes or [])]
    named = features[features["feature"].isin(genes)]
    absent = {
        gene: sorted(set(by_assay["assay"]) - set(named.loc[named["feature"] == gene, "assay"]))
        for gene in genes
    }

    stem = f"{dataset}_hessian_counts"
    by_assay.to_csv(out_dir / f"{stem}_by_assay.csv", index=False)
    flagged.to_csv(out_dir / f"{stem}_flagged.csv", index=False)

    run_info = dict(
        dataset=dataset,
        formula=formula,
        fit_settings=FIT_SETTINGS,
        weights_estimator="REML" if WEIGHTS_REML else "ML",
        fit_estimator="REML" if FIT_REML else "ML",
        assays=[str(name) for name in assays_dict],
        assays_dropped_by_the_filters=dropped,
        n_jobs=n_jobs,
        count_fields=list(COUNT_FIELDS),
        totals={
            column: int(by_assay[column].sum())
            for column in BY_ASSAY_COLUMNS
            if column.startswith("n_") and column != "n_samples"
        },
        named_genes=[_json_ready(r) for r in named.to_dict("records")],
        named_genes_absent_from=absent,
        dreampy_version=getattr(dp, "__version__", "unknown"),
        numpy_version=np.__version__,
        python_version=sys.version.split()[0],
        input=_shown(input_h5ad),
        seconds_total=round(time.perf_counter() - started, 1),
        timestamp=datetime.now().isoformat(timespec="seconds"),
    )
    (out_dir / f"{stem}_run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")

    with pd.option_context(
        "display.width", 250, "display.max_columns", 40, "display.max_rows", 200
    ):
        print()
        print("By assay")
        print(by_assay.drop(columns=["dataset"]).to_string(index=False))
        print()
        print("Totals")
        for column, value in run_info["totals"].items():
            print(f"  {column:<26} {value}")
        print()
        print(f"Flagged features: {len(flagged)}")
        if len(flagged):
            print(flagged.drop(columns=["dataset"]).to_string(index=False))
        for gene in genes:
            print()
            rows_of_gene = named[named["feature"] == gene]
            print(f"{gene}: in {len(rows_of_gene)} of {len(by_assay)} assays")
            if len(rows_of_gene):
                shown = rows_of_gene.drop(columns=["dataset", "has_diagnostics"])
                print(shown.to_string(index=False))
            if absent[gene]:
                print(f"  not a feature of: {absent[gene]}")
    print()
    print(f"wrote 3 files to {out_dir} in {run_info['seconds_total']} s")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--assays", nargs="*", default=None, help="only these assays")
    parser.add_argument(
        "--genes",
        nargs="*",
        default=list(DEFAULT_GENES),
        help="genes whose rows are printed whether or not they are flagged (default: BSG)",
    )
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--input", type=Path, default=None, help="the filtered .h5ad")
    parser.add_argument("--out", type=Path, default=None, help="the output folder")
    args = parser.parse_args(argv)

    data_dir = REPO_ROOT / "validation" / "data" / args.dataset
    input_h5ad = args.input or data_dir / f"{args.dataset}_filtered.h5ad"
    out_dir = args.out or data_dir / "hessian_counts"
    run(args.dataset, out_dir, args.assays, args.genes, args.n_jobs, input_h5ad)


if __name__ == "__main__":
    main()
