"""
export_cd4_treg_inputs.py — write the cd4_treg pseudobulk of Wells 2025 to files.

Three validations are made on the cd4_treg assay of Wells 2025, each against a
reference from R: contrasts, residuals and Kenward-Roger degrees of freedom.
validation/R/reference_cd4_treg.R makes the references. It runs in the R
environment of 0.2.0, which has no dreamlet, so it cannot aggregate the cells
itself. This script does that step and writes what R needs:

  cd4_treg_counts.csv       pseudobulk counts, genes in rows, samples in
                            columns: every gene of the dataset, and the
                            samples of the assay with at least MIN_CELLS cells
  cd4_treg_metadata.csv     one row per sample, in the order of the columns of
                            the counts: sample, donor_id, tissue_abbrev,
                            age_groups, sex, tissue_age, n_cells
  cd4_treg_gene_subset.csv  N_SUBSET genes drawn with seed SEED from the genes
                            that pass the gene filter of the R reference, for
                            the comparisons that are made on a subset
  cd4_treg_inputs_provenance.csv
                            key and value: what was read and the settings

tissue_age is tissue_abbrev, an underscore and age_groups, for example "spl_0".

Samples are named as R names them, "<donor_id>_<tissue_abbrev>", and written in
the order of the R reference of the assay,
validation/data/wells2025/r_ref/cd4_treg_ref_tmm_factors.csv. The script stops
unless its samples are exactly the samples of that file: the gene filter and
the normalisation factors of the reference were computed on them, and the R
script checks that it reproduces both from these counts.

Nothing is fitted here. The pseudobulk is made by dreampy's
aggregate_pseudobulk and filter_samples, as in validate_wells2025.py.

The script stops, and writes nothing, when:
  - a column it needs is not in the pseudobulk metadata. aggregate_pseudobulk
    keeps a column only if it has one value within every sample;
  - a value of donor_id, tissue_abbrev, age_groups or sex is missing;
  - age_groups has a value other than "0" and "1";
  - a donor has more than one value of age_groups or of sex;
  - sex has one value only, which would make it a constant column;
  - the samples are not those of the R reference;
  - a gene of the filter of the R reference is not in the dataset, or a gene
    name occurs twice;
  - a count of a cell of the assay is negative or is not a whole number.

Usage, from the repository root:

  python validation/python/export_cd4_treg_inputs.py

  # another output folder:
  python validation/python/export_cd4_treg_inputs.py path/to/folder

Input:   validation/data/wells2025/wells2025_filtered.h5ad
Output:  validation/data/wells2025/cd4_treg/inputs/

The counts file is about 6 MB and can be made again by this script, so it need
not be tracked.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent

DATASET = "wells2025"
DATA_DIR = REPO_ROOT / "validation" / "data" / DATASET
INPUT_H5AD = DATA_DIR / f"{DATASET}_filtered.h5ad"
REF_DIR = DATA_DIR / "r_ref"
DEFAULT_OUT_DIR = DATA_DIR / "cd4_treg" / "inputs"

ASSAY = "cd4_treg"
ASSAY_COLUMN = "MMoCHi_annotation"
GROUPBY = [ASSAY_COLUMN, "donor_id", "tissue_abbrev"]

# As in validate_wells2025.py and reference_wells2025.R.
MIN_CELLS = 20
MIN_SAMPLES = 4

SEED = 11
N_SUBSET = 500

REQUIRED = ["donor_id", "tissue_abbrev", "age_groups", "sex", "n_cells"]
AGE_GROUPS = {"0", "1"}


class ExportError(Exception):
    """The inputs cannot be written as they must be."""


def r_sample_name(name) -> str:
    """dreampy's "cd4_treg:582C:spl" as R's "582C_spl"."""
    parts = str(name).split(":")
    if len(parts) != len(GROUPBY):
        raise ExportError(
            f"Sample name {name!r} does not have the {len(GROUPBY)} parts of {GROUPBY}."
        )
    return "_".join(parts[1:])


def read_reference(ref_dir: Path) -> tuple[list[str], list[str]]:
    """The samples of the R reference, in its order, and the genes its filter keeps."""
    factors_path = ref_dir / f"{ASSAY}_ref_tmm_factors.csv"
    mask_path = ref_dir / f"{ASSAY}_ref_filter_mask.csv"
    for path in (factors_path, mask_path):
        if not path.exists():
            raise ExportError(f"The R reference file {path} was not found.")

    factors = pd.read_csv(factors_path, dtype={"sample_id": str})
    if "sample_id" not in factors.columns:
        raise ExportError(f"{factors_path} has no column 'sample_id'.")
    samples = [str(s) for s in factors["sample_id"]]
    if len(set(samples)) != len(samples):
        raise ExportError(f"{factors_path} names a sample twice.")

    mask = pd.read_csv(mask_path, dtype={"gene": str})
    if not {"gene", "keep"} <= set(mask.columns):
        raise ExportError(f"{mask_path} needs the columns 'gene' and 'keep'.")
    keep = mask["keep"]
    if keep.dtype != bool:
        keep = keep.astype(str).str.upper().map({"TRUE": True, "FALSE": False})
        if keep.isna().any():
            raise ExportError(f"{mask_path}: 'keep' has a value that is not TRUE or FALSE.")
    kept_genes = [str(g) for g in mask.loc[keep.to_numpy(dtype=bool), "gene"]]
    if len(set(kept_genes)) != len(kept_genes):
        raise ExportError(f"{mask_path} keeps a gene twice.")
    return samples, kept_genes


def pseudobulk_of_assay(ad):
    """The pseudobulk of the assay, with the samples that have enough cells."""
    import dreampy as dp

    if ASSAY_COLUMN not in ad.obs.columns:
        raise ExportError(f"The dataset has no column '{ASSAY_COLUMN}'.")
    cells = np.asarray(ad.obs[ASSAY_COLUMN].astype(str) == ASSAY)
    if not cells.any():
        raise ExportError(f"No cell has {ASSAY_COLUMN} == '{ASSAY}'.")
    # Only the cells of the assay are aggregated. The sums of a sample do not
    # depend on the cells of other assays.
    assay_cells = ad[cells].copy()
    # aggregate_pseudobulk converts its sums to whole numbers, so a count that
    # is not one has to be caught here, on the cells.
    check_counts(assay_cells.X, "of a cell")
    pb = dp.aggregate_pseudobulk(assay_cells, groupby=GROUPBY)
    pb = dp.filter_samples(pb, min_cells=MIN_CELLS, min_samples=MIN_SAMPLES)
    return pb, int(cells.sum())


def metadata_of(pb) -> pd.DataFrame:
    """One row per sample, checked. Raises ExportError on anything wrong."""
    obs = pb.obs
    missing = [c for c in REQUIRED if c not in obs.columns]
    if missing:
        raise ExportError(
            f"The pseudobulk metadata lacks {missing}. aggregate_pseudobulk keeps a column "
            f"only if it has one value within every sample, so a missing column is either "
            f"not in the dataset or varies between the cells of a sample. "
            f"Columns present: {sorted(map(str, obs.columns))}."
        )

    md = pd.DataFrame({"sample": [r_sample_name(name) for name in pb.obs_names]})
    for column in ("donor_id", "tissue_abbrev", "age_groups", "sex"):
        values = pd.Series(np.asarray(obs[column], dtype=object))
        absent = values.isna() | values.astype(str).str.strip().isin(["", "nan", "None", "NA"])
        if absent.any():
            raise ExportError(
                f"'{column}' is missing for {int(absent.sum())} sample(s), the first being "
                f"{md['sample'][absent.to_numpy()].iloc[0]}."
            )
        md[column] = values.astype(str).str.strip().to_numpy()
    md["n_cells"] = np.asarray(obs["n_cells"]).astype(int)

    if len(set(md["sample"])) != len(md):
        raise ExportError("Two samples have the same name.")
    expected = md["donor_id"] + "_" + md["tissue_abbrev"]
    if not (md["sample"] == expected).all():
        bad = md.loc[md["sample"] != expected, "sample"].iloc[0]
        raise ExportError(
            f"The sample '{bad}' is not named '<donor_id>_<tissue_abbrev>': a donor or a "
            f"tissue name may contain an underscore or a comma."
        )

    unknown = sorted(set(md["age_groups"]) - AGE_GROUPS)
    if unknown:
        raise ExportError(f"age_groups has values other than '0' and '1': {unknown}.")
    if set(md["age_groups"]) != AGE_GROUPS:
        raise ExportError("age_groups has one value only among the samples.")
    for column in ("age_groups", "sex"):
        per_donor = md.groupby("donor_id")[column].nunique()
        mixed = sorted(per_donor.index[per_donor > 1])
        if mixed:
            raise ExportError(f"These donors have more than one value of '{column}': {mixed}.")
    if md["sex"].nunique() < 2:
        raise ExportError(
            f"sex has one value only, '{md['sex'].iloc[0]}': it would be a constant column."
        )
    if (md["n_cells"] < MIN_CELLS).any():
        raise ExportError(f"A sample has fewer than {MIN_CELLS} cells after the filter.")

    md["tissue_age"] = md["tissue_abbrev"] + "_" + md["age_groups"]
    return md[["sample", "donor_id", "tissue_abbrev", "age_groups", "sex", "tissue_age", "n_cells"]]


def check_counts(X, what: str) -> None:
    """Raises ExportError unless every value is a whole number that is not negative."""
    values = X.data if sparse.issparse(X) else np.asarray(X)
    if values.dtype.kind not in "iufb":
        raise ExportError(f"The counts {what} are not numbers.")
    if not np.all(np.isfinite(values)):
        raise ExportError(f"A count {what} is not finite.")
    if (values < 0).any():
        raise ExportError(f"A count {what} is negative.")
    if not np.array_equal(values, np.round(values)):
        raise ExportError(
            f"A count {what} is not a whole number: the dataset may hold normalised values."
        )


def counts_of(pb) -> np.ndarray:
    """Samples by genes, whole numbers that are not negative."""
    X = pb.X
    X = X.toarray() if sparse.issparse(X) else np.asarray(X)
    if X.ndim != 2:
        raise ExportError(f"The counts have {X.ndim} dimensions.")
    check_counts(X, "of a sample")
    return X.astype(np.int64)


def draw_subset(kept_genes: list[str], n: int | None = None, seed: int = SEED) -> list[str]:
    """n of the kept genes, drawn without replacement, in the order of kept_genes."""
    n = N_SUBSET if n is None else n
    if n > len(kept_genes):
        raise ExportError(f"{n} genes were asked for and the filter keeps {len(kept_genes)}.")
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(kept_genes), size=n, replace=False))
    return [kept_genes[i] for i in chosen]


def build(ad, ref_samples: list[str], kept_genes: list[str]) -> dict:
    """Everything that is written, from the dataset and the R reference."""
    pb, n_cells = pseudobulk_of_assay(ad)

    genes = [str(g) for g in pb.var_names]
    if len(set(genes)) != len(genes):
        raise ExportError("A gene name occurs twice in the dataset.")
    absent = [g for g in kept_genes if g not in set(genes)]
    if absent:
        raise ExportError(
            f"{len(absent)} gene(s) that the filter of the R reference keeps are not in the "
            f"dataset, the first being {absent[0]}."
        )

    md = metadata_of(pb)
    counts = counts_of(pb)

    ours, theirs = set(md["sample"]), set(ref_samples)
    if ours != theirs:
        raise ExportError(
            f"The samples are not those of the R reference. {len(ours)} here, {len(theirs)} "
            f"there. Only here: {sorted(ours - theirs)[:10]}. Only in the reference: "
            f"{sorted(theirs - ours)[:10]}."
        )
    order = md.set_index("sample").index.get_indexer(ref_samples)
    md = md.iloc[order].reset_index(drop=True)
    counts = counts[order, :]

    return {
        "metadata": md,
        "counts": pd.DataFrame(counts.T, index=pd.Index(genes, name="gene"), columns=ref_samples),
        "subset": draw_subset(kept_genes),
        "n_cells_in_assay": n_cells,
        "n_kept_genes": len(kept_genes),
    }


def describe(built: dict) -> str:
    md = built["metadata"]
    table = pd.crosstab(md["tissue_abbrev"], md["age_groups"])
    table["total"] = table.sum(axis=1)
    donors = md.groupby("age_groups")["donor_id"].nunique().to_dict()
    lines = [
        (
            f"{ASSAY}: {built['n_cells_in_assay']} cells, {len(md)} samples, "
            f"{md['donor_id'].nunique()} donors, {built['counts'].shape[0]} genes"
        ),
        f"donors by age group: {donors}",
        f"samples by sex: {md['sex'].value_counts().to_dict()}",
        (
            f"levels of tissue_age: {md['tissue_age'].nunique()}, the smallest with "
            f"{int(md['tissue_age'].value_counts().min())} samples"
        ),
        "samples by tissue and age group:",
        table.to_string(),
        f"gene subset: {len(built['subset'])} of {built['n_kept_genes']} genes, seed {SEED}",
    ]
    return "\n".join(lines)


def write(built: dict, out_dir: Path, provenance: dict) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        out_dir / f"{ASSAY}_counts.csv",
        out_dir / f"{ASSAY}_metadata.csv",
        out_dir / f"{ASSAY}_gene_subset.csv",
        out_dir / f"{ASSAY}_inputs_provenance.csv",
    ]
    built["counts"].to_csv(paths[0])
    built["metadata"].to_csv(paths[1], index=False)
    pd.DataFrame({"gene": built["subset"]}).to_csv(paths[2], index=False)
    pd.DataFrame({"key": list(provenance), "value": [str(v) for v in provenance.values()]}).to_csv(
        paths[3], index=False
    )
    return paths


def main(argv: list[str]) -> int:
    out_dir = Path(argv[1]) if len(argv) > 1 else DEFAULT_OUT_DIR
    if out_dir.resolve() in (REF_DIR.resolve(), DATA_DIR.resolve()):
        print(f"The output folder {out_dir} is the dataset folder or its R references.")
        return 2
    if not INPUT_H5AD.exists():
        print(f"The dataset {INPUT_H5AD} was not found. Run this from a checkout that has it.")
        return 2

    import anndata

    import dreampy as dp

    try:
        ref_samples, kept_genes = read_reference(REF_DIR)
        ad = anndata.read_h5ad(INPUT_H5AD)
        built = build(ad, ref_samples, kept_genes)
    except ExportError as error:
        print(f"Stopped, nothing written: {error}")
        return 1

    provenance = {
        "script": "validation/python/export_cd4_treg_inputs.py",
        "dataset": INPUT_H5AD.name,
        "assay": ASSAY,
        "groupby": ";".join(GROUPBY),
        "min_cells": MIN_CELLS,
        "min_samples": MIN_SAMPLES,
        "seed": SEED,
        "n_subset": N_SUBSET,
        "n_samples": len(built["metadata"]),
        "n_genes": built["counts"].shape[0],
        "n_kept_genes": built["n_kept_genes"],
        "dreampy_version": dp.__version__,
        "numpy_version": np.__version__,
    }
    paths = write(built, out_dir, provenance)
    print(describe(built))
    print("Wrote:")
    for path in paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
