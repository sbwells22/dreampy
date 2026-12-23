"""
export_perez2022_weight_inputs.py — write four assays of Perez 2022 to files.

dreampy's precision weights differ from R's on some assays of Perez 2022. To
find which step of R's calculation they part at, validation/R/voom_trend_perez2022.R
runs R's own weights again and writes what lies between the counts and the
weights: the first fits, the points of the mean-variance trend, the trend line
and the weights. It runs in the R environment of 0.2.0, which has no dreamlet
and no zellkonverter, so it cannot read the .h5ad file or aggregate the cells.
This script does that step and writes what R needs, for each assay:

  <assay>_counts.csv     pseudobulk counts, genes in rows, samples in columns:
                         every gene of the dataset, in the order of the
                         dataset, and the samples of the assay with at least
                         MIN_CELLS cells, in the order of the R reference
  <assay>_metadata.csv   one row per sample, in the order of the columns of
                         the counts: sample_id, sle, donor_id,
                         Processing_Cohort, n_cells

and, once for all assays:

  weights_inputs_checksums.csv   file, bytes, md5: the MD5 checksum of every
                                 file above. The R script stops if a file it
                                 reads does not have the checksum written here.
  weights_inputs_provenance.csv  key and value: what was read and the settings

The assays are B, PB, pDC and Prolif. PB, pDC and Prolif are those whose
weights differ from R's; B is a baseline, an assay whose weights agree.

Samples are named as R names them, by sample_id, and written in the order of
the R reference of the assay, validation/data/perez2022/r_ref/<assay>_ref_tmm_factors.csv.
The script stops unless the samples are exactly the samples of that file, and
unless the genes are exactly those of <assay>_ref_filter_mask.csv in order:
the R script checks that it reproduces the normalisation factors and the gene
filter of the reference from these counts, and that check is only meaningful
on the same samples and genes.

Nothing is fitted here. The pseudobulk is made by dreampy's
aggregate_pseudobulk and filter_samples, as in validate_perez2022.py.

The script stops, and writes nothing, when:
  - the dataset or a file of the R reference is missing;
  - an assay is not among the assays of the pseudobulk;
  - a column it needs is not in the pseudobulk metadata. aggregate_pseudobulk
    keeps a column only if it has one value within every sample;
  - a value of sle, donor_id or Processing_Cohort is missing, or sle has a
    value other than 0 and 1;
  - a sample's name does not have the form "<assay>:<sample_id>";
  - the samples or the genes of an assay are not those of the R reference;
  - a gene name occurs twice;
  - a count of a cell is negative, not finite or not a whole number.

Usage, from the repository root:

  python validation/python/export_perez2022_weight_inputs.py

  # another output folder:
  python validation/python/export_perez2022_weight_inputs.py path/to/folder

Input:   validation/data/perez2022/perez2022_filtered.h5ad
         validation/data/perez2022/r_ref/
Output:  validation/data/perez2022/weights_inputs/

The counts files are some tens of megabytes and can be made again by this
script, so they are not tracked. The metadata, the checksums and the
provenance are.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent

DATASET = "perez2022"
DATA_DIR = REPO_ROOT / "validation" / "data" / DATASET
INPUT_H5AD = DATA_DIR / f"{DATASET}_filtered.h5ad"
REF_DIR = DATA_DIR / "r_ref"
DEFAULT_OUT_DIR = DATA_DIR / "weights_inputs"

ASSAYS = ["B", "PB", "pDC", "Prolif"]

# As in validate_perez2022.py and reference_perez2022.R.
GROUPBY = ["author_cell_type", "sample_id"]
MIN_CELLS = 20
MIN_SAMPLES = 4

COLUMNS = ["sle", "donor_id", "Processing_Cohort"]


class ExportError(Exception):
    """The inputs cannot be written as they must be."""


def r_sample_name(name) -> str:
    """dreampy's "<assay>:<sample_id>" as R's "<sample_id>"."""
    parts = str(name).split(":")
    if len(parts) != len(GROUPBY):
        raise ExportError(
            f"Sample name {name!r} does not have the {len(GROUPBY)} parts of {GROUPBY}."
        )
    return parts[1]


def read_bool_column(values: pd.Series, path: Path) -> np.ndarray:
    """R's TRUE and FALSE, as read by pandas, as booleans."""
    if values.dtype == bool:
        return values.to_numpy()
    mapped = values.astype(str).str.upper().map({"TRUE": True, "FALSE": False})
    if mapped.isna().any():
        raise ExportError(f"{path}: 'keep' has a value that is not TRUE or FALSE.")
    return mapped.to_numpy(dtype=bool)


def read_reference(ref_dir: Path, assay: str) -> tuple[list[str], list[str]]:
    """The samples of the R reference of an assay, in its order, and its genes, in order."""
    factors_path = ref_dir / f"{assay}_ref_tmm_factors.csv"
    mask_path = ref_dir / f"{assay}_ref_filter_mask.csv"
    for path in (factors_path, mask_path):
        if not path.exists():
            raise ExportError(f"The R reference file {path} was not found.")

    factors = pd.read_csv(factors_path, dtype={"sample_id": str})
    if "sample_id" not in factors.columns:
        raise ExportError(f"{factors_path} has no column 'sample_id'.")
    samples = [str(s) for s in factors["sample_id"]]
    if not samples:
        raise ExportError(f"{factors_path} has no samples.")
    if len(set(samples)) != len(samples):
        raise ExportError(f"{factors_path} names a sample twice.")

    mask = pd.read_csv(mask_path, dtype={"gene": str})
    if not {"gene", "keep"} <= set(mask.columns):
        raise ExportError(f"{mask_path} needs the columns 'gene' and 'keep'.")
    genes = [str(g) for g in mask["gene"]]
    if len(set(genes)) != len(genes):
        raise ExportError(f"{mask_path} names a gene twice.")
    if not read_bool_column(mask["keep"], mask_path).any():
        raise ExportError(f"{mask_path} keeps no gene.")
    return samples, genes


def check_counts(X, what: str) -> None:
    """Raises ExportError unless every value is a whole number that is not negative."""
    values = X.data if sparse.issparse(X) else np.asarray(X)
    if values.dtype.kind not in "iufb":
        raise ExportError(f"The counts {what} are not numbers.")
    if values.dtype.kind == "f":
        if not np.all(np.isfinite(values)):
            raise ExportError(f"A count {what} is not finite.")
        if not np.array_equal(values, np.round(values)):
            raise ExportError(
                f"A count {what} is not a whole number: the dataset may hold normalised values."
            )
    if values.size and (values < 0).any():
        raise ExportError(f"A count {what} is negative.")


def pseudobulk(ad):
    """The pseudobulk of every assay, with the samples that have enough cells."""
    import dreampy as dp

    missing = [c for c in GROUPBY if c not in ad.obs.columns]
    if missing:
        raise ExportError(f"The dataset has no column(s) {missing}.")
    # aggregate_pseudobulk converts its sums to whole numbers, so a count that
    # is not one has to be caught here, on the cells.
    check_counts(ad.X, "of a cell")
    pb = dp.aggregate_pseudobulk(ad, groupby=GROUPBY)
    return dp.filter_samples(pb, min_cells=MIN_CELLS, min_samples=MIN_SAMPLES)


def metadata_of(obs: pd.DataFrame, names) -> pd.DataFrame:
    """One row per sample, checked. Raises ExportError on anything wrong."""
    missing = [c for c in [*COLUMNS, "n_cells"] if c not in obs.columns]
    if missing:
        raise ExportError(
            f"The pseudobulk metadata lacks {missing}. aggregate_pseudobulk keeps a column "
            f"only if it has one value within every sample, so a missing column is either "
            f"not in the dataset or varies between the cells of a sample. "
            f"Columns present: {sorted(map(str, obs.columns))}."
        )

    md = pd.DataFrame({"sample_id": [r_sample_name(name) for name in names]})
    for column in COLUMNS:
        values = pd.Series(np.asarray(obs[column], dtype=object))
        absent = values.isna() | values.astype(str).str.strip().isin(["", "nan", "None", "NA"])
        if absent.any():
            raise ExportError(
                f"'{column}' is missing for {int(absent.sum())} sample(s), the first being "
                f"{md['sample_id'][absent.to_numpy()].iloc[0]}."
            )
        md[column] = values.astype(str).str.strip().to_numpy()

    # sle is 0 or 1, and R reads it as a number, as zellkonverter read the
    # integer column of the dataset for the reference.
    unknown = sorted(set(md["sle"]) - {"0", "1"})
    if unknown:
        raise ExportError(f"sle has values other than 0 and 1: {unknown}.")
    md["sle"] = md["sle"].astype(int)
    md["n_cells"] = np.asarray(obs["n_cells"]).astype(int)

    if md["sample_id"].duplicated().any():
        raise ExportError("Two samples of an assay have the same sample_id.")
    if (md["n_cells"] < MIN_CELLS).any():
        raise ExportError(f"A sample has fewer than {MIN_CELLS} cells after the filter.")
    return md[["sample_id", *COLUMNS, "n_cells"]]


def counts_of(X) -> np.ndarray:
    """Samples by genes, whole numbers that are not negative."""
    X = X.toarray() if sparse.issparse(X) else np.asarray(X)
    if X.ndim != 2:
        raise ExportError(f"The counts have {X.ndim} dimensions.")
    check_counts(X, "of a sample")
    return X.astype(np.int64)


def build_assay(pb, assay: str, ref_samples: list[str], ref_genes: list[str]) -> dict:
    """The counts and metadata of one assay, in the order of the R reference."""
    if "assays" not in pb.obs.columns:
        raise ExportError("The pseudobulk has no column 'assays'.")
    labels = pb.obs["assays"].astype(str).to_numpy()
    rows = labels == assay
    if not rows.any():
        known = sorted(set(labels))
        raise ExportError(f"The pseudobulk has no assay {assay!r}. It has {known}.")

    genes = [str(g) for g in pb.var_names]
    if len(set(genes)) != len(genes):
        raise ExportError("A gene name occurs twice in the dataset.")
    if genes != ref_genes:
        only_here = sorted(set(genes) - set(ref_genes))
        only_there = sorted(set(ref_genes) - set(genes))
        raise ExportError(
            f"{assay}: the genes are not those of the R reference, in order. {len(genes)} here, "
            f"{len(ref_genes)} there. Only here: {only_here[:5]}. Only in the reference: "
            f"{only_there[:5]}."
            + (" The same genes in another order." if not only_here and not only_there else "")
        )

    md = metadata_of(pb.obs.loc[rows], pb.obs_names[rows])
    counts = counts_of(pb.X[np.flatnonzero(rows)])

    ours, theirs = set(md["sample_id"]), set(ref_samples)
    if ours != theirs:
        raise ExportError(
            f"{assay}: the samples are not those of the R reference. {len(ours)} here, "
            f"{len(theirs)} there. Only here: {sorted(ours - theirs)[:10]}. Only in the "
            f"reference: {sorted(theirs - ours)[:10]}."
        )
    order = md.set_index("sample_id").index.get_indexer(ref_samples)
    md = md.iloc[order].reset_index(drop=True)
    counts = counts[order, :]

    return {
        "metadata": md,
        "counts": pd.DataFrame(counts.T, index=pd.Index(genes, name="gene"), columns=ref_samples),
    }


def build(ad, references: dict[str, tuple[list[str], list[str]]]) -> dict[str, dict]:
    """Everything that is written, from the dataset and the R references."""
    pb = pseudobulk(ad)
    return {assay: build_assay(pb, assay, *references[assay]) for assay in ASSAYS}


def describe(built: dict[str, dict]) -> str:
    lines = []
    for assay, parts in built.items():
        md = parts["metadata"]
        lines.append(
            f"{assay}: {len(md)} samples, {md['donor_id'].nunique()} donors, "
            f"{md['Processing_Cohort'].nunique()} processing cohorts, "
            f"sle {md['sle'].value_counts().sort_index().to_dict()}, "
            f"{parts['counts'].shape[0]} genes, cells per sample {int(md['n_cells'].min())} "
            f"to {int(md['n_cells'].max())}"
        )
    return "\n".join(lines)


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(built: dict[str, dict], out_dir: Path, provenance: dict) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_paths = []
    for assay, parts in built.items():
        counts_path = out_dir / f"{assay}_counts.csv"
        metadata_path = out_dir / f"{assay}_metadata.csv"
        # The line ending is fixed so that the checksums do not depend on the
        # system that wrote the files.
        parts["counts"].to_csv(counts_path, lineterminator="\n")
        parts["metadata"].to_csv(metadata_path, index=False, lineterminator="\n")
        data_paths += [counts_path, metadata_path]

    checksums = pd.DataFrame(
        {
            "file": [p.name for p in data_paths],
            "bytes": [p.stat().st_size for p in data_paths],
            "md5": [md5_of(p) for p in data_paths],
        }
    )
    checksums_path = out_dir / "weights_inputs_checksums.csv"
    checksums.to_csv(checksums_path, index=False, lineterminator="\n")

    provenance_path = out_dir / "weights_inputs_provenance.csv"
    pd.DataFrame({"key": list(provenance), "value": [str(v) for v in provenance.values()]}).to_csv(
        provenance_path, index=False, lineterminator="\n"
    )
    return [*data_paths, checksums_path, provenance_path]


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
        references = {assay: read_reference(REF_DIR, assay) for assay in ASSAYS}
        ad = anndata.read_h5ad(INPUT_H5AD)
        built = build(ad, references)
    except ExportError as error:
        print(f"Stopped, nothing written: {error}")
        return 1

    provenance = {
        "script": "validation/python/export_perez2022_weight_inputs.py",
        "dataset": INPUT_H5AD.name,
        "dataset_md5": md5_of(INPUT_H5AD),
        "assays": ";".join(ASSAYS),
        "groupby": ";".join(GROUPBY),
        "min_cells": MIN_CELLS,
        "min_samples": MIN_SAMPLES,
        **{f"n_samples_{assay}": len(parts["metadata"]) for assay, parts in built.items()},
        "n_genes": next(iter(built.values()))["counts"].shape[0],
        "dreampy_version": dp.__version__,
        "anndata_version": anndata.__version__,
        "pandas_version": pd.__version__,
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
