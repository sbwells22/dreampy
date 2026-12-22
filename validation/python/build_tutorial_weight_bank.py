"""
A bank of empirical precision weights from the tutorial dataset.

The REML simulation (simulate_reml_variance_fractions.py) gives each simulated
gene the weights of one real gene, resampled over samples. This script makes
those real weights once, by the tutorial's own steps, and writes them with
their checksums. Run from the repository root:

    python validation/python/build_tutorial_weight_bank.py

The steps are those of notebooks/tutorial.ipynb: the cells of the conditions
control and severe; aggregate_pseudobulk on celltype, sample_id and site;
filter_samples (min_cells=5, min_samples=3); compute_tmm_factors;
filter_by_expr into one assay per cell type; then, per assay, log2cpm and
estimate_weights with "~ condition + (1|site)". Every assay's genes go into
the bank; a gene whose weights are not all positive and finite is left out
and counted.

Writes, under --out (default validation/data/simulation/weight_bank):

    weights_<assay>.csv   one row per gene, one column per sample, the
                          weights to 17 significant digits (git-ignored;
                          made again from the dataset)
    manifest.csv          per assay: the file, its genes and samples, the
                          genes left out, and the file's MD5 (tracked)
    provenance.csv        the dataset's MD5, the steps' settings and the
                          versions (tracked)

Stops, writing nothing, if the dataset is missing, if an assay has fewer than
two samples, or if no gene of any assay has usable weights. Refuses an output
folder that holds a manifest unless --overwrite is given.

Needs anndata and, for estimate_weights' default span, scikit-misc.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = Path("data") / "tutorial" / "tutorial_dataset.h5ad"
DEFAULT_OUT = Path("validation") / "data" / "simulation" / "weight_bank"
LEVELS = ["control", "severe"]
GROUPBY = ["celltype", "sample_id", "site"]
FORMULA = "~ condition + (1|site)"
MIN_CELLS = 5
MIN_SAMPLES = 3


def md5_of_file(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def usable_rows(weights: np.ndarray) -> np.ndarray:
    """True for each gene (row) whose weights are all positive and finite."""
    weights = np.asarray(weights, dtype=np.float64)
    return np.all(np.isfinite(weights), axis=1) & np.all(weights > 0, axis=1)


def write_bank(assays: dict, out: Path) -> pd.DataFrame:
    """
    Write the bank from {assay: (gene names, weights genes by samples)}.

    Returns the manifest. Separate from the tutorial's steps so that it can be
    checked on made-up weights.
    """
    if not assays:
        raise ValueError("No assay to write.")
    rows = []
    prepared = {}
    for assay, (genes, weights) in assays.items():
        weights = np.asarray(weights, dtype=np.float64)
        genes = np.asarray(genes).astype(str)
        if weights.ndim != 2 or weights.shape[0] != len(genes):
            raise ValueError(
                f"{assay}: weights of shape {weights.shape} for {len(genes)} genes; "
                "one row for each gene was expected."
            )
        if weights.shape[1] < 2:
            raise ValueError(f"{assay}: {weights.shape[1]} sample(s); at least 2 are needed.")
        keep = usable_rows(weights)
        prepared[assay] = (genes[keep], weights[keep], int((~keep).sum()))
    if sum(len(genes) for genes, _, _ in prepared.values()) == 0:
        raise ValueError("No gene of any assay has weights that are all positive and finite.")

    out.mkdir(parents=True, exist_ok=True)
    for assay, (genes, weights, dropped) in prepared.items():
        name = f"weights_{assay}.csv"
        frame = pd.DataFrame(
            weights,
            index=pd.Index(genes, name="gene"),
            columns=[f"sample_{j + 1:03d}" for j in range(weights.shape[1])],
        )
        frame.to_csv(out / name, float_format="%.17g", lineterminator="\n")
        rows.append(
            {
                "assay": assay,
                "file": name,
                "n_genes": len(genes),
                "n_samples": weights.shape[1],
                "n_genes_left_out": dropped,
                "md5": md5_of_file(out / name),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out / "manifest.csv", index=False, lineterminator="\n")
    return manifest


def tutorial_weights(dataset: Path, n_jobs: int) -> dict:
    """The tutorial's steps, up to estimate_weights, per assay."""
    import anndata

    import dreampy as dp

    adata = anndata.read_h5ad(dataset)
    adata = adata[adata.obs["condition"].isin(LEVELS)].copy()
    pb = dp.aggregate_pseudobulk(adata, groupby=GROUPBY)
    pb = dp.filter_samples(pb, min_cells=MIN_CELLS, min_samples=MIN_SAMPLES)
    pb = dp.compute_tmm_factors(pb, assay_col="assays")
    assays = dp.filter_by_expr(pb, assay_col="assays")
    result = {}
    for name, assay_pb in assays.items():
        assay_pb = dp.log2cpm(assay_pb)
        assay_pb = dp.estimate_weights(assay_pb, formula=FORMULA, n_jobs=n_jobs)
        weights = np.asarray(assay_pb.layers["weights"], dtype=np.float64).T
        result[str(name)] = (np.asarray(assay_pb.var_names), weights)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.dataset.exists():
        sys.exit(f"Not found: {args.dataset}. Run from the repository root.")
    if (args.out / "manifest.csv").exists() and not args.overwrite:
        sys.exit(f"{args.out} holds a bank already; pass --overwrite to write over it.")

    import anndata
    import scipy

    import dreampy

    assays = tutorial_weights(args.dataset, args.jobs)
    try:
        manifest = write_bank(assays, args.out)
    except ValueError as error:
        sys.exit(f"Nothing written: {error}")

    provenance = pd.DataFrame(
        [
            ("dataset", str(args.dataset)),
            ("dataset_md5", md5_of_file(args.dataset)),
            ("levels", ";".join(LEVELS)),
            ("groupby", ";".join(GROUPBY)),
            ("formula", FORMULA),
            ("min_cells", MIN_CELLS),
            ("min_samples", MIN_SAMPLES),
            ("dreampy_version", dreampy.__version__),
            ("anndata_version", anndata.__version__),
            ("numpy_version", np.__version__),
            ("pandas_version", pd.__version__),
            ("scipy_version", scipy.__version__),
        ],
        columns=["key", "value"],
    )
    provenance.to_csv(args.out / "provenance.csv", index=False, lineterminator="\n")
    print(manifest.to_string(index=False))
    print(f"Genes in the bank: {int(manifest['n_genes'].sum())}; written to {args.out}")


if __name__ == "__main__":
    main()
