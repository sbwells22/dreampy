#!/usr/bin/env python3
"""
generate_tutorial_data.py
-------------------------
Generates a synthetic cell-level AnnData (.h5ad) for the dreampy tutorial
notebook. The dataset models a study of one condition with three levels
(control, mild, severe), a collection-site random effect, and four cell
types exhibiting distinct DE profiles.

Experimental design:
    Formula: ~ condition + (1|site)
    36 donors, 12 per level of condition, 4 collection sites with 3 donors
    of each level at each site. 500 genes.
    ~50 cells per donor per cell type (Poisson-distributed, floored at 10).

    The levels sort as control, mild, severe, so control is the reference
    level of a model with an intercept.

Signal layout:
    celltype_A — 30% of genes DE, strong effects (mean |logFC| ≈ 1.0)
    celltype_B — 15% of genes DE, weaker effects (mean |logFC| ≈ 0.6)
    celltype_C — no DE genes (null cell type)
    celltype_D — 30% of genes DE, ~half shared with celltype_A

Each DE gene of a cell type has one full effect (a log2 fold change) and
one of three kinds, which says where the effect applies:

    kind          mild vs control   severe vs control   severe vs mild
    graded        half              full                half
    severe_only   none              full                full
    shared        full              full                none

    About 40% of a cell type's DE genes are graded, 30% severe_only and
    30% shared. A gene that is DE in both celltype_A and celltype_D has the
    same kind in both; its sign and size are drawn separately for each.

Cell-type identity is encoded via per-celltype expression scaling: each
cell type has ~10% of genes independently down-scaled to near-zero,
producing cell-type-specific expression profiles and per-assay filtering
differences.

Counts are drawn from a Negative Binomial distribution per cell,
incorporating per-cell library size variation, condition fixed effects,
and per-gene site random effects.

Before anything is written the script checks the design and the signal
layout it has made, and stops if a check fails.

Outputs:
    tutorial_dataset.h5ad — cell-level AnnData (cells × genes, sparse)
    gene_manifest.csv     — ground truth per gene and cell type:
        de_<celltype>                    DE at any level of condition
        kind_<celltype>                  graded, severe_only, shared or none
        log2fc_mild_<celltype>           mild vs control
        log2fc_severe_<celltype>         severe vs control
        log2fc_severe_vs_mild_<celltype> severe vs mild: the second less
                                         the first
        scale_<celltype>                 expression scaling

Usage:
    python generate_tutorial_data.py [OUTDIR]

    OUTDIR defaults to ../data/tutorial (relative to this script)

Seed: 11
"""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

# ── Configuration ─────────────────────────────────────────────────────

SEED = 11

# Levels of condition. The first is the baseline: it has no effect applied.
# They are in sorted order, so the baseline is also the reference level of a
# model with an intercept.
CONDITIONS = ["control", "mild", "severe"]
BASELINE = CONDITIONS[0]

N_DONORS = 36  # 12 per level of condition
N_SITES = 4  # 3 donors of each level at each site
N_GENES = 500
CELLTYPE_NAMES = ["celltype_A", "celltype_B", "celltype_C", "celltype_D"]

# Mean cells per donor per cell type (actual count drawn from Poisson)
MEAN_CELLS_PER_DONOR = 50
MIN_CELLS_PER_DONOR = 10  # floor to avoid degenerate pseudobulk

# DE signal per cell type
CELLTYPE_DE_CONFIG = {
    "celltype_A": {"de_frac": 0.30, "mean_abs_log2fc": 1.0, "sd_log2fc": 0.3},
    "celltype_B": {"de_frac": 0.15, "mean_abs_log2fc": 0.6, "sd_log2fc": 0.2},
    "celltype_C": {"de_frac": 0.00, "mean_abs_log2fc": 0.0, "sd_log2fc": 0.0},
    "celltype_D": {"de_frac": 0.30, "mean_abs_log2fc": 1.0, "sd_log2fc": 0.3},
}

# Fraction of celltype_D's DE genes shared with celltype_A
D_A_OVERLAP_FRAC = 0.5

# The kinds of DE gene: the share of a cell type's DE genes of each kind,
# and the part of the full effect that each level of condition receives.
KIND_FRACTIONS = {"graded": 0.40, "severe_only": 0.30, "shared": 0.30}
KIND_MULTIPLIERS = {
    "graded": {"mild": 0.5, "severe": 1.0},
    "severe_only": {"mild": 0.0, "severe": 1.0},
    "shared": {"mild": 1.0, "severe": 1.0},
}
NO_KIND = "none"

# Fraction of genes with low expression per cell type (creates
# cell-type-specific expression profiles and filtering differences)
LOW_EXPR_FRAC = 0.10
LOW_EXPR_SCALE_RANGE = (0.01, 0.10)

# Site random-effect SD (log2-scale, applied per gene per cell type)
SITE_RE_SIGMA = 0.5

# Per-cell library size log-normal SD
LIB_SIZE_SIGMA = 0.3

# NB dispersion: size parameter range (dispersion = 1/size)
NB_SIZE_RANGE = (0.5, 5.0)

# Gene base mean range (cell-level; pseudobulk sums ≈ mean × n_cells)
BASE_MEAN_RANGE = (0.05, 3.0)


# ── Helpers ───────────────────────────────────────────────────────────


def split_counts(n, fractions):
    """
    Split n into whole numbers in the proportions of `fractions`.

    Every kind but the last is rounded; the last takes what is left, so the
    counts always sum to n.
    """
    names = list(fractions)
    counts = {name: round(n * fractions[name]) for name in names[:-1]}
    counts[names[-1]] = n - sum(counts.values())
    if min(counts.values()) < 0:
        raise ValueError(f"Cannot split {n} genes in the proportions {fractions}.")
    return counts


def remaining_quota(n, targets, taken):
    """
    How many of n further genes get each kind, given how many genes of each
    kind there are already (`taken`) and how many are wanted in all
    (`targets`).

    A kind that already has its number gets none. If what is left over does
    not come to n, the difference goes to, or comes from, the kind with the
    largest quota.
    """
    quota = {kind: max(targets[kind] - taken.get(kind, 0), 0) for kind in targets}
    difference = n - sum(quota.values())
    while difference != 0:
        largest = max(quota, key=lambda kind: quota[kind])
        step = difference if difference > 0 else max(difference, -quota[largest])
        if step == 0:
            raise ValueError("No kind is left to take genes from.")
        quota[largest] += step
        difference -= step
    return quota


def assign_de_genes(rng, celltype_configs, n_genes, overlap_frac):
    """
    Assign DE genes, their kinds and their log2FC vectors per cell type.

    celltype_D shares `overlap_frac` of its DE genes with celltype_A;
    the rest are drawn from the non-A-DE pool. A shared gene has the kind
    it has in celltype_A. The other DE genes of celltype_D are given kinds
    so that the cell type as a whole is as close to KIND_FRACTIONS as the
    inherited kinds allow.

    Returns
    -------
    de_indices : dict[str, np.ndarray]
        Per-cell-type arrays of gene indices flagged as DE.
    kinds : dict[str, np.ndarray]
        Per-cell-type arrays of the kind of each gene (length n_genes,
        NO_KIND for non-DE).
    log2fc : dict[str, dict[str, np.ndarray]]
        Per-cell-type, per level of condition, log2FC vectors against the
        baseline (length n_genes, 0 for non-DE and for the baseline).
    """
    de_indices = {}
    kinds = {}
    log2fc = {}

    for ct_name in celltype_configs:
        config = celltype_configs[ct_name]
        n_de = int(n_genes * config["de_frac"])
        kind = np.full(n_genes, NO_KIND, dtype=object)

        if n_de == 0:
            de_indices[ct_name] = np.array([], dtype=int)
            kinds[ct_name] = kind
            log2fc[ct_name] = {level: np.zeros(n_genes) for level in CONDITIONS}
            continue

        targets = split_counts(n_de, KIND_FRACTIONS)

        if ct_name == "celltype_D":
            # Share a fraction with celltype_A, and the kind with it
            a_de = de_indices["celltype_A"]
            n_shared = min(int(n_de * overlap_frac), len(a_de))
            shared = rng.choice(a_de, size=n_shared, replace=False)
            remaining_pool = np.setdiff1d(np.arange(n_genes), a_de)
            n_unique = n_de - n_shared
            unique = rng.choice(remaining_pool, size=n_unique, replace=False)
            idx = np.concatenate([shared, unique])

            kind[shared] = kinds["celltype_A"][shared]
            inherited = {k: int((kind[shared] == k).sum()) for k in KIND_FRACTIONS}
            quota = remaining_quota(n_unique, targets, inherited)
            labels = np.repeat(list(quota), list(quota.values()))
            kind[unique] = rng.permutation(labels)
        else:
            idx = rng.choice(n_genes, size=n_de, replace=False)
            labels = np.repeat(list(targets), list(targets.values()))
            kind[idx] = rng.permutation(labels)

        de_indices[ct_name] = idx
        kinds[ct_name] = kind

        # Full effect: random sign, magnitude drawn from |N(mean, sd)|
        full = np.zeros(n_genes)
        signs = rng.choice([-1, 1], size=len(idx))
        magnitudes = np.abs(
            rng.normal(config["mean_abs_log2fc"], config["sd_log2fc"], size=len(idx))
        )
        full[idx] = signs * magnitudes

        # The part of the full effect each level receives, by the gene's kind
        by_level = {BASELINE: np.zeros(n_genes)}
        for level in CONDITIONS[1:]:
            multiplier = np.zeros(n_genes)
            for kind_name, parts in KIND_MULTIPLIERS.items():
                multiplier[kind == kind_name] = parts[level]
            by_level[level] = full * multiplier
        log2fc[ct_name] = by_level

    return de_indices, kinds, log2fc


def check_layout(donor_meta, site_names, de_indices, kinds, log2fc):
    """
    Check the design and the signal layout. Returns a list of what is
    wrong, empty if nothing is.
    """
    problems = []

    per_level = donor_meta["condition"].value_counts()
    if sorted(per_level.index) != sorted(CONDITIONS):
        problems.append(f"condition has the levels {sorted(per_level.index)}")
    if per_level.nunique() != 1:
        problems.append(f"donors per level of condition differ: {per_level.to_dict()}")
    table = pd.crosstab(donor_meta["condition"], donor_meta["site"])
    if table.shape != (len(CONDITIONS), len(site_names)) or (table == 0).any().any():
        problems.append("a level of condition has no donor at some site")
    elif table.to_numpy().min() != table.to_numpy().max():
        problems.append("donors per level of condition and site differ")
    if donor_meta["donor_id"].duplicated().any():
        problems.append("a donor is listed twice")

    for ct in de_indices:
        idx = de_indices[ct]
        kind = kinds[ct]
        is_de = np.zeros(len(kind), dtype=bool)
        is_de[idx] = True
        if len(np.unique(idx)) != len(idx):
            problems.append(f"{ct}: a DE gene is listed twice")
        if ((kind != NO_KIND) != is_de).any():
            problems.append(f"{ct}: the genes with a kind are not the DE genes")
        if set(kind[is_de]) - set(KIND_FRACTIONS):
            problems.append(f"{ct}: a DE gene has an unknown kind")
        if np.abs(log2fc[ct][BASELINE]).max() != 0:
            problems.append(f"{ct}: the baseline level has an effect")
        mild, severe = log2fc[ct]["mild"], log2fc[ct]["severe"]
        if (mild[~is_de] != 0).any() or (severe[~is_de] != 0).any():
            problems.append(f"{ct}: a gene that is not DE has an effect")
        if (severe[is_de] == 0).any():
            problems.append(f"{ct}: a DE gene has no effect at severe")
        graded, severe_only, shared = (kind == k for k in KIND_FRACTIONS)
        if not np.allclose(mild[graded], 0.5 * severe[graded]):
            problems.append(f"{ct}: a graded gene is not at half its effect at mild")
        if (mild[severe_only] != 0).any():
            problems.append(f"{ct}: a severe_only gene has an effect at mild")
        if (mild[shared] != severe[shared]).any():
            problems.append(f"{ct}: a shared gene differs between mild and severe")

    # A gene that is DE in both celltype_A and celltype_D has one kind
    if "celltype_A" in kinds and "celltype_D" in kinds:
        both = np.intersect1d(de_indices["celltype_A"], de_indices["celltype_D"])
        if (kinds["celltype_A"][both] != kinds["celltype_D"][both]).any():
            problems.append("a gene DE in celltype_A and celltype_D has two kinds")

    return problems


def make_celltype_scales(rng, celltype_names, n_genes, low_frac, low_range):
    """
    Per-cell-type expression scaling factors (length n_genes each).

    Each cell type independently down-scales ~low_frac of genes to
    near-zero, creating cell-type-specific expression profiles.
    """
    scales = {}
    for ct in celltype_names:
        s = np.ones(n_genes)
        low_idx = rng.choice(n_genes, size=int(n_genes * low_frac), replace=False)
        s[low_idx] = rng.uniform(*low_range, size=len(low_idx))
        scales[ct] = s
    return scales


def make_site_effects(rng, celltype_names, n_genes, site_names, sigma):
    """
    Per-gene, per-site random effects on the log2 scale.

    Returns dict[celltype -> DataFrame(n_genes × n_sites)].
    Fresh draws per cell type so site impact varies across cell types.
    """
    effects = {}
    for ct in celltype_names:
        mat = rng.normal(0, sigma, size=(n_genes, len(site_names)))
        effects[ct] = pd.DataFrame(mat, columns=site_names)
    return effects


def generate_chunk_counts(
    rng, n_cells, base_means, nb_sizes, ct_scale, log2fc,
    site_shift, lib_sigma,
):
    """
    Generate an (n_cells × n_genes) NB count matrix for one
    donor × cell-type combination.

    Parameters
    ----------
    rng : np.random.Generator
    n_cells : int
    base_means : np.ndarray, shape (n_genes,)
    nb_sizes : np.ndarray, shape (n_genes,)
    ct_scale : np.ndarray, shape (n_genes,)
        Cell-type expression scaling.
    log2fc : np.ndarray, shape (n_genes,)
        Log2FC of this donor's level of condition against the baseline
        (all zero for the baseline).
    site_shift : np.ndarray, shape (n_genes,)
        Site RE on log2 scale for this donor's site.
    lib_sigma : float
        SD for per-cell log-normal library size factor.

    Returns
    -------
    counts : np.ndarray, shape (n_cells, n_genes), dtype int
    """
    n_genes = len(base_means)

    # Per-cell library size factors
    lib_factors = np.exp(rng.normal(0, lib_sigma, size=n_cells))

    # Gene-level mean: base × cell-type scale × site RE
    mu_gene = base_means * ct_scale * (2.0 ** site_shift)

    # Condition fixed effect
    mu_gene = mu_gene * (2.0 ** log2fc)

    # Expand to (n_cells, n_genes): outer product of lib factors and gene means
    mu = np.outer(lib_factors, mu_gene)
    mu = np.maximum(mu, 1e-6)

    # NB draw: parameterize as (n, p) where mean = n(1-p)/p → p = n/(n+mu)
    sizes_broadcast = np.broadcast_to(nb_sizes, mu.shape)
    p = sizes_broadcast / (sizes_broadcast + mu)

    counts = rng.negative_binomial(n=sizes_broadcast, p=p)
    return counts


# ── Main ──────────────────────────────────────────────────────────────


def main():
    args = sys.argv[1:]
    outdir = Path(args[0]) if args else Path(__file__).parent / ".." / "data" / "tutorial"

    if N_DONORS % (len(CONDITIONS) * N_SITES) != 0:
        sys.exit(
            f"N_DONORS = {N_DONORS} cannot be split evenly over {len(CONDITIONS)} levels of "
            f"condition and {N_SITES} sites."
        )
    if sorted(CONDITIONS) != CONDITIONS or set(CONDITIONS[1:]) != {"mild", "severe"}:
        sys.exit("CONDITIONS must be in sorted order: a baseline, then mild and severe.")

    rng = np.random.default_rng(SEED)

    # ── Donor metadata ────────────────────────────────────────────────

    donor_ids = [f"donor_{i + 1:03d}" for i in range(N_DONORS)]
    per_level = N_DONORS // len(CONDITIONS)
    conditions = [level for level in CONDITIONS for _ in range(per_level)]

    # Round-robin site assignment for balance. The donors of a level are
    # consecutive and their number is a multiple of N_SITES, so each level
    # has the same number of donors at each site.
    site_names = [f"site_{chr(65 + i)}" for i in range(N_SITES)]
    donor_sites = [site_names[i % N_SITES] for i in range(N_DONORS)]

    donor_meta = pd.DataFrame({
        "donor_id": donor_ids,
        "condition": conditions,
        "site": donor_sites,
    })

    # ── Gene parameters ───────────────────────────────────────────────

    gene_names = [f"gene_{i + 1:04d}" for i in range(N_GENES)]
    base_means = rng.uniform(*BASE_MEAN_RANGE, size=N_GENES)
    nb_sizes = rng.uniform(*NB_SIZE_RANGE, size=N_GENES)

    # ── Cell-type-specific parameters ─────────────────────────────────

    ct_scales = make_celltype_scales(
        rng, CELLTYPE_NAMES, N_GENES, LOW_EXPR_FRAC, LOW_EXPR_SCALE_RANGE
    )

    de_indices, kinds, log2fcs = assign_de_genes(
        rng, CELLTYPE_DE_CONFIG, N_GENES, D_A_OVERLAP_FRAC
    )

    problems = check_layout(donor_meta, site_names, de_indices, kinds, log2fcs)
    if problems:
        sys.exit("Nothing written. The layout is not as intended: " + "; ".join(problems))

    site_effects = make_site_effects(
        rng, CELLTYPE_NAMES, N_GENES, site_names, SITE_RE_SIGMA
    )

    # ── Generate cell-level counts ────────────────────────────────────

    count_blocks = []
    obs_blocks = []
    cell_counter = 0

    for ct in CELLTYPE_NAMES:
        for _, donor_row in donor_meta.iterrows():
            donor_id = donor_row["donor_id"]
            condition = donor_row["condition"]
            site = donor_row["site"]

            # Variable cell count per donor
            n_cells = rng.poisson(MEAN_CELLS_PER_DONOR)
            n_cells = max(n_cells, MIN_CELLS_PER_DONOR)

            # Site RE for this donor's site
            site_shift = site_effects[ct][site].values

            counts = generate_chunk_counts(
                rng=rng,
                n_cells=n_cells,
                base_means=base_means,
                nb_sizes=nb_sizes,
                ct_scale=ct_scales[ct],
                log2fc=log2fcs[ct][condition],
                site_shift=site_shift,
                lib_sigma=LIB_SIZE_SIGMA,
            )

            count_blocks.append(sparse.csr_matrix(counts.astype(np.float32)))

            # Cell-level obs
            cell_ids = [f"cell_{cell_counter + j:06d}" for j in range(n_cells)]
            cell_counter += n_cells

            obs_block = pd.DataFrame({
                "cell_id": cell_ids,
                "sample_id": donor_id,
                "celltype": ct,
                "condition": condition,
                "site": site,
            })
            obs_blocks.append(obs_block)

    # ── Assemble AnnData ──────────────────────────────────────────────

    X = sparse.vstack(count_blocks, format="csr")
    obs = pd.concat(obs_blocks, ignore_index=True)
    obs = obs.set_index("cell_id")
    var = pd.DataFrame(index=gene_names)

    adata = ad.AnnData(X=X, obs=obs, var=var)

    # ── Write .h5ad ───────────────────────────────────────────────────

    outdir.mkdir(parents=True, exist_ok=True)
    h5ad_path = outdir / "tutorial_dataset.h5ad"
    adata.write_h5ad(h5ad_path)

    # ── Gene manifest (ground truth) ──────────────────────────────────

    manifest_rows = []
    for g in range(N_GENES):
        row = {"gene": gene_names[g]}
        for ct in CELLTYPE_NAMES:
            row[f"de_{ct}"] = kinds[ct][g] != NO_KIND
            row[f"kind_{ct}"] = kinds[ct][g]
            row[f"log2fc_mild_{ct}"] = log2fcs[ct]["mild"][g]
            row[f"log2fc_severe_{ct}"] = log2fcs[ct]["severe"][g]
            row[f"log2fc_severe_vs_mild_{ct}"] = (
                log2fcs[ct]["severe"][g] - log2fcs[ct]["mild"][g]
            )
            row[f"scale_{ct}"] = ct_scales[ct][g]
        manifest_rows.append(row)

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(outdir / "gene_manifest.csv", index=False)

    # ── Summary ───────────────────────────────────────────────────────

    print(f"AnnData: {adata.shape[0]:,} cells × {adata.shape[1]} genes")
    print(f"  Donors:     {adata.obs['sample_id'].nunique()}")
    print(f"  Sites:      {adata.obs['site'].nunique()}")
    print(f"  Cell types: {adata.obs['celltype'].nunique()}")
    print(f"  Conditions: {donor_meta['condition'].value_counts().to_dict()} donors")
    print()
    print("Donors per level of condition and site:")
    print(pd.crosstab(donor_meta["condition"], donor_meta["site"]).to_string())
    print()
    for ct in CELLTYPE_NAMES:
        n_cells = (adata.obs["celltype"] == ct).sum()
        n_de = len(de_indices[ct])
        by_kind = {k: int((kinds[ct] == k).sum()) for k in KIND_FRACTIONS}
        print(f"  {ct}: {n_cells:,} cells, {n_de} DE genes {by_kind}")
    both = np.intersect1d(de_indices["celltype_A"], de_indices["celltype_D"])
    print(f"  DE in both celltype_A and celltype_D: {len(both)} genes, the same kind in both")
    print()

    # File size
    size_mb = h5ad_path.stat().st_size / (1024 * 1024)
    print(f"Written: {h5ad_path}  ({size_mb:.1f} MB)")
    print(f"         {outdir / 'gene_manifest.csv'}")


if __name__ == "__main__":
    main()
