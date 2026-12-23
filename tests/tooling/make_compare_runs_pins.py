"""
Make the pins of validation/python/compare_runs.py: small run folders in the
layout the dataset validation scripts write, and the reports the tool wrote on
them when the pins were made.

    python tests/tooling/make_compare_runs_pins.py

writes, under tests/data/compare_runs/:

    input/pinset/run_a, run_b, run_c   three run folders
    input/pinset/timing                timing files, which the tool must not read
    expected/a_vs_b, expected/a_vs_c   what compare_runs.py wrote

test_compare_runs.py runs the tool on the inputs and requires the same six
files, byte for byte. The pins hold what the tool did when they were made,
not what is right: they are made once, from the tool as it stood before a
change, and committed before the change.

The folders are made to reach every part of the tool: assays in both runs and
in one; a file absent from one run; a column and a gene in one run only;
differences of rounding, of substance, and finite in one run only; changes of
status, to failed and to low_df among them; genes that cross the adjusted p
in either direction; a changed prior; gates that change result, a gate in one
run only, and one reported and not gated. Runs A and B have the same label,
as two runs of one configuration have, and their own times in run_info.json,
among them an assay timed in one run only and a time recorded as text; the
timing files of that label hold other times, which must not be reported. The
second comparison has a run with no gate table and no run_info.json.

Every number of the inputs has at most 12 significant digits, and one has 15,
for the change of rounding size. A number of 17 digits, as a float written in
full has, can be read with a different last bit on another processor (arm64
against x86-64) by pandas' parser, and the pins must hold on every machine
continuous integration uses. Up to 15 digits the parser's arithmetic is exact.

The report holds the absolute paths of the run folders. They are written as
<root> in the expected files, and the test does the same.

The seed is 11.
"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "validation" / "python" / "compare_runs.py"
PIN_DIR = REPO_ROOT / "tests" / "data" / "compare_runs"
INPUT_ROOT = PIN_DIR / "input"
EXPECTED_ROOT = PIN_DIR / "expected"
DATASET = "pinset"
COMPARISONS = {"a_vs_b": ("run_a", "run_b"), "a_vs_c": ("run_a", "run_c")}
REPORT_FILES = (
    "report.md",
    "differences.csv",
    "status_changes.csv",
    "significance_changes.csv",
    "priors.csv",
    "gates.csv",
)
ROOT_PLACEHOLDER = "<root>"

SEED = 11
SIGNIFICANT_DIGITS = 12
MAX_DIGITS_WRITTEN = 15
N_GENES = 12
SAMPLES = [f"s{i}" for i in range(6)]
COEFFICIENTS = ["(Intercept)", "cond1"]


def load_tool():
    spec = importlib.util.spec_from_file_location("compare_runs", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalise(text: str, root: Path) -> str:
    """The report with the absolute data root written as <root>."""
    return text.replace(str(root.resolve()), ROOT_PLACEHOLDER)


def short(values):
    """Values with at most SIGNIFICANT_DIGITS significant digits; NaN stays NaN."""
    array = np.asarray(values, dtype=float)
    flat = [float(f"{v:.{SIGNIFICANT_DIGITS}g}") if np.isfinite(v) else v for v in array.ravel()]
    return np.array(flat).reshape(array.shape)


def _digits(value: float) -> int:
    """The significant digits of a float as repr writes it."""
    mantissa = repr(float(value)).lower().split("e")[0].lstrip("-").replace(".", "")
    return len(mantissa.lstrip("0")) or 1


def check_short(table: pd.DataFrame, where: str) -> None:
    """Stop if a number would be written with more than MAX_DIGITS_WRITTEN digits."""
    for column in table.columns:
        if not pd.api.types.is_float_dtype(table[column]):
            continue
        for value in table[column].dropna():
            if _digits(value) > MAX_DIGITS_WRITTEN:
                raise ValueError(
                    f"{where}, {column}: {value!r} has more than {MAX_DIGITS_WRITTEN} digits"
                )


# -----------------------------------------------------------------------------
# One assay
# -----------------------------------------------------------------------------


def assay_tables(rng, prefix):
    genes = [f"{prefix}{i:02d}" for i in range(N_GENES)]
    sigma = short(rng.uniform(0.2, 1.5, N_GENES))
    var_donor = short(rng.uniform(0.0, 0.4, N_GENES))
    var_donor[:2] = 0.0
    lmer = pd.DataFrame({"gene": genes})
    for name in COEFFICIENTS:
        lmer[f"coef_{name}"] = short(rng.normal(0, 2, N_GENES))
        lmer[f"stdev_unscaled_{name}"] = short(rng.uniform(0.1, 0.5, N_GENES))
    lmer["sigma"] = sigma
    lmer["varComp_donor"] = var_donor
    lmer["varComp_resid"] = short(sigma**2)
    lmer["rdf"] = short(rng.uniform(3.0, 5.0, N_GENES))
    lmer["edf"] = np.nan

    satterthwaite = pd.DataFrame({"gene": genes})
    for name in COEFFICIENTS:
        satterthwaite[f"df_residual_{name}"] = short(rng.uniform(2.0, 5.0, N_GENES))

    ebayes = pd.DataFrame({"gene": genes})
    ebayes["s2_prior"] = 0.5
    ebayes["df_prior"] = 4.0
    ebayes["s2_post"] = short(rng.uniform(0.1, 1.0, N_GENES))
    for name in COEFFICIENTS:
        ebayes[f"df_total_{name}"] = short(rng.uniform(6.0, 9.0, N_GENES))
        ebayes[f"t_{name}"] = short(rng.normal(0, 3, N_GENES))
        ebayes[f"p_{name}"] = short(rng.uniform(0.0, 0.2, N_GENES))
        ebayes[f"b_{name}"] = short(rng.normal(0, 2, N_GENES))
        ebayes[f"adj_p_{name}"] = short(np.linspace(0.01, 0.12, N_GENES))

    weights = pd.DataFrame(short(rng.uniform(0.5, 3.0, (N_GENES, len(SAMPLES)))), columns=SAMPLES)
    weights.insert(0, "gene", genes)

    status = pd.DataFrame(
        {
            "gene": genes,
            "status": ["boundary", "boundary"] + ["success"] * (N_GENES - 2),
            "boundary_components": ["donor", "donor"] + [""] * (N_GENES - 2),
            "sigma": sigma,
            "t_finite": True,
            "message": "",
        }
    )
    return dict(
        lmer=lmer,
        satterthwaite=satterthwaite,
        ebayes=ebayes,
        voom_weights=weights,
        fit_status=status,
    )


def write_assay(run_dir: Path, assay: str, tables: dict) -> None:
    for kind, table in tables.items():
        check_short(table, f"{run_dir.name}/{assay}_py_{kind}")
        # Written as Python writes a float: the shortest text that reads back
        # to the same value, which is at most the digits the value has.
        table.to_csv(run_dir / f"{assay}_py_{kind}.csv", index=False)


def copy_tables(tables):
    return {kind: table.copy() for kind, table in tables.items()}


# -----------------------------------------------------------------------------
# The three runs
# -----------------------------------------------------------------------------


def gates(rows):
    columns = [
        "assay", "n_samples", "n_genes_total", "n_genes_shared", "quantity", "coefficient",
        "n_compared", "mean_ratio", "median_ratio", "ratio_min", "ratio_max", "mean_pct_diff",
        "max_abs_pct_diff", "rmse", "correlation", "frac_exceed", "corr_min", "atol",
        "frac_max", "gate", "passed", "gated",
    ]  # fmt: skip
    frame = pd.DataFrame(rows)
    for column in columns:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame[columns]


def gate_row(assay, quantity, coefficient, passed, correlation, frac, gated=True):
    return dict(
        assay=assay,
        n_samples=len(SAMPLES),
        n_genes_total=N_GENES,
        n_genes_shared=N_GENES,
        quantity=quantity,
        coefficient=coefficient,
        n_compared=N_GENES,
        rmse=0.01,
        max_abs_pct_diff=1.5,
        correlation=correlation,
        frac_exceed=frac,
        corr_min=0.999,
        atol=0.01,
        frac_max=0.01,
        gate="corr+frac",
        passed=passed,
        gated=gated,
    )


def run_info(label, seconds, per_assay):
    return {
        "dataset": DATASET,
        "config": "proposed",
        "label": label,
        "seconds": seconds,
        "per_assay_fitting_seconds": per_assay,
        "restart": True,
        "boundary_check": "step",
        "theta_upper": None,
        "weights_estimator": "ML",
        "fit_estimator": "REML",
        "dreampy_version": "0.2.0",
        "timestamp": "2026-12-21T12:00:00",
    }


def make_inputs() -> Path:
    rng = np.random.RandomState(SEED)
    dataset_dir = INPUT_ROOT / DATASET
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    run_a, run_b, run_c = (dataset_dir / name for name in ("run_a", "run_b", "run_c"))
    for folder in (run_a, run_b, run_c, dataset_dir / "timing"):
        folder.mkdir(parents=True)

    alpha = assay_tables(rng, "ga")
    beta = assay_tables(rng, "gb")
    gamma = assay_tables(rng, "gc")

    # A sigma whose change in B is of rounding size: 15 digits in B.
    alpha["lmer"].loc[3, "sigma"] = 0.75

    # Run A: alpha, beta and gamma, gamma in A only.
    for assay, tables in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
        write_assay(run_a, assay, tables)

    # Run B: alpha with changes of every kind; beta without its Satterthwaite
    # file and with another prior.
    b_alpha = copy_tables(alpha)
    lmer = b_alpha["lmer"]
    lmer.loc[3, "sigma"] = 0.750000000000001  # rounding: 1.3e-15 of the value
    lmer.loc[4, "coef_cond1"] = float(short(lmer.loc[4, "coef_cond1"] + 1e-3))  # substance
    lmer.loc[5, "varComp_donor"] = np.nan  # finite in A only
    lmer["extra_in_b"] = 1.0  # a column in B only
    lmer = pd.concat(
        [lmer, pd.DataFrame([{**lmer.iloc[0].to_dict(), "gene": "ga_new"}])], ignore_index=True
    )  # a gene in B only
    b_alpha["lmer"] = lmer
    satterthwaite = b_alpha["satterthwaite"]
    satterthwaite.loc[6, "df_residual_cond1"] = float(
        short(satterthwaite.loc[6, "df_residual_cond1"] + 0.25)
    )
    weights = b_alpha["voom_weights"]
    weights.loc[7, "s2"] = float(short(weights.loc[7, "s2"] * 1.01))
    status = b_alpha["fit_status"]
    status.loc[0, ["status", "boundary_components"]] = ["success", ""]
    status.loc[2, ["status", "boundary_components"]] = ["boundary", "donor"]
    status.loc[8, ["status", "message"]] = ["failed", "the optimiser raised"]
    status.loc[9, "status"] = "low_df"
    ebayes = b_alpha["ebayes"]
    ebayes.loc[3, "adj_p_cond1"] = 0.06  # was 0.04: lost in B
    ebayes.loc[5, "adj_p_cond1"] = 0.049  # was 0.06: gained in B
    ebayes.loc[1, "adj_p_(Intercept)"] = 0.07  # the intercept crosses too
    ebayes.loc[8, [c for c in ebayes.columns if c.startswith(("t_", "p_", "adj_p_"))]] = np.nan
    write_assay(run_b, "alpha", b_alpha)

    b_beta = copy_tables(beta)
    del b_beta["satterthwaite"]
    b_beta["ebayes"]["s2_prior"] = 0.55
    b_beta["ebayes"]["df_prior"] = 4.5
    write_assay(run_b, "beta", b_beta)

    # Run C: alpha only, unchanged, with no gate table and no run_info.json.
    write_assay(run_c, "alpha", copy_tables(alpha))

    gates(
        [
            gate_row("alpha", "coefficients", "cond1", True, 0.9995, 0.0),
            gate_row("alpha", "sigma", "", False, 0.998, 0.02),
            gate_row("alpha", "theta_donor", "", True, 0.9999, 0.0),
            gate_row("beta", "coefficients", "cond1", True, 0.9999, 0.0),
            gate_row("gamma", "sigma", "", True, 0.9999, 0.0),
            gate_row("beta", "sigma", "", False, 0.990, 0.05, gated=False),
        ]
    ).to_csv(run_a / f"{DATASET}_validation_metrics.csv", index=False)
    gates(
        [
            gate_row("alpha", "coefficients", "cond1", False, 0.997, 0.03),
            gate_row("alpha", "sigma", "", True, 0.9995, 0.0),
            gate_row("alpha", "theta_donor", "", True, 0.9999, 0.0),
            gate_row("beta", "coefficients", "cond1", True, 0.9999, 0.0),
            gate_row("beta", "sigma", "", True, 0.9999, 0.0, gated=False),
        ]
    ).to_csv(run_b / f"{DATASET}_validation_metrics.csv", index=False)

    # Both runs have the label "proposed"; each has its own times. Run B has
    # no time for gamma, which it did not fit, and beta's is text.
    infos = (
        (
            run_a,
            {"preprocessing": 1.5, "model_fitting": 9.0, "total": 10.5},
            {"alpha": 4.0, "beta": 3.0, "gamma": 2.0},
        ),
        (
            run_b,
            {"preprocessing": 1.5, "model_fitting": 7.25, "total": 8.75},
            {"alpha": 3.5, "beta": "not timed"},
        ),
    )
    for folder, seconds, per_assay in infos:
        info = run_info("proposed", seconds, per_assay)
        (folder / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")

    timing = dataset_dir / "timing"
    for name, total in (
        ("py_pinset_timing_proposed_01Jan2026_000000.txt", 10.0),
        ("py_pinset_timing_proposed_reml_weights_01Jan2026_000000.txt", 99.0),
        ("py_pinset_timing_proposed_02Jan2026_000000.txt", 12.5),
    ):
        (timing / name).write_text(f"preprocessing: 1.0 sec\ntotal: {total:.1f} sec\n")
    return dataset_dir


def make_expected(tool) -> None:
    if EXPECTED_ROOT.exists():
        shutil.rmtree(EXPECTED_ROOT)
    for name, (run_a, run_b) in COMPARISONS.items():
        out = EXPECTED_ROOT / name
        tool.compare(DATASET, run_a, run_b, out=out, data_root=INPUT_ROOT)
        report = out / "report.md"
        report.write_text(normalise(report.read_text(), INPUT_ROOT))
        written = sorted(p.name for p in out.iterdir())
        print(f"{name}: {written}")


def main() -> int:
    make_inputs()
    make_expected(load_tool())
    return 0


if __name__ == "__main__":
    sys.exit(main())
