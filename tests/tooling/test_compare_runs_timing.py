"""
The wall-clock time in the report of validation/python/compare_runs.py.

Each side's time is that run's own, read from its run_info.json, which the
validation scripts write beside the outputs of the run: never from the timing
folder, where every run of a configuration has the same label, so that two
runs of one label cannot be told apart there.

The section of the report is a table, a row per time, with A's seconds, B's
and B's over A's:

    dataset layout   preprocessing, model_fitting and total, from "seconds";
                     then "fitting: <assay>" for every assay of either run,
                     from "per_assay_fitting_seconds", in sorted order
    cd4_treg layout  each layer of "seconds", then total, their sum

A time a run did not record is an empty cell, and so is the ratio of a row
without both times or with no time in A. A run without run_info.json, or
whose run_info.json has no "seconds", is "not recorded", and the report says
so; with neither side recorded there is no table. A value that is not a
number of seconds (text, negative, not finite) is an empty cell.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "validation" / "python" / "compare_runs.py"

DATASET = "timeset"
HEADER = ["", "A (sec)", "B (sec)", "B over A"]


@pytest.fixture(scope="module")
def tool():
    if not TOOL_PATH.is_file():
        pytest.fail(f"{TOOL_PATH} does not exist")
    spec = importlib.util.spec_from_file_location("compare_runs_timing", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_runs_timing"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules["compare_runs_timing"]
        raise
    yield module
    del sys.modules["compare_runs_timing"]


# =============================================================================
# Runs
# =============================================================================


def _ebayes(prefix):
    genes = [f"{prefix}{i}" for i in range(4)]
    return pd.DataFrame(
        {
            "gene": genes,
            "s2_prior": 0.5,
            "df_prior": 4.0,
            "t_cond1": [1.0, -2.0, 0.5, 3.0],
            "adj_p_cond1": [0.2, 0.01, 0.6, 0.03],
        }
    )


def _seconds(preprocessing, fitting, assays):
    return {
        "seconds": {
            "preprocessing": preprocessing,
            "model_fitting": fitting,
            "total": preprocessing + fitting,
        },
        "per_assay_fitting_seconds": assays,
    }


def write_dataset_run(folder, assays=("alpha", "beta"), info="default"):
    """A dataset run of the given assays, labelled "proposed" like every run of that config."""
    folder.mkdir(parents=True)
    for assay in assays:
        _ebayes(assay[0]).to_csv(folder / f"{assay}_py_ebayes.csv", index=False)
    if info is None:
        return
    if info == "default":
        info = _seconds(100.0, 200.0, {a: 100.0 for a in assays})
    record = {"dataset": DATASET, "config": "proposed", "label": "proposed", **info}
    (folder / "run_info.json").write_text(json.dumps(record, indent=2) + "\n")


@pytest.fixture
def root(tmp_path):
    data_root = tmp_path / "data"
    (data_root / DATASET).mkdir(parents=True)
    return data_root


def compare(tool, root, dataset=DATASET):
    out = root.parent / "report"
    tool.compare(dataset, "run_a", "run_b", out=out, data_root=root)
    return (out / "report.md").read_text()


def time_section(report):
    start = report.index("## 6.")
    return report[start:]


def time_table(report):
    """The rows of the time table, by their first cell: (A, B, B over A) as text."""
    rows = {}
    header = None
    for line in time_section(report).splitlines():
        if not line.startswith("|") or line.startswith("|---"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
            continue
        rows[cells[0]] = tuple(cells[1:])
    return header, rows


def number(cell):
    return float(cell) if cell else None


# =============================================================================
# Each run's own time
# =============================================================================


def test_the_table_has_a_column_for_each_run_and_their_ratio(tool, root):
    write_dataset_run(root / DATASET / "run_a")
    write_dataset_run(root / DATASET / "run_b")
    header, _ = time_table(compare(tool, root))

    assert header == HEADER


def test_two_runs_with_one_label_each_get_their_own_total(tool, root):
    write_dataset_run(root / DATASET / "run_a", info=_seconds(100.0, 200.0, {}))
    write_dataset_run(root / DATASET / "run_b", info=_seconds(100.0, 170.0, {}))
    _, rows = time_table(compare(tool, root))

    assert number(rows["total"][0]) == 300.0
    assert number(rows["total"][1]) == 270.0


@pytest.mark.parametrize(
    ("row", "a", "b"),
    [("preprocessing", 100.0, 80.0), ("model_fitting", 200.0, 170.0), ("total", 300.0, 250.0)],
)
def test_each_time_of_the_run_has_a_row(tool, root, row, a, b):
    write_dataset_run(root / DATASET / "run_a", info=_seconds(100.0, 200.0, {}))
    write_dataset_run(root / DATASET / "run_b", info=_seconds(80.0, 170.0, {}))
    _, rows = time_table(compare(tool, root))

    assert (number(rows[row][0]), number(rows[row][1])) == (a, b)


def test_the_ratio_is_b_over_a(tool, root):
    write_dataset_run(root / DATASET / "run_a", info=_seconds(100.0, 200.0, {}))
    write_dataset_run(root / DATASET / "run_b", info=_seconds(100.0, 170.0, {}))
    _, rows = time_table(compare(tool, root))

    assert number(rows["model_fitting"][2]) == pytest.approx(0.85)


def test_the_timing_folder_is_not_read(tool, root):
    """Files of the runs' label with other times change nothing."""
    write_dataset_run(root / DATASET / "run_a", info=_seconds(100.0, 200.0, {}))
    write_dataset_run(root / DATASET / "run_b", info=_seconds(100.0, 170.0, {}))
    timing = root / DATASET / "timing"
    timing.mkdir()
    for name, total in (("01Jan2026_000000", 5.0), ("02Jan2026_000000", 7.0)):
        (timing / f"py_{DATASET}_timing_proposed_{name}.txt").write_text(
            f"preprocessing: 1.0 sec\ntotal: {total:.1f} sec\n"
        )
    _, rows = time_table(compare(tool, root))

    assert (number(rows["total"][0]), number(rows["total"][1])) == (300.0, 270.0)


def test_the_report_says_where_the_times_come_from(tool, root):
    write_dataset_run(root / DATASET / "run_a")
    write_dataset_run(root / DATASET / "run_b")
    section = time_section(compare(tool, root))

    assert "run_info.json" in section
    assert "timing/" not in section


def test_the_report_says_one_run_gives_no_measure_of_variation(tool, root):
    write_dataset_run(root / DATASET / "run_a")
    write_dataset_run(root / DATASET / "run_b")
    section = time_section(compare(tool, root))

    assert "run-to-run variation" in section


# =============================================================================
# The assays
# =============================================================================


def test_each_assay_has_a_row_of_its_fitting_time(tool, root):
    write_dataset_run(
        root / DATASET / "run_a", info=_seconds(1.0, 5.0, {"alpha": 3.4, "beta": 1.6})
    )
    write_dataset_run(
        root / DATASET / "run_b", info=_seconds(1.0, 5.0, {"alpha": 3.1, "beta": 1.9})
    )
    _, rows = time_table(compare(tool, root))

    assert (number(rows["fitting: alpha"][0]), number(rows["fitting: alpha"][1])) == (3.4, 3.1)
    assert (number(rows["fitting: beta"][0]), number(rows["fitting: beta"][1])) == (1.6, 1.9)


def test_the_assays_come_after_the_totals_in_sorted_order(tool, root):
    write_dataset_run(
        root / DATASET / "run_a", info=_seconds(1.0, 5.0, {"beta": 1.0, "alpha": 1.0})
    )
    write_dataset_run(
        root / DATASET / "run_b", info=_seconds(1.0, 5.0, {"beta": 1.0, "alpha": 1.0})
    )
    _, rows = time_table(compare(tool, root))

    assert list(rows) == [
        "preprocessing",
        "model_fitting",
        "total",
        "fitting: alpha",
        "fitting: beta",
    ]


def test_an_assay_timed_in_one_run_only_has_an_empty_cell_and_no_ratio(tool, root):
    write_dataset_run(
        root / DATASET / "run_a",
        assays=("alpha", "gamma"),
        info=_seconds(1.0, 5.0, {"alpha": 3.0, "gamma": 2.0}),
    )
    write_dataset_run(
        root / DATASET / "run_b", assays=("alpha",), info=_seconds(1.0, 3.0, {"alpha": 3.0})
    )
    _, rows = time_table(compare(tool, root))

    assert rows["fitting: gamma"] == ("2", "", "")


# =============================================================================
# Times not recorded
# =============================================================================


def test_a_run_without_run_info_is_not_recorded(tool, root):
    write_dataset_run(root / DATASET / "run_a", info=_seconds(100.0, 200.0, {}))
    write_dataset_run(root / DATASET / "run_b", info=None)
    report = compare(tool, root)
    _, rows = time_table(report)

    assert "Not recorded in B" in time_section(report)
    assert rows["total"] == ("300", "", "")


def test_a_run_info_without_seconds_is_not_recorded(tool, root):
    write_dataset_run(root / DATASET / "run_a", info={})
    write_dataset_run(root / DATASET / "run_b", info=_seconds(100.0, 200.0, {}))
    report = compare(tool, root)
    _, rows = time_table(report)

    assert "Not recorded in A" in time_section(report)
    assert rows["total"] == ("", "300", "")


def test_with_neither_run_recorded_there_is_no_table(tool, root):
    write_dataset_run(root / DATASET / "run_a", info=None)
    write_dataset_run(root / DATASET / "run_b", info=None)
    report = compare(tool, root)
    header, rows = time_table(report)

    assert "Not recorded in either run" in time_section(report)
    assert header is None and rows == {}


def test_no_time_in_a_gives_no_ratio(tool, root):
    write_dataset_run(root / DATASET / "run_a", info=_seconds(0.0, 0.0, {}))
    write_dataset_run(root / DATASET / "run_b", info=_seconds(1.0, 2.0, {}))
    _, rows = time_table(compare(tool, root))

    assert rows["model_fitting"][2] == ""


@pytest.mark.parametrize(
    "value", ["slow", -1.0, None, [1.0]], ids=["text", "negative", "null", "list"]
)
def test_a_value_that_is_not_seconds_is_an_empty_cell(tool, root, value):
    write_dataset_run(
        root / DATASET / "run_a", info=_seconds(1.0, 5.0, {"alpha": 3.0, "beta": 1.0})
    )
    info = _seconds(1.0, 5.0, {"alpha": value, "beta": 1.0})
    write_dataset_run(root / DATASET / "run_b", info=info)
    _, rows = time_table(compare(tool, root))

    assert rows["fitting: alpha"] == ("3", "", "")
    assert number(rows["fitting: beta"][1]) == 1.0


def test_seconds_that_are_not_a_table_are_not_recorded(tool, root):
    write_dataset_run(root / DATASET / "run_a", info={"seconds": 300.0})
    write_dataset_run(root / DATASET / "run_b", info=_seconds(100.0, 200.0, {}))
    report = compare(tool, root)

    assert "Not recorded in A" in time_section(report)


def test_a_run_info_that_is_not_json_is_not_recorded(tool, root):
    write_dataset_run(root / DATASET / "run_a", info=None)
    (root / DATASET / "run_a" / "run_info.json").write_text("{not json")
    write_dataset_run(root / DATASET / "run_b", info=_seconds(100.0, 200.0, {}))
    report = compare(tool, root)

    assert "Not recorded in A" in time_section(report)


def test_a_non_finite_time_is_an_empty_cell(tool, root):
    write_dataset_run(root / DATASET / "run_a", info=_seconds(100.0, 200.0, {}))
    run_b = root / DATASET / "run_b"
    write_dataset_run(run_b, info=None)
    (run_b / "run_info.json").write_text(
        '{"seconds": {"preprocessing": NaN, "model_fitting": 170.0, "total": Infinity}}'
    )
    _, rows = time_table(compare(tool, root))

    assert rows["preprocessing"][1] == ""
    assert rows["total"][1] == ""
    assert number(rows["model_fitting"][1]) == 170.0


# =============================================================================
# cd4_treg
# =============================================================================


def write_cd4_treg_run(folder, seconds):
    """The least a cd4_treg run needs: its metrics, one fit table, and run_info.json."""
    folder.mkdir(parents=True)
    pd.DataFrame(
        [dict(layer="layer_a", run="sex_age_satterthwaite", quantity="estimate", n_values=2,
              max_abs_diff=0.0, max_rel_diff=0.0, pearson_r=1.0, gate="", n_past_tolerance=0,
              passed=True)]
    ).to_csv(folder / "cd4_treg_py_metrics.csv", index=False)  # fmt: skip
    fit = pd.DataFrame(
        {
            "run": "sex_age_satterthwaite",
            "gene": ["g0", "g1"],
            "column": "sexmale",
            "kind": "coefficient",
            **{
                q: [0.5, 0.25]
                for q in ("estimate", "stdev_unscaled", "df_residual", "df_total", "t", "lods")
            },
            "p_value": [0.5, 0.25],
        }
    )
    fit.to_csv(folder / "cd4_treg_py_fit_layer_a_sex_age_satterthwaite.csv", index=False)
    if seconds is not None:
        (folder / "run_info.json").write_text(json.dumps({"seconds": seconds}) + "\n")


@pytest.fixture
def cd4_root(tmp_path):
    data_root = tmp_path / "data"
    (data_root / "wells2025" / "cd4_treg").mkdir(parents=True)
    return data_root


def test_cd4_treg_has_a_row_for_each_layer_and_their_total(tool, cd4_root):
    folder = cd4_root / "wells2025" / "cd4_treg"
    write_cd4_treg_run(folder / "run_a", {"layer_a": 30.0, "layer_b": 300.0})
    write_cd4_treg_run(folder / "run_b", {"layer_a": 27.0, "layer_b": 280.0})
    _, rows = time_table(compare(tool, cd4_root, dataset="cd4_treg"))

    assert list(rows) == ["layer_a", "layer_b", "total"]
    assert (number(rows["layer_a"][0]), number(rows["layer_a"][1])) == (30.0, 27.0)
    assert (number(rows["total"][0]), number(rows["total"][1])) == (330.0, 307.0)


def test_cd4_treg_layer_run_in_one_run_only_has_an_empty_cell(tool, cd4_root):
    folder = cd4_root / "wells2025" / "cd4_treg"
    write_cd4_treg_run(folder / "run_a", {"layer_a": 30.0, "layer_b": 300.0})
    write_cd4_treg_run(folder / "run_b", {"layer_a": 27.0})
    _, rows = time_table(compare(tool, cd4_root, dataset="cd4_treg"))

    assert rows["layer_b"] == ("300", "", "")
    assert np.isclose(number(rows["total"][1]), 27.0)


def test_cd4_treg_without_run_info_is_not_recorded(tool, cd4_root):
    folder = cd4_root / "wells2025" / "cd4_treg"
    write_cd4_treg_run(folder / "run_a", None)
    write_cd4_treg_run(folder / "run_b", {"layer_a": 27.0, "layer_b": 280.0})
    report = compare(tool, cd4_root, dataset="cd4_treg")

    assert "Not recorded in A" in time_section(report)
