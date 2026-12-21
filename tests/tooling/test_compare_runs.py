"""
validation/python/compare_runs.py reports on two runs of a dataset validation
script as it did when its pins were made.

The pins are under tests/data/compare_runs/: three small run folders in the
layout validate_wells2025.py and validate_perez2022.py write, and the six
files the tool wrote for each of two comparisons of them. They were made by
tests/tooling/make_compare_runs_pins.py from the tool as it stood before its
change to read the cd4_treg comparison as well, and committed before the
change. Each file of each comparison is compared byte for byte in a test of
its own, with the absolute data root written as <root> in the report.

The tool is loaded from its file, because validation/python is not a package.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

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


@pytest.fixture(scope="module")
def compare_runs():
    if not TOOL_PATH.is_file():
        pytest.fail(f"{TOOL_PATH} does not exist")
    spec = importlib.util.spec_from_file_location("compare_runs", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_runs"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules["compare_runs"]
        raise
    yield module
    sys.modules.pop("compare_runs", None)


@pytest.fixture(scope="module")
def written(compare_runs, tmp_path_factory):
    """The tool's report folder for each comparison of the pinned runs."""
    out = {}
    for name, (run_a, run_b) in COMPARISONS.items():
        folder = tmp_path_factory.mktemp(name)
        compare_runs.compare(DATASET, run_a, run_b, out=folder, data_root=INPUT_ROOT)
        out[name] = folder
    return out


def _cases():
    for name in COMPARISONS:
        for file in REPORT_FILES:
            yield pytest.param(name, file, id=f"{name}-{file}")


@pytest.mark.parametrize("name", list(COMPARISONS))
def test_the_same_files_are_written(written, name):
    expected = sorted(p.name for p in (EXPECTED_ROOT / name).iterdir())
    assert sorted(p.name for p in written[name].iterdir()) == expected


@pytest.mark.parametrize(("name", "file"), list(_cases()))
def test_each_file_is_as_pinned(written, name, file):
    expected_path = EXPECTED_ROOT / name / file
    if not expected_path.exists():
        assert not (written[name] / file).exists(), f"{file} was not written when pinned"
        return
    actual = (written[name] / file).read_text()
    if file == "report.md":
        actual = actual.replace(str(INPUT_ROOT.resolve()), ROOT_PLACEHOLDER)
    assert actual == expected_path.read_text()
