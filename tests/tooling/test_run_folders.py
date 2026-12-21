"""
The validation scripts never write into the stored outputs of a release
without being told to.

The outputs of a release are kept in a folder named for it, such as v0_2_0,
beside those of the release before. validation/python/run_folders.py holds
the one check the three validation scripts make before they write anything.

    1. A folder whose name is v, then three numbers joined by underscores,
       is refused when it exists and holds anything. A new folder and an
       empty one are written to, so a release's folder can be made by its
       first run.
    2. The folder an output goes to is refused when it is such a folder, or
       is inside one below the dataset's data folder. Outside the data
       folder only the output folder itself is looked at.
    3. A switch, an environment variable named by the script, lets a run
       write there. Unset or empty is off and "1" is on; any other value
       is an error, whatever folder is given.
    4. The folders a run must never write into (the R references, the
       timing files, the stored outputs of 0.1.2, the inputs) are refused
       whatever the switch says, and so is the data folder itself.
    5. Paths are compared once symbolic links are followed.
    6. The check changes nothing on disk.
    7. The default folder of a run is named from a version of three
       numbers; anything else is an error.

The module is loaded from its file, because validation/python is not a
package. Every test fails until the module exists.
"""

import contextlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "validation" / "python" / "run_folders.py"
MODULE_NAME = "run_folders"

SWITCH = "DREAMPY_TEST_OVERWRITE"


# -----------------------------------------------------------------------------
# The module, and the folders
# -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def run_folders():
    if not MODULE_PATH.is_file():
        pytest.fail(f"{MODULE_PATH} does not exist")
    spec = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[MODULE_NAME]
        raise
    yield module
    sys.modules.pop(MODULE_NAME, None)


@pytest.fixture
def switch_off(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)


@pytest.fixture
def switch_on(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / "data" / "dataset"
    folder.mkdir(parents=True)
    return folder


def _holding_a_file(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "assay_py_lmer.csv").write_text("gene,value\n")
    return folder


def _tree(root):
    return sorted(
        (str(path.relative_to(root)), path.is_dir(), path.stat().st_size if path.is_file() else 0)
        for path in root.rglob("*")
    )


def _symlink(link, target):
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"symbolic links cannot be made here: {error}")


# -----------------------------------------------------------------------------
# 1. A stored-release folder that holds anything is refused
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["v0_2_0", "v0_2_1", "v1_0_0", "v10_20_300"])
def test_a_stored_release_folder_that_holds_a_file_is_refused(
    run_folders, data_dir, switch_off, name
):
    out = _holding_a_file(data_dir / name)
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(out, data_dir, SWITCH)


def test_the_refusal_names_the_folder_and_the_switch(run_folders, data_dir, switch_off):
    out = _holding_a_file(data_dir / "v0_2_0")
    with pytest.raises(RuntimeError) as raised:
        run_folders.check_output_folder(out, data_dir, SWITCH)
    message = str(raised.value)
    assert "v0_2_0" in message
    assert SWITCH in message


@pytest.mark.parametrize(
    "name",
    ["v0_2", "v0_2_0_reml", "V0_2_0", "0_2_0", "v0.2.0", "xv0_2_0", "v0_2_0x", "proposed"],
)
def test_a_folder_whose_name_is_not_a_release_is_written_to(
    run_folders, data_dir, switch_off, name
):
    out = _holding_a_file(data_dir / name)
    assert run_folders.check_output_folder(out, data_dir, SWITCH) is None


def test_a_new_stored_release_folder_is_written_to(run_folders, data_dir, switch_off):
    out = data_dir / "v0_2_1"
    assert run_folders.check_output_folder(out, data_dir, SWITCH) is None


def test_an_empty_stored_release_folder_is_written_to(run_folders, data_dir, switch_off):
    out = data_dir / "v0_2_1"
    out.mkdir()
    assert run_folders.check_output_folder(out, data_dir, SWITCH) is None


def test_a_stored_release_folder_that_holds_only_an_empty_folder_is_refused(
    run_folders, data_dir, switch_off
):
    out = data_dir / "v0_2_0"
    (out / "comparisons").mkdir(parents=True)
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(out, data_dir, SWITCH)


def test_a_stored_release_folder_that_holds_only_a_hidden_file_is_refused(
    run_folders, data_dir, switch_off
):
    out = data_dir / "v0_2_0"
    out.mkdir()
    (out / ".DS_Store").write_bytes(b"\x00")
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(out, data_dir, SWITCH)


# -----------------------------------------------------------------------------
# 2. A folder inside a stored-release folder
# -----------------------------------------------------------------------------


def test_a_new_folder_inside_a_stored_release_folder_is_refused(run_folders, data_dir, switch_off):
    _holding_a_file(data_dir / "v0_2_0")
    out = data_dir / "v0_2_0" / "reml_weights"
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(out, data_dir, SWITCH)


def test_a_folder_inside_an_empty_stored_release_folder_is_written_to(
    run_folders, data_dir, switch_off
):
    (data_dir / "v0_2_1").mkdir()
    out = data_dir / "v0_2_1" / "reml_weights"
    assert run_folders.check_output_folder(out, data_dir, SWITCH) is None


def test_a_stored_release_name_above_the_data_folder_is_not_looked_at(
    run_folders, tmp_path, switch_off
):
    data_dir = tmp_path / "v9_9_9" / "dataset"
    data_dir.mkdir(parents=True)
    (tmp_path / "v9_9_9" / "notes.txt").write_text("held\n")
    out = data_dir / "proposed"
    assert run_folders.check_output_folder(out, data_dir, SWITCH) is None


def test_outside_the_data_folder_a_stored_release_folder_is_refused(
    run_folders, tmp_path, data_dir, switch_off
):
    out = _holding_a_file(tmp_path / "elsewhere" / "v0_2_0")
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(out, data_dir, SWITCH)


def test_outside_the_data_folder_only_the_output_folder_is_looked_at(
    run_folders, tmp_path, data_dir, switch_off
):
    _holding_a_file(tmp_path / "elsewhere" / "v0_2_0")
    out = tmp_path / "elsewhere" / "v0_2_0" / "run"
    assert run_folders.check_output_folder(out, data_dir, SWITCH) is None


# -----------------------------------------------------------------------------
# 3. The switch
# -----------------------------------------------------------------------------


def test_the_switch_lets_a_run_write_into_a_stored_release_folder(run_folders, data_dir, switch_on):
    out = _holding_a_file(data_dir / "v0_2_0")
    assert run_folders.check_output_folder(out, data_dir, SWITCH) is None


def test_the_switch_lets_a_run_write_inside_a_stored_release_folder(
    run_folders, data_dir, switch_on
):
    _holding_a_file(data_dir / "v0_2_0")
    out = data_dir / "v0_2_0" / "reml_weights"
    assert run_folders.check_output_folder(out, data_dir, SWITCH) is None


def test_an_empty_switch_is_off(run_folders, data_dir, monkeypatch):
    monkeypatch.setenv(SWITCH, "")
    out = _holding_a_file(data_dir / "v0_2_0")
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(out, data_dir, SWITCH)


@pytest.mark.parametrize("value", ["0", "true", "yes", "2", " 1", "1 ", "on"])
def test_a_switch_that_is_not_1_is_an_error(run_folders, data_dir, monkeypatch, value):
    monkeypatch.setenv(SWITCH, value)
    out = data_dir / "proposed"
    with pytest.raises(ValueError) as raised:
        run_folders.check_output_folder(out, data_dir, SWITCH)
    message = str(raised.value)
    assert SWITCH in message
    assert "1" in message


def test_the_switch_is_read_from_the_variable_the_script_names(run_folders, data_dir, monkeypatch):
    monkeypatch.setenv("DREAMPY_TEST_OTHER_OVERWRITE", "1")
    monkeypatch.delenv(SWITCH, raising=False)
    out = _holding_a_file(data_dir / "v0_2_0")
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(out, data_dir, SWITCH)


# -----------------------------------------------------------------------------
# 4. Folders a run never writes into
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("switch", ["off", "on"])
def test_a_refused_folder_is_refused_whatever_the_switch(
    run_folders, data_dir, monkeypatch, switch
):
    if switch == "on":
        monkeypatch.setenv(SWITCH, "1")
    else:
        monkeypatch.delenv(SWITCH, raising=False)
    r_ref = data_dir / "r_ref"
    r_ref.mkdir()
    with pytest.raises(RuntimeError) as raised:
        run_folders.check_output_folder(
            r_ref, data_dir, SWITCH, refused=[(r_ref, "the R references")]
        )
    assert "the R references" in str(raised.value)


@pytest.mark.parametrize("switch", ["off", "on"])
def test_a_folder_inside_a_refused_folder_is_refused_whatever_the_switch(
    run_folders, data_dir, monkeypatch, switch
):
    if switch == "on":
        monkeypatch.setenv(SWITCH, "1")
    else:
        monkeypatch.delenv(SWITCH, raising=False)
    timing = data_dir / "timing"
    timing.mkdir()
    with pytest.raises(RuntimeError) as raised:
        run_folders.check_output_folder(
            timing / "run", data_dir, SWITCH, refused=[(timing, "the timing files")]
        )
    assert "the timing files" in str(raised.value)


def test_the_stored_outputs_of_0_1_2_stay_refused_with_the_switch(run_folders, data_dir, switch_on):
    stored = _holding_a_file(data_dir / "v0_1_2")
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(
            stored, data_dir, SWITCH, refused=[(stored, "the stored outputs of 0.1.2")]
        )


def test_a_refused_folder_that_does_not_exist_is_still_refused(run_folders, data_dir, switch_off):
    inputs = data_dir / "inputs"
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(inputs, data_dir, SWITCH, refused=[(inputs, "the inputs")])


@pytest.mark.parametrize("switch", ["off", "on"])
def test_the_data_folder_itself_is_refused(run_folders, data_dir, monkeypatch, switch):
    if switch == "on":
        monkeypatch.setenv(SWITCH, "1")
    else:
        monkeypatch.delenv(SWITCH, raising=False)
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(data_dir, data_dir, SWITCH)


def test_an_output_folder_that_is_a_file_is_an_error(run_folders, data_dir, switch_off):
    out = data_dir / "proposed"
    out.write_text("not a folder\n")
    with pytest.raises(NotADirectoryError):
        run_folders.check_output_folder(out, data_dir, SWITCH)


def test_a_bad_switch_is_reported_before_a_refused_folder(run_folders, data_dir, monkeypatch):
    monkeypatch.setenv(SWITCH, "true")
    r_ref = data_dir / "r_ref"
    r_ref.mkdir()
    with pytest.raises(ValueError):
        run_folders.check_output_folder(
            r_ref, data_dir, SWITCH, refused=[(r_ref, "the R references")]
        )


# -----------------------------------------------------------------------------
# 5. Symbolic links
# -----------------------------------------------------------------------------


def test_a_link_to_a_stored_release_folder_is_refused(run_folders, data_dir, switch_off):
    _holding_a_file(data_dir / "v0_2_0")
    link = data_dir / "latest"
    _symlink(link, data_dir / "v0_2_0")
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(link, data_dir, SWITCH)


def test_a_folder_inside_a_link_to_a_stored_release_folder_is_refused(
    run_folders, data_dir, switch_off
):
    _holding_a_file(data_dir / "v0_2_0")
    link = data_dir / "latest"
    _symlink(link, data_dir / "v0_2_0")
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(link / "run", data_dir, SWITCH)


def test_a_link_to_a_refused_folder_is_refused(run_folders, data_dir, switch_on):
    r_ref = data_dir / "r_ref"
    r_ref.mkdir()
    link = data_dir / "references"
    _symlink(link, r_ref)
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(
            link, data_dir, SWITCH, refused=[(r_ref, "the R references")]
        )


# -----------------------------------------------------------------------------
# 6. Nothing on disk changes
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("switch", ["off", "on"])
def test_the_check_changes_nothing_on_disk(run_folders, tmp_path, data_dir, monkeypatch, switch):
    if switch == "on":
        monkeypatch.setenv(SWITCH, "1")
    else:
        monkeypatch.delenv(SWITCH, raising=False)
    _holding_a_file(data_dir / "v0_2_0")
    (data_dir / "v0_2_1").mkdir()
    before = _tree(tmp_path)
    for out in (
        data_dir / "v0_2_0",
        data_dir / "v0_2_1",
        data_dir / "v0_3_0",
        data_dir / "proposed" / "deeper",
    ):
        with contextlib.suppress(RuntimeError):
            run_folders.check_output_folder(out, data_dir, SWITCH)
    assert _tree(tmp_path) == before


def test_the_check_takes_text_paths(run_folders, data_dir, switch_off):
    out = _holding_a_file(data_dir / "v0_2_0")
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(os.fspath(out), os.fspath(data_dir), SWITCH)


# -----------------------------------------------------------------------------
# 7. The default folder of a run, from the installed version
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "name"),
    [("0.2.1", "v0_2_1"), ("0.2.0", "v0_2_0"), ("1.0.0", "v1_0_0"), ("10.20.300", "v10_20_300")],
)
def test_a_version_of_three_numbers_names_its_folder(run_folders, version, name):
    assert run_folders.release_folder_name(version) == name


@pytest.mark.parametrize(
    "version",
    ["0.2.1.dev0", "0.2.1rc1", "0.2", "1.2.3.4", "v0.2.1", "", " 0.2.1", "0.2.1 ", "0.2.x"],
)
def test_any_other_version_is_an_error(run_folders, version):
    with pytest.raises(ValueError) as raised:
        run_folders.release_folder_name(version)
    assert repr(version) in str(raised.value)


def test_a_folder_named_from_a_version_is_one_the_check_guards(run_folders, data_dir, switch_off):
    out = _holding_a_file(data_dir / run_folders.release_folder_name("0.2.1"))
    with pytest.raises(RuntimeError):
        run_folders.check_output_folder(out, data_dir, SWITCH)
