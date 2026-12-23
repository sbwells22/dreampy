"""
The check the validation scripts make before they write anything.

The outputs of a release are kept in a folder named for it, such as
``v0_2_0``, beside those of the release before, and are never written over by
accident. Each validation script calls :func:`check_output_folder` on its
output folder before it writes a file, and names its default folder for a
release with :func:`release_folder_name`.

The rules:

- A folder whose name is ``v`` followed by three numbers joined by
  underscores (``v0_2_0``) holds the stored outputs of a release when it
  exists and holds anything at all, a hidden file or an empty folder
  included. Such a folder is refused as an output folder, and so is any
  folder inside it below the dataset's data folder. Outside the data folder
  only the output folder itself is looked at. A new or empty release folder
  is written to, so that a release's folder can be made by its first run.
- A switch, an environment variable the script names (``WELLS2025_OVERWRITE``,
  ``PEREZ2022_OVERWRITE``, ``CD4_TREG_OVERWRITE``), lets a run write into such
  a folder. Unset or empty is off, ``1`` is on, and any other value is an
  error, whatever the folder: a value that is not understood is never taken
  for either.
- The folders a script passes as refused (the R references, the timing
  files, the stored outputs of 0.1.2, the inputs) are refused, with anything
  inside them, whatever the switch says; so is the data folder itself.
- Paths are compared once symbolic links are followed.
- Nothing is created, changed or removed.

This module uses the standard library only, so the tests import it without
the scientific packages.
"""

import os
import re
from collections.abc import Iterable
from pathlib import Path

# ASCII digits only: \d would also match the digits of other scripts.
_STORED_RELEASE_NAME = re.compile(r"v[0-9]+_[0-9]+_[0-9]+")
_RELEASE_VERSION = re.compile(r"([0-9]+)\.([0-9]+)\.([0-9]+)")


def release_folder_name(version: str) -> str:
    """
    The name of the folder for the outputs of a release.

    Parameters
    ----------
    version : str
        A version of three numbers, such as ``"0.2.1"``.

    Returns
    -------
    str
        ``"v"`` and the three numbers joined by underscores, such as
        ``"v0_2_1"``.

    Raises
    ------
    TypeError
        If ``version`` is not a string.
    ValueError
        If ``version`` is not three numbers joined by dots, with nothing
        before or after them: a development or pre-release version such as
        ``"0.2.1.dev0"`` or ``"0.2.1rc1"`` has no release folder, and the
        caller names one.
    """
    if not isinstance(version, str):
        raise TypeError(f"The version must be text, not {type(version).__name__}.")
    match = _RELEASE_VERSION.fullmatch(version)
    if match is None:
        raise ValueError(
            f"The version {version!r} is not three numbers joined by dots, so it "
            f"names no release folder. Give the output folder explicitly."
        )
    return "v" + "_".join(match.groups())


def _overwrite_allowed(switch: str) -> bool:
    """Read the switch: unset or empty is off, "1" is on, anything else raises."""
    value = os.environ.get(switch)
    if value is None or value == "":
        return False
    if value == "1":
        return True
    raise ValueError(
        f"{switch}={value!r} is not understood. Set {switch}=1 to let the run "
        f"write into the stored outputs of a release, or leave it unset."
    )


def _holds_anything(folder: Path) -> bool:
    """True if the folder exists and has at least one entry of any kind."""
    if not folder.is_dir():
        return False
    with os.scandir(folder) as entries:
        return any(True for _ in entries)


def check_output_folder(
    out_dir: str | os.PathLike,
    data_dir: str | os.PathLike,
    switch: str,
    refused: Iterable[tuple[str | os.PathLike, str]] = (),
) -> None:
    """
    Stop before anything is written to a folder a run must not write into.

    Call it before the first file of a run is written.

    Parameters
    ----------
    out_dir : str or path
        The folder the run writes its outputs to. It need not exist.
    data_dir : str or path
        The dataset's data folder. A release folder is looked for at the
        output folder and at each folder between it and this one.
    switch : str
        The name of the environment variable that lets a run write into the
        stored outputs of a release.
    refused : iterable of (path, description)
        Folders the run must never write into or inside, whatever the switch
        says. The description is used in the message.

    Raises
    ------
    ValueError
        If the switch is set to anything but ``""`` or ``"1"``. Checked first,
        for every call.
    NotADirectoryError
        If the output folder exists and is not a folder.
    RuntimeError
        If the output folder is, or is inside, a refused folder; if it is the
        data folder itself; or if it is, or is inside, a release folder that
        holds anything and the switch is not on.
    PermissionError
        If a release folder cannot be listed. It is not taken as empty.
    """
    overwrite = _overwrite_allowed(switch)

    given = Path(out_dir)
    out = given.resolve()
    data = Path(data_dir).resolve()

    if out.exists() and not out.is_dir():
        raise NotADirectoryError(f"The output folder {given} exists and is not a folder.")

    for path, description in refused:
        protected = Path(path).resolve()
        if out == protected or protected in out.parents:
            raise RuntimeError(
                f"The output folder {given} is, or is inside, {description} "
                f"({protected}). Choose another folder."
            )

    if out == data:
        raise RuntimeError(
            f"The output folder {given} is the dataset's data folder itself. "
            f"Outputs go in a folder of their own."
        )

    if data in out.parents:
        candidates = [out] + [folder for folder in out.parents if data in folder.parents]
    else:
        candidates = [out]

    for folder in candidates:
        if not _STORED_RELEASE_NAME.fullmatch(folder.name):
            continue
        if not _holds_anything(folder):
            continue
        if overwrite:
            return None
        raise RuntimeError(
            f"The output folder {given} is, or is inside, {folder}, which holds the "
            f"stored outputs of a release. Set {switch}=1 to write there, or "
            f"choose another folder."
        )
    return None
