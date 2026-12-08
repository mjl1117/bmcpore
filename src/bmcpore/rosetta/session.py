"""Discover the user's own PyRosetta install and start it once.

PyRosetta is licensed and is never vendored here, so nothing in this module assumes where it lives:
the database is found relative to the imported ``pyrosetta`` package, and ``molfile_to_params.py``
(a Rosetta script, also not redistributable) is looked for under ``$ROSETTA`` and the install tree.

Importable with no PyRosetta: it is imported lazily, inside ``_import_pyrosetta``.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import ModuleType

from bmcpore.rosetta.protocol import ScoreProtocol

_LICENCE_HINT = (
    "PyRosetta is licensed and is not shipped with bmcpore. Get your own licence and install it "
    "from https://www.rosettacommons.org, then run bmcpore from that environment."
)

# Where molfile_to_params.py sits inside a Rosetta source tree, relative to its root, and inside
# a PyRosetta install directory.
_MOLFILE_NAME = "molfile_to_params.py"
_IN_ROSETTA_TREE = Path("main/source/scripts/python/public") / _MOLFILE_NAME
_IN_PYROSETTA_DIR = (Path(_MOLFILE_NAME), Path("scripts") / _MOLFILE_NAME)

_initialized: ScoreProtocol | None = None


class RosettaUnavailable(RuntimeError):
    """PyRosetta, or a file from a Rosetta install, could not be found on this machine."""


def _import_pyrosetta() -> ModuleType:
    try:
        import pyrosetta  # noqa: PLC0415 - lazy on purpose: the module must import without a licence
    except ImportError as e:
        raise RosettaUnavailable(f"PyRosetta is not importable ({e}). {_LICENCE_HINT}") from e
    return pyrosetta


def _pyrosetta_file() -> Path:
    return Path(_import_pyrosetta().__file__).resolve()


def rosetta_database() -> Path:
    """The Rosetta database directory shipped inside the installed ``pyrosetta`` package."""
    db = _pyrosetta_file().parent / "database"
    if not db.is_dir():
        raise RosettaUnavailable(f"No Rosetta database at {db}. {_LICENCE_HINT}")
    return db


def _molfile_candidates() -> list[Path]:
    """Places molfile_to_params.py could be, in search order: ``$ROSETTA`` first, then the install."""
    found: list[Path] = []
    root = os.environ.get("ROSETTA")
    if root:
        found.append(Path(root) / _IN_ROSETTA_TREE)
    try:
        pkg = _pyrosetta_file().parent
    except RosettaUnavailable:
        return found
    found.extend(pkg / rel for rel in _IN_PYROSETTA_DIR)
    found.extend(pkg.parent / rel for rel in _IN_PYROSETTA_DIR)
    return found


def find_molfile_to_params() -> Path:
    """Path to Rosetta's ``molfile_to_params.py``, from the user's own install."""
    candidates = _molfile_candidates()
    for c in candidates:
        if c.is_file():
            return c
    searched = "\n  ".join(str(c) for c in candidates) or "(no candidate locations: ROSETTA is unset)"
    raise RosettaUnavailable(
        f"{_MOLFILE_NAME} was not found. It is a Rosetta file and cannot be shipped with bmcpore. "
        f"Set the ROSETTA environment variable to the root of your Rosetta source tree, which has "
        f"it under {_IN_ROSETTA_TREE}. Searched:\n  {searched}\n{_LICENCE_HINT}"
    )


def init_session(protocol: ScoreProtocol) -> None:
    """Call ``pyrosetta.init`` once, seeded from ``protocol.seed``.

    A repeat call with an equal protocol does nothing. A different protocol raises ``ValueError``
    (a caller error, not a missing install): PyRosetta's seed cannot be changed in a live process,
    so silently keeping the first would mislabel results.
    """
    global _initialized
    if _initialized is not None:
        if _initialized != protocol:
            raise ValueError(
                "pyrosetta is already initialised with a different protocol; "
                "start a new process to score with another one."
            )
        return
    pyrosetta = _import_pyrosetta()
    pyrosetta.init(f"-mute all -ex1 -ex2 -constant_seed -jran {protocol.seed}")
    _initialized = protocol
