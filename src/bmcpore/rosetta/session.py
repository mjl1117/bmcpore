"""Discover the user's own PyRosetta install and start it once.

PyRosetta is licensed and is never vendored here, so nothing in this module assumes where it lives:
the database is found relative to the imported ``pyrosetta`` package, and ``molfile_to_params.py``
(a Rosetta script that PyRosetta does not ship, and that is not redistributable) is looked for only
under ``$ROSETTA``, the root of the user's Rosetta source release.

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

# PyRosetta does not ship molfile_to_params.py (its own load_ligand does a bare
# `import molfile_to_params`, expecting the user to have put Rosetta's copy on sys.path). The only
# place it exists is a Rosetta source release, at this path relative to the release root.
_MOLFILE_NAME = "molfile_to_params.py"
_IN_ROSETTA_TREE = Path("main/source/scripts/python/public") / _MOLFILE_NAME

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
    """Places molfile_to_params.py could be: under ``$ROSETTA``, the only place it ships."""
    root = os.environ.get("ROSETTA")
    return [Path(root) / _IN_ROSETTA_TREE] if root else []


def find_molfile_to_params() -> Path:
    """Path to Rosetta's ``molfile_to_params.py``, from the user's own Rosetta source release."""
    candidates = _molfile_candidates()
    for c in candidates:
        if c.is_file():
            return c
    searched = "\n  ".join(str(c) for c in candidates) or "(nothing: the ROSETTA variable is unset)"
    raise RosettaUnavailable(
        f"{_MOLFILE_NAME} was not found. A working PyRosetta install is not enough: PyRosetta does "
        f"not ship this script. It comes from a Rosetta source release, and it is a Rosetta file "
        f"that cannot be shipped with bmcpore. Download that release and set the ROSETTA "
        f"environment variable to its root, the directory that holds {_IN_ROSETTA_TREE}. "
        f"Searched:\n  {searched}\n{_LICENCE_HINT}"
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
