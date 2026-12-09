"""PubChem records to Rosetta ``.params`` residue definitions.

Three steps, each its own function so each is testable on its own:

1. :func:`fetch_pubchem_sdf` downloads the **3D** conformer record for a CID. A 2D-only record is
   refused (:class:`NoThreeDimensionalRecord`), never converted: flat coordinates would go on to
   produce a plausible-looking params file with meaningless geometry.
2. :func:`sdf_to_molfile` cuts the one molecule out of the SDF and checks it is usable.
3. :func:`generate_params` runs Rosetta's ``molfile_to_params.py`` on it.

``molfile_to_params.py`` is a Rosetta script, not redistributable, and PyRosetta does not ship it, so
it is never vendored here: :func:`bmcpore.rosetta.session.find_molfile_to_params` looks for it under
the user's own ``$ROSETTA`` and raises :class:`~bmcpore.rosetta.session.RosettaUnavailable`, with
the instructions, when it is absent. That error is left to propagate; it is not rewrapped and there
is no fallback. Nothing in this module imports PyRosetta.

Generated params files are gitignored (``*.params``); the index the stage writes records only a CID
and hashes.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import requests

from bmcpore import __version__
from bmcpore.rosetta.session import find_molfile_to_params

PUBCHEM_REST = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid"
USER_AGENT = f"bmcpore/{__version__}"
_TIMEOUT = (10, 120)  # (connect, read) seconds
_RUN_TIMEOUT = 300    # seconds for one molfile_to_params.py run
_NAME = re.compile(r"[A-Za-z0-9]{1,4}")
_PARAMS_NAME = re.compile(r"^NAME[ \t]+(\S+)", re.M)
_PARAMS_ATOM = re.compile(r"^ATOM[ \t]", re.M)  # not ATOM_ALIAS, which has no space after ATOM


class NoThreeDimensionalRecord(ValueError):
    """PubChem has no 3D conformer for this compound, or the record returned is flat."""


class LigandFetchError(RuntimeError):
    """PubChem could not be reached, or answered with an unexpected status."""


# --------------------------------------------------------------------------------------------
# Molfile reading
# --------------------------------------------------------------------------------------------

def _atoms(block: list[str], label: str) -> list[tuple[str, float]]:
    """``(element, z)`` for each atom of a V2000 molblock (header, counts line, atoms, ... ``M  END``)."""
    if len(block) < 5 or "V2000" not in block[3]:
        raise ValueError(f"{label}: not a V2000 molfile (the counts line is missing or says otherwise)")
    try:
        n = int(block[3][0:3])
        return [(row[31:34].strip(), float(row[20:30])) for row in block[4:4 + n]]
    except ValueError as exc:
        raise ValueError(f"{label}: unreadable atom block ({exc})") from exc


def _first_molblock(text: str, label: str) -> list[str]:
    """The first record's connection table, through ``M  END``; refuses an SDF with several molecules."""
    records = [r for r in text.replace("\r\n", "\n").split("$$$$\n") if r.strip()]
    if len(records) != 1:
        raise ValueError(f"{label}: expected exactly one record, found {len(records)}")
    lines = records[0].split("\n")
    if "M  END" not in lines:
        raise ValueError(f"{label}: no 'M  END' line, so this is not a complete molfile")
    return lines[: lines.index("M  END") + 1]


def _require_three_dimensional(atoms: list[tuple[str, float]], label: str) -> None:
    if not atoms or all(z == 0.0 for _, z in atoms):
        raise NoThreeDimensionalRecord(f"{label}: every atom has z = 0, so this is a flat 2D record")


# --------------------------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------------------------

def _http_get(url: str) -> tuple[int, str]:
    """``(status, body)``. The seam the offline tests replace."""
    try:
        resp = requests.get(url, timeout=_TIMEOUT, headers={"User-Agent": USER_AGENT})
    except requests.RequestException as exc:
        raise LigandFetchError(f"request to {url} failed ({exc})") from exc
    return resp.status_code, resp.text


def fetch_pubchem_sdf(cid: int, dest: Path) -> Path:
    """Download the 3D SDF for ``cid`` into the directory ``dest``; returns ``dest / "CID<cid>.sdf"``.

    The ``record_type=3d`` record is requested. PubChem answers 404 when a compound has no 3D
    conformer (it declines to generate one for, for example, salts and multi-component entries),
    and that, or a 200 whose atoms are all flat, raises :class:`NoThreeDimensionalRecord` naming the
    CID. Any other failure raises :class:`LigandFetchError`. Nothing is left at the destination on
    failure.
    """
    if isinstance(cid, bool) or not isinstance(cid, int) or cid <= 0:
        raise ValueError(f"invalid PubChem CID {cid!r}: expected a positive integer")
    url = f"{PUBCHEM_REST}/{cid}/SDF?record_type=3d"
    status, text = _http_get(url)
    if status == 404:
        raise NoThreeDimensionalRecord(f"CID {cid}: PubChem has no 3D record for this compound (HTTP 404 from {url})")
    if status != 200:
        raise LigandFetchError(f"CID {cid}: HTTP {status} from {url}")
    label = f"CID {cid}"
    _require_three_dimensional(_atoms(_first_molblock(text, label), label), label)

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"CID{cid}.sdf"
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def sdf_to_molfile(sdf: Path, dest: Path) -> Path:
    """Write the single molecule of ``sdf`` to ``dest`` as a V2000 molfile; returns ``dest``.

    Refuses a flat record (:class:`NoThreeDimensionalRecord`) and one with no explicit hydrogens
    (``ValueError``): ``molfile_to_params.py`` types atoms from the hydrogens it is given.
    """
    sdf, dest = Path(sdf), Path(dest)
    label = sdf.name
    block = _first_molblock(sdf.read_text(encoding="utf-8"), label)
    atoms = _atoms(block, label)
    _require_three_dimensional(atoms, label)
    if not any(el == "H" for el, _ in atoms):
        raise ValueError(f"{label}: no explicit hydrogens; request the 3D record, which carries them")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        tmp.write_text("\n".join(block) + "\n", encoding="utf-8")
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def molfile_atom_count(molfile: Path) -> int:
    """Atoms in a V2000 molfile, read from the file."""
    molfile = Path(molfile)
    return len(_atoms(molfile.read_text(encoding="utf-8").split("\n"), molfile.name))


# --------------------------------------------------------------------------------------------
# Params generation
# --------------------------------------------------------------------------------------------

def _run_molfile_to_params(script: Path, molfile: Path, name: str, workdir: Path) -> None:
    """Run the user's ``molfile_to_params.py`` with ``workdir`` as cwd. The seam the tests replace.

    Raises ``RuntimeError`` carrying the script's stderr on a non-zero exit or a timeout.
    """
    cmd = [sys.executable, str(script), "-n", name, "--clobber", str(molfile)]
    try:
        proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=_RUN_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{name}: molfile_to_params.py did not finish within {_RUN_TIMEOUT} s") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"{name}: molfile_to_params.py exited {proc.returncode}: "
                           f"{(proc.stderr or proc.stdout).strip()[-500:]}")


def check_params(params: Path, name: str, n_atoms: int) -> None:
    """Open ``params`` and refuse it if it is not the residue that was asked for.

    Its ``NAME`` line must equal ``name`` (a script that truncates a four-character name to three
    would otherwise yield a params file that defines a different residue than the index claims) and
    it must define ``n_atoms`` atoms, the count in the molfile it came from. ``RuntimeError`` names
    both values of whichever disagrees.
    """
    text = Path(params).read_text(encoding="utf-8", errors="replace")
    m = _PARAMS_NAME.search(text)
    found = m.group(1) if m else None
    if found != name:
        raise RuntimeError(f"{name}: the params file names its residue {found!r}, but {name!r} was requested")
    n = len(_PARAMS_ATOM.findall(text))
    if n != n_atoms:
        raise RuntimeError(f"{name}: the params file defines {n} atoms, but the molfile it came from has {n_atoms}")


def generate_params(molfile: Path, name: str, out_dir: Path) -> Path:
    """Generate ``out_dir / "<name>.params"`` (and the conformer files beside it) from ``molfile``.

    The script is located first, so a machine without the user's Rosetta release fails here with
    :class:`~bmcpore.rosetta.session.RosettaUnavailable` before anything is run or written.
    Generation happens in a temporary directory inside ``out_dir`` and the results are moved into
    place only once the script has succeeded and produced ``<name>.params``; a failure leaves
    ``out_dir`` exactly as it was. The params are opened and checked against ``name`` and the
    molfile's atom count (:func:`check_params`) before anything is moved. Returns the params path.
    """
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(f"invalid ligand name {name!r}: expected one to four letters or digits")
    script = find_molfile_to_params()
    molfile, out_dir = Path(molfile), Path(out_dir)
    n_atoms = molfile_atom_count(molfile)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=out_dir))
    try:
        _run_molfile_to_params(script, molfile.resolve(), name, work)
        produced = sorted(p for p in work.iterdir() if p.is_file())
        if work / f"{name}.params" not in produced or (work / f"{name}.params").stat().st_size == 0:
            raise RuntimeError(f"{name}: molfile_to_params.py succeeded but wrote no {name}.params "
                               f"(it wrote: {[p.name for p in produced] or 'nothing'})")
        check_params(work / f"{name}.params", name, n_atoms)
        for p in produced:
            os.replace(p, out_dir / p.name)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out_dir / f"{name}.params"
