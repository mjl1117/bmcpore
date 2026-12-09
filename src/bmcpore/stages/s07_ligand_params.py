"""Stage 07: the three metabolites as Rosetta ``.params`` residue definitions.

Output: ``ligands/params_index.json``, plus ``ligands/<NAME>.params`` and its conformer files.

For each ``ligands`` entry the stage fetches the PubChem **3D** record for the CID (kept under
``ligands/sdf/`` so a rerun does not need the network), cuts it to a molfile and runs the user's own
Rosetta ``molfile_to_params.py`` on it (see :mod:`bmcpore.ligands`). The params files are Rosetta
material and are gitignored. The index is the record of what was done: per ligand its CID, the
SHA-256 of the SDF it came from and of the params it produced, and the atom count read from the
molfile, never the params body. That makes the index publishable in principle, but it lives under
the gitignored ``out/`` with the rest of the run's derived output and is not committed by default.

Each params file is opened and checked (see :func:`bmcpore.ligands.check_params`): its ``NAME`` must
be the requested name and its atom count the molfile's. The script's SHA-256 is part of the
manifest parameters, so a different ``molfile_to_params.py`` reruns the stage; that needs the script
found on a real run (current outputs and no Rosetta release is therefore an error, not a skip). A
dry run does not probe and judges against the hash recorded in the index.

This stage needs a Rosetta source release, not just PyRosetta: ``molfile_to_params.py`` is not
shipped with PyRosetta. Without ``$ROSETTA`` pointing at the user's own release the stage raises
:class:`~bmcpore.rosetta.session.RosettaUnavailable` with the instructions. That check runs first,
before any network request, and there is no degraded mode.

Everything is generated before anything is replaced: all the params are built in a staging
directory, so a failure on the third ligand leaves the existing outputs of the first two, and the
manifest, as they were. The manifest is written last. ``--dry-run`` neither probes for the script nor
reaches PubChem.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from bmcpore.config import RegimeConfig, StageResult
from bmcpore.io import is_current, write_manifest
from bmcpore.ligands import fetch_pubchem_sdf, generate_params, molfile_atom_count, sdf_to_molfile
from bmcpore.rosetta.session import find_molfile_to_params
from bmcpore.stages.common import StageIO, invalidate, write_json

STAGE = "07_ligand_params"
OUTPUT = "ligands/params_index.json"
SDF_DIR = "ligands/sdf"


def _params(cfg: RegimeConfig, script_sha: str | None) -> dict:
    return {"ligands": [[lig.name, lig.cid] for lig in cfg.ligands], "molfile_to_params_sha256": script_sha}


def _recorded_script_sha(io: StageIO) -> str | None:
    """The script hash the existing index records, for a dry run that must not probe for the script."""
    try:
        index = json.loads((io.out_dir / OUTPUT).read_text(encoding="utf-8"))
        return next(iter(index.values()))["molfile_to_params_sha256"]
    except (OSError, ValueError, KeyError, StopIteration, TypeError, AttributeError):
        return None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sdf_path(io: StageIO, cid: int) -> Path:
    return io.out_dir / SDF_DIR / f"CID{cid}.sdf"


def _params_path(io: StageIO, name: str) -> Path:
    return io.out_dir / "ligands" / f"{name}.params"


def _stale_reason(cfg: RegimeConfig, io: StageIO, params: dict) -> tuple[str | None, dict | None]:
    """``(None, index)`` if the existing outputs are current and consistent, else ``(reason, None)``.

    The manifest hashes the SDFs, the configured ligands, the index and every params file. The index
    is also checked against the config and the params files, so one that disagrees is rebuilt.
    """
    out = io.out_dir / OUTPUT
    try:
        index = json.loads(out.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "output missing or unreadable", None
    wanted = {lig.name: lig.cid for lig in cfg.ligands}
    if not isinstance(index, dict) or {k: v.get("cid") if isinstance(v, dict) else None
                                       for k, v in index.items()} != wanted:
        return "index does not list the configured ligands", None
    sdfs = [_sdf_path(io, lig.cid) for lig in cfg.ligands]
    outputs = [out, *(_params_path(io, lig.name) for lig in cfg.ligands)]
    if not is_current(out, sdfs, params, {}, outputs=outputs):
        return "output missing or SDF, ligands or params changed", None
    try:
        if any(index[lig.name]["params_sha256"] != _sha256(_params_path(io, lig.name)) for lig in cfg.ligands):
            return "index and params files disagree", None
    except (OSError, KeyError):
        return "index and params files disagree", None
    return None, index


def run(cfg: RegimeConfig, io: StageIO) -> StageResult:
    """Generate the params; no-op when current. See ``bmcpore.stages`` for ``io``."""
    out = io.out_dir / OUTPUT
    names = [lig.name for lig in cfg.ligands]
    if len(set(names)) != len(names):
        raise ValueError(f"{STAGE}: ligand names must be unique, got {names}")

    # A real run needs the script, both to run it and to judge currency against its hash. RosettaUnavailable
    # already says what to download, where to set ROSETTA and where to get a licence, so it is not rewrapped.
    # This is before any network request. A dry run neither probes nor raises.
    script = None if io.dry_run else find_molfile_to_params()
    script_sha = _recorded_script_sha(io) if io.dry_run else _sha256(script)
    params = _params(cfg, script_sha)

    reason = "forced" if io.force else None
    if reason is None:
        reason, index = _stale_reason(cfg, io, params)
        if reason is None:
            return StageResult(STAGE, [out, *(_params_path(io, n) for n in names)], skipped=True,
                               meta={"ligands": index, "dry_run": io.dry_run, "would_run": False})
    if io.dry_run:
        return StageResult(STAGE, [], skipped=False,
                           meta={"dry_run": True, "would_run": True, "rerun_reason": reason,
                                 "would_write": [str(out), *(str(_params_path(io, n)) for n in names)]})

    ligdir = io.out_dir / "ligands"
    ligdir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging.", dir=ligdir))
    try:
        index: dict[str, dict] = {}
        generated: dict[str, Path] = {}
        fetched: dict[int, Path] = {}
        for lig in cfg.ligands:
            sdf = _sdf_path(io, lig.cid)
            if io.force or not sdf.exists():
                # Fetched into staging and moved into place with the rest, so a later failure leaves the cached SDF as it was.
                fetched[lig.cid] = fetch_pubchem_sdf(lig.cid, staging / "sdf")
                sdf = fetched[lig.cid]
            molfile = sdf_to_molfile(sdf, staging / f"{lig.name}.mol")
            generated[lig.name] = generate_params(molfile, lig.name, staging / lig.name)
            index[lig.name] = {"cid": lig.cid, "sdf_sha256": _sha256(sdf),
                               "params_sha256": _sha256(generated[lig.name]),
                               "n_atoms": molfile_atom_count(molfile),
                               "molfile_to_params_sha256": script_sha}

        invalidate(out)
        (ligdir / "sdf").mkdir(exist_ok=True)
        for cid, path in fetched.items():
            os.replace(path, _sdf_path(io, cid))
        for lig in cfg.ligands:
            for p in sorted(generated[lig.name].parent.iterdir()):
                os.replace(p, ligdir / p.name)
        # No post-move hash guard: os.replace renames, it does not copy, so the bytes in place are
        # the bytes that were hashed in staging and the guard could not fail.
        write_json(out, index)
        write_manifest(out, [_sdf_path(io, lig.cid) for lig in cfg.ligands], params, {},
                       outputs=[out, *(_params_path(io, n) for n in names)])
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return StageResult(STAGE, [out, *(_params_path(io, n) for n in names)], skipped=False,
                       meta={"ligands": index, "dry_run": False, "would_run": True, "rerun_reason": reason})
