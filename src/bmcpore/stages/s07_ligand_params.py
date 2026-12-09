"""Stage 07: the three metabolites as Rosetta ``.params`` residue definitions.

Output: ``ligands/params_index.json``, plus ``ligands/<NAME>.params`` and its conformer files.

For each ``ligands`` entry the stage fetches the PubChem **3D** record for the CID (kept under
``ligands/sdf/`` so a rerun does not need the network), cuts it to a molfile and runs the user's own
Rosetta ``molfile_to_params.py`` on it (see :mod:`bmcpore.ligands`). The params files are Rosetta
material and are gitignored. The index is the record of what was done: per ligand its CID, the
SHA-256 of the SDF it came from and of the params it produced, and the atom count read from the
molfile, never the params body.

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


def _params(cfg: RegimeConfig) -> dict:
    return {"ligands": [[lig.name, lig.cid] for lig in cfg.ligands]}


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
    params = _params(cfg)
    names = [lig.name for lig in cfg.ligands]
    if len(set(names)) != len(names):
        raise ValueError(f"{STAGE}: ligand names must be unique, got {names}")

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

    # Fail on a missing Rosetta release before any network request. RosettaUnavailable already says
    # what to download, where to set ROSETTA and where to get a licence, so it is not rewrapped.
    script = find_molfile_to_params()

    ligdir = io.out_dir / "ligands"
    ligdir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging.", dir=ligdir))
    try:
        index: dict[str, dict] = {}
        generated: dict[str, Path] = {}
        for lig in cfg.ligands:
            sdf = _sdf_path(io, lig.cid)
            if io.force or not sdf.exists():
                fetch_pubchem_sdf(lig.cid, sdf.parent)
            molfile = sdf_to_molfile(sdf, staging / f"{lig.name}.mol")
            generated[lig.name] = generate_params(molfile, lig.name, staging / lig.name)
            index[lig.name] = {"cid": lig.cid, "sdf_sha256": _sha256(sdf),
                               "params_sha256": _sha256(generated[lig.name]),
                               "n_atoms": molfile_atom_count(molfile),
                               "molfile_to_params_sha256": _sha256(script)}

        invalidate(out)
        for lig in cfg.ligands:
            for p in sorted(generated[lig.name].parent.iterdir()):
                os.replace(p, ligdir / p.name)
        for lig in cfg.ligands:
            # Post-write guard: what is in place is what the index is about to claim.
            if _sha256(_params_path(io, lig.name)) != index[lig.name]["params_sha256"]:
                raise RuntimeError(f"{STAGE}: {lig.name}.params changed while being moved into place")
        write_json(out, index)
        write_manifest(out, [_sdf_path(io, lig.cid) for lig in cfg.ligands], params, {},
                       outputs=[out, *(_params_path(io, n) for n in names)])
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return StageResult(STAGE, [out, *(_params_path(io, n) for n in names)], skipped=False,
                       meta={"ligands": index, "dry_run": False, "would_run": True, "rerun_reason": reason})
