"""Stage 06: the biological assembly everything downstream scores against.

Output: ``prepared.pdb`` and ``prepared_meta.json``.

The stage fetches ``structure.pdb_id`` from RCSB (the biological-assembly file, kept under
``rcsb/`` so a later run with different back-mutations does not need the network), cleans it to
protein-only single-conformer chains named ``A``, ``B``, ... (see :mod:`bmcpore.structure` for why
that is not a trivial step), verifies the chains against the config, and only then applies
``structure.back_mutations``. Verification comes first: a structure whose chains disagree with
``symmetry.equivalent_chains`` or ``structure.n_chains`` raises
:class:`bmcpore.structure.ChainMismatch` before a pose is loaded, before anything is mutated and
before any existing output is touched.

**The one limitation worth knowing before pointing this at your own shell protein.** The
verification is strict about the equivalent chains being whole *copies*: equal residue counts, and
every configured position exactly one residue in every chain. A structure with a loop ordered in
five subunits and disordered in the sixth -- ordinary in a BMC shell structure, and neither 3NGK nor
5D6V -- is therefore **refused, not scanned**. That is deliberate: every score downstream is the
assembly's, computed by mutating all six equivalent chains in one packing run, so an asymmetric
assembly scored as though symmetric is a plausible-looking number that means nothing. The refusal
names the per-chain counts and happens before any pose is loaded. See
:func:`bmcpore.structure.verify_chain_content` for what to do about it; there is no config key to
switch it off, on purpose.

PyRosetta is needed only when there are back-mutations (PduJ's 5D6V is the K25A crystal). With none,
as for PduA, the output is the cleaned file and no licence is involved.

The measured outcome (chains found, residues and atoms kept, what was dropped, which reversions were
applied) goes to the sidecar and to ``StageResult.meta``; the parameters are in the manifest, which
is written last.

Run order note: this stage reaches RCSB, so a ``bmcpore run all`` needs the network here, exactly
as stage 01 needs UniProt. ``--dry-run`` does not.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from bmcpore.config import RegimeConfig, StageResult
from bmcpore.io import is_current, write_manifest
from bmcpore.rosetta.protocol import ScoreProtocol
from bmcpore.stages.common import StageIO, invalidate, write_json
from bmcpore.structure import (
    CleanReport,
    apply_back_mutations,
    chain_residues,
    clean_assembly,
    fetch_pdb,
    verify_chain_content,
    verify_chains,
)

STAGE = "06_prepare_structure"
OUTPUT = "prepared.pdb"
META = "prepared_meta.json"
RAW_DIR = "rcsb"


def _params(cfg: RegimeConfig) -> dict:
    s = cfg.structure
    params = {
        "pdb_id": s.pdb_id,
        "n_chains": s.n_chains,
        "equivalent_chains": list(cfg.symmetry.equivalent_chains),
        "back_mutations": [[m.position, m.from_aa, m.to_aa] for m in s.back_mutations],
        "required_positions": _required_positions(cfg),
    }
    if s.back_mutations:
        # The protocol changes the mutated coordinates, so it is a parameter only when there is a
        # mutation to apply; PduA's output does not depend on it and must not go stale with it.
        p = ScoreProtocol.from_config(cfg)
        params["protocol"] = {k: getattr(p, k) for k in p.__dataclass_fields__}
    return params


def _required_positions(cfg: RegimeConfig) -> list[int]:
    """Every position the config will address in this structure, so a chain missing one is refused here."""
    s = cfg.structure
    return sorted({*cfg.pore_positions, *cfg.docking.pore_constraint_residues, *(m.position for m in s.back_mutations)})


def _raw_path(cfg: RegimeConfig, io: StageIO) -> Path:
    return io.out_dir / RAW_DIR / f"{cfg.structure.pdb_id.upper()}.pdb1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stale_reason(out: Path, meta_path: Path, raw: Path, params: dict) -> tuple[str | None, dict | None]:
    """``(None, sidecar)`` if the existing outputs are current and consistent, else ``(reason, None)``.

    The manifest hashes the raw download, the parameters and both outputs. The chains the sidecar
    reports are also re-read from ``prepared.pdb``, so a sidecar and a structure that disagree are
    rebuilt rather than trusted. Any problem means "not current", never an exception.
    """
    try:
        side = json.loads(meta_path.read_text(encoding="utf-8"))
        digest = _sha256(meta_path)
    except (OSError, ValueError):
        return "output missing or sidecar missing or unreadable", None
    if not isinstance(side, dict):
        return "sidecar is not a JSON object", None
    if not is_current(out, [raw], {**params, "sidecar_sha256": digest}, {}, outputs=[out, meta_path]):
        return "output missing or download, parameters or sidecar changed", None
    try:
        actual = {c: len(v) for c, v in chain_residues(out).items()}
    except (OSError, ValueError):
        return "prepared.pdb is unreadable", None
    if side.get("n_residues_per_chain") != actual:
        return "sidecar and prepared.pdb disagree", None
    return None, side


def _load_pose(path: Path, protocol: ScoreProtocol):
    """Start PyRosetta with ``protocol`` and read ``path``. The only place this stage needs a licence."""
    from bmcpore.rosetta.session import init_session  # noqa: PLC0415

    init_session(protocol)
    import pyrosetta  # noqa: PLC0415 - lazy: licensed, and absent on a machine with no back-mutations

    return pyrosetta.pose_from_file(str(path))


def _dump_pose(pose, path: Path) -> None:
    pose.dump_pdb(str(path))


def run(cfg: RegimeConfig, io: StageIO) -> StageResult:
    """Prepare the assembly; no-op when current. See ``bmcpore.stages`` for ``io``."""
    out, meta_path = io.out_dir / OUTPUT, io.out_dir / META
    raw = _raw_path(cfg, io)
    params = _params(cfg)

    reason = "forced" if io.force else None
    if reason is None:
        reason, side = _stale_reason(out, meta_path, raw, params)
        if reason is None:
            return StageResult(STAGE, [out, meta_path], skipped=True,
                               meta={**side, "dry_run": io.dry_run, "would_run": False})
    if io.dry_run:
        return StageResult(STAGE, [], skipped=False,
                           meta={"dry_run": True, "would_run": True, "rerun_reason": reason,
                                 "would_write": [str(out), str(meta_path)]})

    io.out_dir.mkdir(parents=True, exist_ok=True)
    if io.force or not raw.exists():
        fetch_pdb(cfg.structure.pdb_id, raw.parent)

    staged = out.with_name(out.name + ".tmp")
    try:
        report = clean_assembly(raw, staged)
        # Verify before anything mutates, and before any existing output is replaced.
        residues = chain_residues(staged)
        found = list(residues)
        verify_chains(found, cfg.symmetry.equivalent_chains, cfg.structure.n_chains)
        verify_chain_content(residues, cfg.symmetry.equivalent_chains, _required_positions(cfg))

        applied = []
        if cfg.structure.back_mutations:
            protocol = ScoreProtocol.from_config(cfg)
            pose = _load_pose(staged, protocol)
            apply_back_mutations(pose, cfg.structure.back_mutations, cfg.symmetry.equivalent_chains, protocol)
            _dump_pose(pose, staged)
            after = chain_residues(staged)
            numbering = lambda r: {c: [(n, i) for n, i, _ in v] for c, v in r.items()}  # noqa: E731
            if numbering(after) != numbering(residues):
                raise RuntimeError(f"{STAGE}: writing the back-mutated pose changed the chains or their residue "
                                   f"numbering; refusing to commit it")
            applied = [{"position": m.position, "from": m.from_aa, "to": m.to_aa,
                        "chains": list(cfg.symmetry.equivalent_chains)}
                       for m in cfg.structure.back_mutations]

        sidecar = _sidecar(cfg, report, {c: len(v) for c, v in residues.items()}, applied)
        invalidate(out)
        os.replace(staged, out)
        write_json(meta_path, sidecar)
        write_manifest(out, [raw], {**params, "sidecar_sha256": _sha256(meta_path)}, {}, outputs=[out, meta_path])
    finally:
        staged.unlink(missing_ok=True)
    return StageResult(STAGE, [out, meta_path], skipped=False,
                       meta={**sidecar, "dry_run": False, "would_run": True, "rerun_reason": reason})


def _sidecar(cfg: RegimeConfig, report: CleanReport, per_chain: dict[str, int], applied: list[dict]) -> dict:
    return {
        "stage": STAGE,
        "pdb_id": cfg.structure.pdb_id,
        "chains": list(per_chain),
        # The identifiers the deposited file used, positionally aligned with `chains`: without this
        # nothing in the output says which deposited chain became which. The README sells provenance
        # -- every output carries a manifest of the hashes it came from -- and a user tracing a
        # residue back to the PDB entry needs the chain letter that entry used. On 3NGK's assembly
        # file this is six copies of `A`, measured, not the `F, E, D, C, B, A` the parked finding
        # assumed; the loss is real for any file whose models carry distinct identifiers.
        "author_chain_ids": list(report.author_chain_ids),
        "n_residues_per_chain": per_chain,
        "n_models": report.n_models,
        "n_residues": report.n_residues,
        "n_atoms_cleaned": report.n_atoms,
        "dropped_het_residues": report.dropped_het_residues,
        "n_alt_conformer_atoms_dropped": report.n_alt_conformer_atoms_dropped,
        "back_mutations_applied": applied,
    }
