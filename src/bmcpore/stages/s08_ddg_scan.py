"""Stage 08: the saturation ddG scan, at two scopes, resumable, with the relaxed mutant poses cached.

Output: ``ddg_scan_<scope>.csv``, plus ``poses/<label>.pdb`` for every variant that scored.

For each position, the wild type is scored once as the baseline and every one of the 19
substitutions is scored against it, all through :func:`bmcpore.rosetta.variants.score_variant`: the
baseline and a mutant share one code path. Every chain in ``symmetry.equivalent_chains`` is mutated
together so the assembly stays symmetric.

Scopes (design 5.1). ``selected`` is ``pore_positions`` and nothing else (the five pore residues
37-41 in PduA): the positions the ddG and the docking are about. It is not the stage-04 quantile
selection, which governs stage 04's own output and no longer this scope; the name is historical.
``all`` is every *resolvable* position:
a standard reference residue (``conservation.csv``'s ``ref_standard``) that is present in every
equivalent chain of ``prepared.pdb``. The two are different artifacts. The scope is in the output's
name, in the manifest params and in the checkpoint's path, so neither invalidates the other.

Scope names. ``all`` here is every standard reference residue present in every equivalent chain (the
~88 for PduA, an ML training set). It is NOT :func:`bmcpore.scan.resolve_positions` ``"all"``, which is
pore ∪ selected, a docking tier's position set. ``selected`` here is the pore positions alone.

Columns (``COLUMNS``): ``ddg_reu`` is the assembly's ddG, the cost of **six** substitutions (one per
chain), positive meaning destabilising. ``ddg_per_chain_reu`` is that same number shared out per
chain; see :func:`_row` for why it is not the ddG of mutating a single chain. ``dg_wt_local_reu`` and
``dg_variant_reu`` are the two totals the ddG is the difference of, ``fa_rep`` is the kept mutant
trial's repulsive term, ``trial_spread`` is the max minus min over the mutant's usable (non-NaN) trials and ``n_trials`` is that usable count, not the configured one, and
``clash_dominated`` is :func:`bmcpore.rosetta.protocol.classify_clash` on the mutant. Clash-dominated
rows are reported, never dropped: they are the most destabilising substitutions and the row count is
``19 x n_positions`` with nothing removed.

NaN is "no data", and 0.0 is a measured zero. A single trial has no spread (NaN, from
``protocol.trial_spread``) and a variant whose trials all failed has no score (NaN). Both are written
as an **empty field**, never ``0``, and read back by pandas as NaN. A genuine 0.0 is written ``0.0``.

Resumability. Each variant is appended to ``ddg_scan_<scope>.checkpoint.csv`` the moment it is scored
(a :class:`bmcpore.io.RowCheckpoint`), so a killed scan resumes at the next unscored variant. The
checkpoint's sidecar records the protocol, the chains, and the hashes of ``prepared.pdb`` and
``conservation.csv`` it was scored against; a checkpoint whose sidecar differs from the current run,
or whose scored poses are missing, is discarded whole, because resuming it would put two protocols
(or two structures) in one table. ``--force`` discards it too. The checkpoint and its sidecar are
resumable *state*, not output: an interrupted scan leaves them, and no table and no manifest. They
are removed once the manifest is written.

Poses. The relaxed pose of the trial whose score was kept is written to ``poses/<label>.pdb`` (label
``<ref_aa><residue_num><mut_aa>``, e.g. ``S40A``) for stage 09 to reuse. ``out/`` and ``*.pdb`` are
both gitignored and this stage writes nowhere else. A variant that fails to score leaves no pose, and
a pose left by an earlier run is removed.

The manifest is written last. PyRosetta is imported lazily and only when there is a variant left to
score: a finished checkpoint can be assembled with no licence.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from Bio.SeqUtils import seq1

from bmcpore.config import RegimeConfig, StageResult
from bmcpore.io import RowCheckpoint, is_current, write_manifest
from bmcpore.rosetta.protocol import ScoreProtocol, VariantScore, classify_clash, trial_spread, usable_trials
from bmcpore.rosetta.variants import ddg, score_variant
from bmcpore.scan import enumerate_variants, resolve_positions
from bmcpore.stages.common import StageIO, invalidate
from bmcpore.stages.s03_conservation import OUTPUT as CONSERVATION
from bmcpore.stages.s03_conservation import STAGE as CONSERVATION_STAGE
from bmcpore.stages.s06_prepare_structure import OUTPUT as PREPARED
from bmcpore.stages.s06_prepare_structure import STAGE as PREPARED_STAGE
from bmcpore.structure import chain_residues

STAGE = "08_ddg_scan"
# Not ``OUTPUT``: stage 04 imports stage 03's ``OUTPUT`` as a filename, and a format string under that
# name would be mistaken for a path. ``output_for`` is the one place the name is built.
OUTPUT_TEMPLATE = "ddg_scan_{scope}.csv"
SCOPES = ("selected", "all")
POSE_DIR = "poses"

COLUMNS = [
    "residue_num", "ref_aa", "mut_aa", "ddg_reu", "ddg_per_chain_reu", "dg_wt_local_reu",
    "dg_variant_reu", "fa_rep", "trial_spread", "clash_dominated", "n_trials", "scope",
]
_FLOAT_COLUMNS = ["ddg_reu", "ddg_per_chain_reu", "dg_wt_local_reu", "dg_variant_reu", "fa_rep", "trial_spread"]
_KEY = ("residue_num", "mut_aa")


def output_for(scope: str) -> str:
    """The table's file name for ``scope``; refuses a scope this stage does not have."""
    if scope not in SCOPES:
        raise ValueError(f"{STAGE}: scope must be one of {list(SCOPES)}, got {scope!r}")
    return OUTPUT_TEMPLATE.format(scope=scope)


def pose_label(ref_aa: str, residue_num: int, mut_aa: str) -> str:
    """``S40A``: the name a cached pose is stored under, and stage 09 looks it up by."""
    return f"{ref_aa}{residue_num}{mut_aa}"


def _pose_path(io: StageIO, label: str) -> Path:
    return io.out_dir / POSE_DIR / f"{label}.pdb"


def _checkpoint_path(io: StageIO, scope: str) -> Path:
    return io.out_dir / f"ddg_scan_{scope}.checkpoint.csv"


def _sidecar_path(io: StageIO, scope: str) -> Path:
    return io.out_dir / f"ddg_scan_{scope}.checkpoint.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _protocol_dict(protocol: ScoreProtocol) -> dict:
    return {k: getattr(protocol, k) for k in protocol.__dataclass_fields__}


# ── how a number becomes a CSV field ──────────────────────────────────────────────────────────────

def _cell(x: float) -> str:
    """A float as a CSV field: NaN is the **empty string**, anything else its shortest exact repr.

    The checkpoint's ``csv`` module would write NaN as ``nan`` and a pandas round trip would then
    depend on its default NA list. Writing the empty field here makes "no data" look the same in the
    checkpoint and in the final table, and keeps it visibly different from a measured ``0.0``.
    ``repr`` writes the shortest string that Python's own ``float()`` reads back exactly, but
    pandas' default C parser is not correctly rounded and can read a value a few ulps off (about
    5.6e-17 for ``-1.25/6``). That is immaterial for REU; it means the table is not a bit-exact
    carrier for a float read back through ``pd.read_csv``.
    """
    return "" if math.isnan(x) else repr(float(x))


def _row(position: int, ref_aa: str, mut_aa: str, baseline: VariantScore, mutant: VariantScore,
         n_chains: int, protocol: ScoreProtocol, scope: str) -> dict:
    """One table row, every field a string, from a baseline and a scored mutant. Pure.

    ``ddg_reu`` is the ddG of the **assembly**: all ``n_chains`` equivalent chains carry the
    substitution at once, so it is the cost of ``n_chains`` substitutions, not one.

    ``ddg_per_chain_reu`` is that symmetric cost shared out per chain, ``ddg_reu / n_chains``, where
    ``n_chains`` is the number of chains actually mutated (``len(symmetry.equivalent_chains)``). It is
    **not** the ddG of mutating a single chain. That is a different quantity, and nobody measured it:
    a lone substitution in one chain of a hexamer sits in a different environment than six of them
    do, with five neighbours that still carry the wild type. Read it as "the average share of the
    symmetric cost", for putting positions on a per-substitution scale, and no further.

    NaN passes straight through ``ddg`` and the division and out as an empty field; nothing here turns
    a missing score into 0.0.
    """
    dd = ddg(baseline, mutant)
    return {
        "residue_num": position,
        "ref_aa": ref_aa,
        "mut_aa": mut_aa,
        "ddg_reu": _cell(dd),
        "ddg_per_chain_reu": _cell(dd / n_chains),
        "dg_wt_local_reu": _cell(baseline.total),
        "dg_variant_reu": _cell(mutant.total),
        "fa_rep": _cell(mutant.fa_rep),
        "trial_spread": _cell(trial_spread(mutant.trials)),
        "clash_dominated": str(classify_clash(mutant, protocol.clash_fa_rep_fraction)),
        "n_trials": len(usable_trials(mutant.trials)),
        "scope": scope,
    }


# ── which positions, and what is already known about them ─────────────────────────────────────────

def _inputs(io: StageIO, scope: str) -> list[Path]:
    return [io.out_dir / PREPARED, io.out_dir / CONSERVATION]


def _missing(io: StageIO, scope: str) -> list[tuple[Path, str]]:
    stage = {PREPARED: PREPARED_STAGE, CONSERVATION: CONSERVATION_STAGE}
    return [(p, stage[p.name]) for p in _inputs(io, scope) if not p.exists()]


def _resolvable(prepared: Path, chains: list[str]) -> dict[int, str]:
    """``{position: one-letter wild type}`` for every number that is one residue with a blank insertion
    code in **every** one of ``chains``. Chains that carry different residues at a number raise."""
    per_chain = chain_residues(prepared)
    absent = [c for c in chains if c not in per_chain]
    if absent:
        raise ValueError(f"{STAGE}: {prepared} has no chain(s) {', '.join(absent)} of symmetry.equivalent_chains")
    maps = []
    for c in chains:
        seen: dict[int, list[str]] = {}
        for num, icode, name in per_chain[c]:
            if not icode:
                seen.setdefault(num, []).append(seq1(name))
        maps.append({n: v[0] for n, v in seen.items() if len(v) == 1})
    disagree = sorted(n for n in maps[0] if any(n in m and m[n] != maps[0][n] for m in maps[1:]))
    if disagree:
        raise ValueError(f"{STAGE}: the equivalent chains of {prepared} carry different residues at position(s) "
                         f"{disagree}; the assembly is not symmetric and one baseline cannot stand for it")
    return {n: aa for n, aa in maps[0].items() if all(n in m for m in maps[1:])}


def _positions(cfg: RegimeConfig, io: StageIO, scope: str) -> tuple[list[int], dict[int, str]]:
    """The positions to scan, ascending, and their wild-type residues.

    The wild type comes from the reference (``conservation.csv``) and is checked against the residue
    actually in ``prepared.pdb``: a baseline is "this residue repacked as itself", so scoring a
    reference residue the structure does not carry would quietly be a mutation, not a baseline.
    ``selected`` raises for a position it cannot resolve (it was asked for by name); ``all`` is by
    definition the resolvable ones.
    """
    chains = list(cfg.symmetry.equivalent_chains)
    in_structure = _resolvable(io.out_dir / PREPARED, chains)
    cons = pd.read_csv(io.out_dir / CONSERVATION, index_col="residue_num")
    for col in ("ref_aa", "ref_standard"):
        if col not in cons.columns:
            raise ValueError(f"{io.out_dir / CONSERVATION}: column {col!r} is missing; re-run stage {CONSERVATION_STAGE}")
    reference = {int(n): str(r["ref_aa"]) for n, r in cons.iterrows() if bool(r["ref_standard"])}

    if scope == "selected":
        wanted = resolve_positions("pore", cfg.pore_positions, [])
        if not wanted:
            raise ValueError(f"{STAGE}: pore_positions is empty, so the selected scope has nothing to scan")
        unresolved = [p for p in wanted if p not in reference or p not in in_structure]
        if unresolved:
            raise ValueError(f"{STAGE}: position(s) {unresolved} are to be scanned but are not a standard reference "
                             f"residue present in every chain of {PREPARED}")
        positions = wanted
    else:
        positions = sorted(p for p in reference if p in in_structure)
        if not positions:
            raise ValueError(f"{STAGE}: no position is both a standard reference residue and present in every chain")
    wrong = {p: (reference[p], in_structure[p]) for p in positions if reference[p] != in_structure[p]}
    if wrong:
        detail = ", ".join(f"{p}: reference {r} but {PREPARED} has {s}" for p, (r, s) in sorted(wrong.items()))
        raise ValueError(f"{STAGE}: the structure disagrees with the reference wild type ({detail}); a baseline "
                         f"would not be the wild type")
    return positions, {p: reference[p] for p in positions}


def _params(cfg: RegimeConfig, scope: str, positions: list[int]) -> dict:
    return {"scope": scope, "protocol": _protocol_dict(ScoreProtocol.from_config(cfg)),
            "equivalent_chains": list(cfg.symmetry.equivalent_chains), "positions": positions}


# ── currency ──────────────────────────────────────────────────────────────────────────────────────

def _scored_poses(io: StageIO, table: Path) -> list[Path]:
    """The pose files the table at ``table`` vouches for: one per row whose variant scored."""
    df = pd.read_csv(table)
    done = df[df["dg_variant_reu"].notna()]
    return [_pose_path(io, pose_label(r.ref_aa, int(r.residue_num), r.mut_aa)) for r in done.itertuples()]


def _stale_reason(io: StageIO, scope: str, params: dict) -> str | None:
    """``None`` when the table, every cached pose and the manifest agree, else why not."""
    out = io.out_dir / output_for(scope)
    if not out.exists():
        return "output missing"
    try:
        poses = _scored_poses(io, out)
    except (OSError, ValueError, KeyError, AttributeError):
        return "table unreadable"
    # No row-count check: the table is one of `outputs`, so a truncated or padded table fails its hash,
    # and a changed plan changes `params["positions"]`; either way `is_current` already says so.
    if not is_current(out, _inputs(io, scope), params, {}, outputs=[out, *poses]):
        return "output, a pose, an input or the parameters changed"
    return None


# ── the checkpoint ────────────────────────────────────────────────────────────────────────────────

def _discard(io: StageIO, scope: str) -> None:
    _checkpoint_path(io, scope).unlink(missing_ok=True)
    _sidecar_path(io, scope).unlink(missing_ok=True)


def _open_checkpoint(cfg: RegimeConfig, io: StageIO, scope: str, protocol: ScoreProtocol) -> RowCheckpoint:
    """The scope's checkpoint, with any checkpoint that cannot be resumed already thrown away.

    Resumable only when its sidecar equals what this run would write (protocol, chains, scope and the
    hashes of the structure and the reference) and every pose a scored row points at is still there.
    Anything else is discarded whole: a partial reuse would put two protocols in one table.
    """
    expected = {"scope": scope, "protocol": _protocol_dict(protocol),
                "equivalent_chains": list(cfg.symmetry.equivalent_chains),
                "inputs": {p.name: _sha256(p) for p in (io.out_dir / PREPARED, io.out_dir / CONSERVATION)}}
    expected = json.loads(json.dumps(expected))
    ckpt, side = _checkpoint_path(io, scope), _sidecar_path(io, scope)
    cp = RowCheckpoint(ckpt, _KEY, COLUMNS)
    if io.force:
        _discard(io, scope)
    elif ckpt.exists():
        try:
            same = json.loads(side.read_text(encoding="utf-8")) == expected
            poses_kept = all(_pose_path(io, pose_label(r["ref_aa"], int(r["residue_num"]), r["mut_aa"])).exists()
                             for r in cp.rows() if r["dg_variant_reu"] != "")
        except (OSError, ValueError):
            same = poses_kept = False
        if not (same and poses_kept):
            _discard(io, scope)
    io.out_dir.mkdir(parents=True, exist_ok=True)
    if not ckpt.exists():
        side.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return RowCheckpoint(ckpt, _KEY, COLUMNS)


# ── the thin PyRosetta layer ──────────────────────────────────────────────────────────────────────

def _load_pose(path: Path, protocol: ScoreProtocol):
    """Start PyRosetta with ``protocol`` and read ``path``. Only reached when a variant is left to score."""
    from bmcpore.rosetta.session import init_session  # noqa: PLC0415

    init_session(protocol)
    import pyrosetta  # noqa: PLC0415 - lazy: licensed, and absent on a machine with no licence

    return pyrosetta.pose_from_file(str(path))


def _dump_pose(pose, path: Path) -> None:
    pose.dump_pdb(str(path))


def _store_pose(io: StageIO, label: str, pose, dump: Callable) -> None:
    """Write ``pose`` as ``poses/<label>.pdb``, via a sibling temp file so a kill leaves no half pose."""
    final = _pose_path(io, label)
    final.parent.mkdir(parents=True, exist_ok=True)
    part = final.with_name(final.name + ".part")
    try:
        dump(pose, part)
        os.replace(part, final)
    finally:
        part.unlink(missing_ok=True)


def _write_table(path: Path, rows: list[dict]) -> None:
    """The table, atomically. The strings the checkpoint holds are written as they are, so an empty
    field stays empty."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def run(cfg: RegimeConfig, io: StageIO, scope: str | None = None, *, scorer: Callable = score_variant,
        load_pose: Callable = _load_pose, dump_pose: Callable = _dump_pose) -> StageResult:
    """Scan ``scope``; no-op when current. See ``bmcpore.stages`` for ``io``.

    ``scope`` defaults to ``io.scope`` (the CLI's ``--scope``, itself ``selected`` by default), so the
    registry entry -- which is called as ``run(cfg, io)`` -- scans whatever the command line asked
    for. Passing it explicitly still wins, which is how the tests drive both scopes.

    ``scorer``, ``load_pose`` and ``dump_pose`` are the PyRosetta seams: production passes nothing and
    gets the real ones, and the stage logic is tested through fakes. ``scorer`` is called exactly as
    :func:`bmcpore.rosetta.variants.score_variant` is.
    """
    scope = io.scope if scope is None else scope
    name = output_for(scope)
    out = io.out_dir / name
    missing = _missing(io, scope)
    if missing:
        text = "; ".join(f"{p} is missing; run {s} first" for p, s in missing)
        if io.dry_run:
            return StageResult(STAGE, [], skipped=False, meta={"dry_run": True, "would_run": False, "blocked_by": text})
        raise FileNotFoundError(f"{STAGE}: {text}")

    try:
        positions, ref_aa = _positions(cfg, io, scope)
    except ValueError as exc:
        # A dry run's job is to say why a real run could not proceed, so a structure/reference
        # disagreement is reported as blocking, never ignored and never a traceback. A real run raises.
        if io.dry_run:
            return StageResult(STAGE, [], skipped=False, meta={"dry_run": True, "would_run": False, "blocked_by": str(exc)})
        raise
    plan = enumerate_variants(positions, ref_aa)
    params = _params(cfg, scope, positions)
    chains = list(cfg.symmetry.equivalent_chains)
    protocol = ScoreProtocol.from_config(cfg)

    reason = "forced" if io.force else _stale_reason(io, scope, params)
    if reason is None:
        return StageResult(STAGE, [out], skipped=True,
                           meta={"scope": scope, "n_positions": len(positions), "n_variants": len(plan),
                                 "dry_run": io.dry_run, "would_run": False})
    if io.dry_run:
        return StageResult(STAGE, [], skipped=False,
                           meta={"dry_run": True, "would_run": True, "rerun_reason": reason, "scope": scope,
                                 "would_write": [str(out)]})

    cp = _open_checkpoint(cfg, io, scope, protocol)
    # From here the old table and manifest would describe poses that are about to be replaced.
    invalidate(out)
    out.unlink(missing_ok=True)

    done = cp.done_keys()
    prepared = io.out_dir / PREPARED
    pose = None
    for position in positions:
        todo = [v for v in plan if v.residue_num == position and (position, v.mut_aa) not in done]
        if not todo:
            continue
        if pose is None:
            pose = load_pose(prepared, protocol)
        baseline = scorer(pose, position, ref_aa[position], chains, protocol)
        for v in todo:
            kept: list = []
            mutant = scorer(pose, position, v.mut_aa, chains, protocol, on_best=kept.append)
            label = pose_label(v.ref_aa, position, v.mut_aa)
            if kept:
                _store_pose(io, label, kept[0], dump_pose)
            else:
                _pose_path(io, label).unlink(missing_ok=True)  # no score, no pose; never a stale one
            cp.append(_row(position, v.ref_aa, v.mut_aa, baseline, mutant, len(chains), protocol, scope))

    by_key = {(int(r["residue_num"]), r["mut_aa"]): r for r in cp.rows()}
    try:
        rows = [by_key[(v.residue_num, v.mut_aa)] for v in plan]
    except KeyError as exc:
        raise RuntimeError(f"{STAGE}: the scan finished without a result for variant {exc.args[0]}") from exc
    _write_table(out, rows)

    poses = _scored_poses(io, out)
    absent = [p for p in poses if not p.exists()]
    if absent or len(pd.read_csv(out)) != len(plan):
        out.unlink(missing_ok=True)
        raise RuntimeError(f"{STAGE}: the table does not match the plan or lacks poses ({[str(p) for p in absent[:3]]})")
    write_manifest(out, _inputs(io, scope), params, {}, outputs=[out, *poses])
    _discard(io, scope)
    return StageResult(STAGE, [out], skipped=False,
                       meta={"scope": scope, "n_positions": len(positions), "n_variants": len(plan),
                             "n_poses": len(poses), "dry_run": False, "would_run": True, "rerun_reason": reason})
