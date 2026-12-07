"""Stage 02: align ``homologs.fasta`` and record how it was aligned.

Outputs: ``aligned.fasta`` and ``align_meta.json``. The sidecar always carries
``fallback_used`` (a bool). Stage 03 must copy it onto every output row via
:func:`load_align_meta`, which refuses a sidecar without it rather than
defaulting to ``False``.

Staleness and the aligner version: the manifest hashes the aligner name and
version, so installing a different build re-runs the stage. If the version
cannot be read it is recorded as ``"unknown"``, and ``"unknown"`` equals
``"unknown"`` forever, so an unknown version is never allowed to count as
current; the stage re-runs and says why in ``meta["rerun_reason"]``.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

from bmcpore.align import (
    DEFAULT_PREFERENCE,
    FALLBACK_NAME,
    UNKNOWN_VERSION,
    AlignerUnavailable,
    AlignmentError,
    align,
    aligner_version,
    detect_aligner,
    find_reference_row,
)
from bmcpore.config import RegimeConfig, StageResult
from bmcpore.fasta import read_fasta, write_fasta
from bmcpore.io import is_current, write_manifest
from bmcpore.stages.common import StageIO, invalidate
from bmcpore.stages.s01_fetch_homologs import OUTPUT as INPUT
from bmcpore.stages.s01_fetch_homologs import STAGE as INPUT_STAGE

STAGE = "02_align"
OUTPUT = "aligned.fasta"
META = "align_meta.json"

log = logging.getLogger(__name__)


def load_align_meta(path: Path) -> dict:
    """Read ``align_meta.json``; ``ValueError`` unless ``fallback_used`` is present and a bool."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("fallback_used"), bool):
        raise ValueError(f"{path}: 'fallback_used' must be present and a boolean; re-run stage {STAGE}")
    return data


def _resolve_tool(cfg: RegimeConfig) -> tuple[str, str]:
    """Name and version of the tool that would run (the fallback's name if opted in and none found)."""
    prefs = DEFAULT_PREFERENCE if cfg.alignment.aligner is None else [cfg.alignment.aligner]
    name = detect_aligner(list(prefs))
    if name is None:
        if not cfg.alignment.allow_pairwise_fallback:
            raise AlignerUnavailable(
                f"no aligner found on PATH (looked for: {', '.join(prefs)}). Install MUSCLE 5 or Clustal "
                "Omega, or set alignment.allow_pairwise_fallback: true to accept a degraded, flagged "
                "pairwise alignment."
            )
        name = FALLBACK_NAME
    return name, aligner_version(name)


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def run(cfg: RegimeConfig, io: StageIO) -> StageResult:
    """Align the stage-01 output; no-op when current. See ``bmcpore.stages`` for ``io``."""
    inp = io.out_dir / INPUT
    out, meta_path = io.out_dir / OUTPUT, io.out_dir / META
    if not inp.exists():
        if io.dry_run:
            return StageResult(STAGE, [], skipped=False, meta={
                "dry_run": True, "would_run": False, "blocked_by": f"{inp} is missing; run {INPUT_STAGE} first"})
        raise FileNotFoundError(f"{inp} not found; run stage {INPUT_STAGE} first")

    acc = cfg.protein.uniprot
    params = {
        "aligner": cfg.alignment.aligner,
        "allow_pairwise_fallback": cfg.alignment.allow_pairwise_fallback,
        "super5_above": cfg.alignment.super5_above,
        "reference": acc,
    }
    name, version = _resolve_tool(cfg)
    tools = {"aligner": name, "aligner_version": version}

    reason = "forced" if io.force else None
    if reason is None:
        fresh = is_current(out, [inp], params, tools)
        try:
            sidecar = load_align_meta(meta_path)
        except (OSError, ValueError):
            sidecar, fresh = None, False
        if fresh and version == UNKNOWN_VERSION:
            reason = "aligner version is unknown, so the existing output cannot be verified as current"
        elif not fresh:
            reason = "output missing or inputs, parameters, tool or sidecar changed"
        else:
            return StageResult(
                STAGE, [out, meta_path], skipped=True,
                meta={**sidecar, "dry_run": io.dry_run, "would_run": False},
            )

    if io.dry_run:
        return StageResult(STAGE, [], skipped=False, meta={
            "dry_run": True, "would_run": True, "rerun_reason": reason,
            "would_write": [str(out), str(meta_path)]})

    with tempfile.TemporaryDirectory(prefix="bmcpore-align-") as work:
        aligned, meta = align(
            read_fasta(inp), cfg.alignment.aligner, Path(work),
            cfg.alignment.allow_pairwise_fallback, cfg.alignment.super5_above,
        )
    row = find_reference_row(aligned, acc)
    ref_len = len(aligned[row][1].replace("-", ""))
    if ref_len != cfg.protein.length:
        raise AlignmentError(
            f"config protein.length is {cfg.protein.length} but the reference row in the alignment has {ref_len} residues"
        )
    meta = {**meta, "reference": acc, "reference_row": row}
    if meta["fallback_used"]:
        log.warning(
            "stage %s used the pairwise FALLBACK (%s); it is not a true MSA and fallback_used=True "
            "is recorded in %s", STAGE, meta.get("fallback_reason", "no reason recorded"), meta_path.name,
        )

    io.out_dir.mkdir(parents=True, exist_ok=True)
    invalidate(out)
    write_fasta(out, aligned)
    _write_json(meta_path, meta)
    write_manifest(out, [inp], params, {"aligner": meta["aligner"], "aligner_version": meta["aligner_version"]})
    return StageResult(
        STAGE, [out, meta_path], skipped=False,
        meta={**meta, "dry_run": False, "would_run": True, "rerun_reason": reason},
    )
