"""Stage 03: per-residue conservation table from the stage-02 alignment.

Output: ``conservation.csv``, one row per reference residue (``residue_num`` is 1-based), with
every column of :func:`bmcpore.conservation.conservation_table` plus three provenance columns that
are the same on every row of a run and exist so a degraded result can never be read as a clean one:

``aligner``        the tool that produced the alignment (from ``align_meta.json``).
``fallback_used``  ``True`` if that alignment was the pairwise pseudo-MSA fallback, not a real MSA.
                   Copied from the sidecar via :func:`load_align_meta`, which refuses a missing or
                   non-bool value rather than defaulting to ``False``.
``low_n``          ``True`` on a row whose column holds fewer than ``conservation.min_sequences``
                   standard residues. Per column, not per file: a column that is mostly gaps is
                   thin even in a deep alignment. Never a refusal; stage 04 (target selection) carries it forward.

Unobserved positions keep ``NaN`` scores (an empty CSV cell), never ``0.0``; see
:func:`bmcpore.conservation.conservation_table`.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from bmcpore.config import RegimeConfig, StageResult
from bmcpore.conservation import conservation_table
from bmcpore.fasta import read_fasta
from bmcpore.io import is_current, write_manifest
from bmcpore.stages.common import StageIO, invalidate, write_csv
from bmcpore.stages.s02_align import META as ALIGN_META
from bmcpore.stages.s02_align import OUTPUT as ALIGNMENT
from bmcpore.stages.s02_align import STAGE as ALIGN_STAGE
from bmcpore.stages.s02_align import load_align_meta

STAGE = "03_conservation"
OUTPUT = "conservation.csv"

log = logging.getLogger(__name__)


def _read_meta(path: Path) -> dict:
    """The validated sidecar: ``fallback_used`` a bool (via ``load_align_meta``) and an aligner name."""
    meta = load_align_meta(path)
    if not isinstance(meta.get("aligner"), str) or not meta["aligner"]:
        raise ValueError(f"{path}: 'aligner' must be a non-empty string; re-run stage {ALIGN_STAGE}")
    return meta


def _warn_degraded(meta: dict, n_rows: int, n_low: int, min_seqs: int, n_seq: int | None) -> None:
    """Warn about a degraded table. A property of the table's state, so it fires on a no-op too."""
    if meta["fallback_used"]:
        log.warning(
            "stage %s: this table was computed from the pairwise FALLBACK alignment (%s), which is "
            "not a true MSA; on the committed PduA set it halves the apparent pore/non-pore "
            "mutability ratio. fallback_used=True is stamped on every row.",
            STAGE, meta.get("fallback_reason", "no reason recorded"),
        )
    if n_low:
        what = (f"the alignment has only {n_seq} sequences, below" if n_seq is not None and n_seq < min_seqs
                else "some columns hold fewer standard residues than")
        log.warning(
            "stage %s: %s conservation.min_sequences=%d; %d of %d rows are marked low_n and the "
            "scores are statistically weak", STAGE, what, min_seqs, n_low, n_rows,
        )


def _stored_low_n(out: Path) -> tuple[int, int]:
    """``(low_n rows, rows)`` of an existing table; ``(0, 0)`` if it cannot be read.

    ``(0, 0)`` skips the ``n_low`` warning below, so an unreadable table would make a degradation
    *warning* go silent, and silence reads as "clean". It therefore says the state is unknown
    instead, in the same style stage 05 (coevolution) uses for an uncomputed depth state. Narrow in practice:
    ``is_current`` has already vouched for this file, and the ``fallback_used`` warning above is
    driven by the sidecar rather than by the CSV, so the headline degradation still fires.
    """
    try:
        col = pd.read_csv(out, usecols=["low_n"])["low_n"]
        return int(col.astype(bool).sum()), len(col)
    except (OSError, ValueError, KeyError) as exc:
        log.warning(
            "stage %s: the low_n state could not be read from %s (%s), so no low_n statement can "
            "be made; its absence here does not mean the alignment is deep enough.",
            STAGE, out.name, exc,
        )
        return 0, 0


def _missing(aln: Path, meta_path: Path) -> str | None:
    for p in (aln, meta_path):
        if not p.exists():
            return f"{p} is missing; run {ALIGN_STAGE} first"
    return None


def _dry_run(io: StageIO, aln: Path, meta_path: Path, out: Path, params: dict) -> StageResult:
    """Answer "what would run?": no table is computed, nothing is written, nothing raises."""
    problem = _missing(aln, meta_path)
    if problem is None:
        try:
            meta = _read_meta(meta_path)
        except (OSError, ValueError) as exc:
            problem, meta = str(exc), None
    if problem is not None:
        return StageResult(STAGE, [], skipped=False,
                           meta={"dry_run": True, "would_run": False, "blocked_by": problem})
    if not io.force and is_current(out, [aln, meta_path], params, {}):
        _warn_degraded(meta, *reversed(_stored_low_n(out)), params["min_sequences"], None)
        return StageResult(STAGE, [out], skipped=True,
                           meta={"dry_run": True, "would_run": False,
                                 "aligner": meta["aligner"], "fallback_used": meta["fallback_used"]})
    reason = "forced" if io.force else "output missing or inputs or parameters changed"
    return StageResult(STAGE, [], skipped=False,
                       meta={"dry_run": True, "would_run": True, "rerun_reason": reason,
                             "would_write": [str(out)]})


def run(cfg: RegimeConfig, io: StageIO) -> StageResult:
    """Compute the conservation table; no-op when current. See ``bmcpore.stages`` for ``io``."""
    aln, meta_path = io.out_dir / ALIGNMENT, io.out_dir / ALIGN_META
    out = io.out_dir / OUTPUT
    acc, min_seqs = cfg.protein.uniprot, cfg.conservation.min_sequences
    params = {"reference": acc, "min_sequences": min_seqs}
    if io.dry_run:
        return _dry_run(io, aln, meta_path, out, params)
    problem = _missing(aln, meta_path)
    if problem is not None:
        raise FileNotFoundError(f"{STAGE}: {problem}")
    meta = _read_meta(meta_path)

    reason = "forced" if io.force else None
    if reason is None:
        if is_current(out, [aln, meta_path], params, {}):
            _warn_degraded(meta, *reversed(_stored_low_n(out)), min_seqs, None)
            return StageResult(STAGE, [out], skipped=True,
                               meta={"aligner": meta["aligner"], "fallback_used": meta["fallback_used"],
                                     "dry_run": False, "would_run": False})
        reason = "output missing or inputs or parameters changed"

    records = read_fasta(aln)
    df = conservation_table(records, acc)
    df["aligner"] = meta["aligner"]
    df["fallback_used"] = meta["fallback_used"]
    df["low_n"] = df["n_sequences"] < min_seqs
    n_low = int(df["low_n"].sum())

    _warn_degraded(meta, len(df), n_low, min_seqs, len(records))

    io.out_dir.mkdir(parents=True, exist_ok=True)
    invalidate(out)
    write_csv(out, df)
    write_manifest(out, [aln, meta_path], params, {})
    return StageResult(
        STAGE, [out], skipped=False,
        meta={"aligner": meta["aligner"], "fallback_used": meta["fallback_used"],
              "n_sequences": len(records), "n_rows": len(df), "low_n_rows": n_low,
              "min_sequences": min_seqs, "dry_run": False, "would_run": True, "rerun_reason": reason},
    )
