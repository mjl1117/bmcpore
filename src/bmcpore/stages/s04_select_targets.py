"""Stage 04: choose which positions get a saturation scan, by rank.

Outputs: ``ssm_targets.csv`` and ``ssm_targets_meta.json``.

There is no absolute mutability threshold here, by design (see :mod:`bmcpore.targets`): the
removed ``0.20`` cut was calibrated on a pseudo-MSA and admitted 97.9% of positions there against
45.7% on a real alignment. Selection takes the top ``1 - targets.quantile`` fraction of eligible
positions by mutability rank, which fixes how many positions are scanned: a compute-budget
decision, not a measurement.

``ssm_targets.csv`` columns: ``residue_num, ref_aa, mutability, conservation, n_aa_types,
gap_fraction, rosetta_label, selection_method`` and the provenance columns ``aligner,
fallback_used, low_n`` copied from ``conservation.csv`` row by row. ``rosetta_label`` is the
reference residue and its number (``S40``). The CSV is read strictly: a missing column or a
non-boolean flag is an error, never a default.

The measured selection outcome (``n_admitted``, ``n_total``, ``admitted_fraction``) goes to the
sidecar and to ``StageResult.meta``; the selection parameters are in the manifest, which is written
last. A vacuous or empty selection raises :class:`bmcpore.targets.VacuousFilterError` before
anything is written.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from bmcpore.config import RegimeConfig, StageResult
from bmcpore.io import is_current, write_manifest
from bmcpore.stages.common import StageIO, invalidate, write_csv, write_json
from bmcpore.stages.s03_conservation import OUTPUT as INPUT
from bmcpore.stages.s03_conservation import STAGE as INPUT_STAGE
from bmcpore.targets import select_targets

STAGE = "04_select_targets"
OUTPUT = "ssm_targets.csv"
META = "ssm_targets_meta.json"

COLUMNS = [
    "residue_num", "ref_aa", "mutability", "conservation", "n_aa_types", "gap_fraction",
    "rosetta_label", "selection_method", "aligner", "fallback_used", "low_n",
]
_REQUIRED = [
    "ref_aa", "mutability", "conservation", "n_aa_types", "gap_fraction", "observed", "ref_standard",
    "aligner", "fallback_used", "low_n",
]
_BOOLEAN = ["observed", "ref_standard", "fallback_used", "low_n"]

log = logging.getLogger(__name__)


def _load(path: Path) -> pd.DataFrame:
    """Read ``conservation.csv`` strictly; ``ValueError`` names the missing or malformed column."""
    df = pd.read_csv(path, index_col="residue_num")
    for col in _REQUIRED:
        if col not in df.columns:
            raise ValueError(f"{path}: column {col!r} is missing; re-run stage {INPUT_STAGE}")
    for col in _BOOLEAN:
        if df[col].dtype != bool:
            raise ValueError(f"{path}: column {col!r} must be boolean (True/False) on every row; re-run stage {INPUT_STAGE}")
    return df


def _params(cfg: RegimeConfig) -> dict:
    return {
        "selection": cfg.targets.selection,
        "quantile": cfg.targets.quantile,
        "max_admitted_fraction": cfg.targets.max_admitted_fraction,
        "gap_threshold": cfg.conservation.gap_threshold,
    }


def _is_fresh(out: Path, meta_path: Path, inp: Path, params: dict) -> bool:
    return meta_path.exists() and is_current(out, [inp], params, {})


def run(cfg: RegimeConfig, io: StageIO) -> StageResult:
    """Select SSM targets; no-op when current. See ``bmcpore.stages`` for ``io``."""
    inp = io.out_dir / INPUT
    out, meta_path = io.out_dir / OUTPUT, io.out_dir / META
    params = _params(cfg)
    if not inp.exists():
        if io.dry_run:
            return StageResult(STAGE, [], skipped=False, meta={
                "dry_run": True, "would_run": False, "blocked_by": f"{inp} is missing; run {INPUT_STAGE} first"})
        raise FileNotFoundError(f"{STAGE}: {inp} not found; run stage {INPUT_STAGE} first")

    reason = "forced" if io.force else None
    if reason is None:
        if _is_fresh(out, meta_path, inp, params):
            side = json.loads(meta_path.read_text(encoding="utf-8"))
            return StageResult(STAGE, [out, meta_path], skipped=True,
                               meta={**side, "dry_run": io.dry_run, "would_run": False})
        reason = "output missing or input, parameters or sidecar changed"
    if io.dry_run:
        return StageResult(STAGE, [], skipped=False,
                           meta={"dry_run": True, "would_run": True, "rerun_reason": reason,
                                 "would_write": [str(out), str(meta_path)]})

    df = _load(inp)
    selected, sel_meta = select_targets(df, cfg.targets, gap_threshold=cfg.conservation.gap_threshold)

    table = pd.DataFrame({
        "residue_num": selected.index,
        "ref_aa": selected["ref_aa"].to_numpy(),
        "mutability": selected["mutability"].to_numpy(),
        "conservation": selected["conservation"].to_numpy(),
        "n_aa_types": selected["n_aa_types"].to_numpy(),
        "gap_fraction": selected["gap_fraction"].to_numpy(),
    })
    table["rosetta_label"] = table["ref_aa"] + table["residue_num"].astype(str)
    table["selection_method"] = sel_meta["selection"]
    for col in ("aligner", "fallback_used", "low_n"):
        table[col] = selected[col].to_numpy()
    table = table[COLUMNS]

    n_fallback = int(table["fallback_used"].sum())
    n_low = int(table["low_n"].sum())
    if n_fallback:
        log.warning(
            "stage %s: %d of %d targets rest on the pairwise FALLBACK alignment (fallback_used=True), "
            "which is not a true MSA; the ranking is not trustworthy.", STAGE, n_fallback, len(table))
    if n_low:
        log.warning(
            "stage %s: %d of %d targets are low_n (their column holds fewer than "
            "conservation.min_sequences standard residues); the ranking is statistically weak.",
            STAGE, n_low, len(table))

    sidecar = {**sel_meta, "stage": STAGE, "n_fallback_rows": n_fallback, "n_low_n_rows": n_low}
    io.out_dir.mkdir(parents=True, exist_ok=True)
    invalidate(out)
    write_csv(out, table, index=False)
    write_json(meta_path, sidecar)
    write_manifest(out, [inp], params, {})
    return StageResult(STAGE, [out, meta_path], skipped=False,
                       meta={**sidecar, "dry_run": False, "would_run": True, "rerun_reason": reason})
