"""Stage 05: coevolution by mutual information with average-product correction.

Outputs (all in the stage directory):

``mi_raw.csv``, ``mi_apc.csv``
    ``L x L`` matrices, ``L`` the reference length, indexed by ``residue_num`` with one column per
    reference residue (named ``"1"`` .. ``"L"``), followed by three provenance columns on every row:
    ``aligner``, ``fallback_used`` (both copied from ``align_meta.json``) and ``low_n`` (this
    *column's* flag: fewer than ``conservation.min_sequences`` standard residues, counted as stage 03 (conservation)
    counts them). A blank cell is a pair with no row observed in both columns (no data); ``0.0`` is a
    measured zero. In ``mi_raw`` the diagonal is the column entropy, in ``mi_apc`` it is ``0.0``
    (undefined, excluded from the correction).
``top_coevolving_pairs.csv``
    The ``TOP_N`` highest-APC pairs: ``i, j, ref_aa_i, ref_aa_j, apc, mi_raw, n_shared, aligner, fallback_used,
    low_n``. A pair's ``low_n`` is ``low_n_i OR low_n_j``: its MI is untrustworthy if either column
    is thin. ``n_shared`` is the number of sequences holding a standard residue in both columns: the
    direct support for that pair's MI, which ``low_n`` (per-column depth) cannot show when two deep
    columns overlap little because of gap patterns. Pairs with no measurement (NaN) are not ranked.
``coevolution_meta.json``
    The measured counts (which are cross-checked against the CSVs before a no-op is trusted), the
    provenance, ``hypothesis_pair`` (the APC of the configured ``hypothesis_pair``: one pair, chosen
    to test a hypothesis -- **not** the five pore residues, which this stage records nothing for) and
    the recorded reason the contact-distance output is not produced.

Finite-sample bias: MI here is the plug-in estimate with no correction (see
:mod:`bmcpore.coevolution`); it is inflated for thin pairs, which is what ``low_n`` marks.
"""
from __future__ import annotations

import hashlib
import json
import logging
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from bmcpore.align import find_reference_row
from bmcpore.coevolution import _mi_from_codes, apc_correct, reference_columns, shared_counts, top_pairs
from bmcpore.config import RegimeConfig, StageResult
from bmcpore.fasta import read_fasta
from bmcpore.io import is_current, write_manifest
from bmcpore.stages.common import StageIO, invalidate, write_csv, write_json
from bmcpore.stages.s02_align import META as ALIGN_META
from bmcpore.stages.s02_align import OUTPUT as ALIGNMENT
from bmcpore.stages.s02_align import STAGE as ALIGN_STAGE
from bmcpore.stages.s02_align import load_align_meta
from bmcpore.stages.s06_prepare_structure import OUTPUT as STRUCTURE
from bmcpore.stages.s06_prepare_structure import STAGE as STRUCTURE_STAGE

STAGE = "05_coevolution"
RAW, APC, PAIRS, META = "mi_raw.csv", "mi_apc.csv", "top_coevolving_pairs.csv", "coevolution_meta.json"
TOP_N = 50
_PROVENANCE = ["aligner", "fallback_used", "low_n"]
_PAIR_COLUMNS = ["i", "j", "ref_aa_i", "ref_aa_j", "apc", "mi_raw", "n_shared"] + _PROVENANCE

log = logging.getLogger(__name__)


def _read_meta(path: Path) -> dict:
    meta = load_align_meta(path)
    if not isinstance(meta.get("aligner"), str) or not meta["aligner"]:
        raise ValueError(f"{path}: 'aligner' must be a non-empty string; re-run stage {ALIGN_STAGE}")
    return meta


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _outputs(out_dir: Path) -> list[Path]:
    """Every artifact this stage writes, in the order the stage writes them.

    All four are hashed into the manifest, so editing any of them -- including a
    finite value in ``mi_apc.csv``, which changes none of the recomputed counts
    below -- makes the stage re-run instead of serving the edited file as fresh.
    """
    return [out_dir / RAW, out_dir / APC, out_dir / PAIRS, out_dir / META]


def _params(cfg: RegimeConfig) -> dict:
    return {"reference": cfg.protein.uniprot, "min_sequences": cfg.conservation.min_sequences,
            "top_n": TOP_N, "hypothesis_pair": list(cfg.hypothesis_pair)}


def _contact_reason() -> str:
    return (f"contact_vs_apc.csv is not written: the structure is stage {STRUCTURE_STAGE}'s {STRUCTURE}, but the mapping from "
            "its PDB residue numbering to reference numbering is unvalidated, so distances computed now could be "
            "silently misassigned")


def _warn_degraded(fallback: bool, n_low_cols: int | None, n_low_pairs: int, n_pairs: int, n_res: int) -> None:
    """A property of the recorded state, so it fires on a no-op and a dry run as well as a recompute.

    ``n_low_cols=None`` means the depth state is unknown (a dry run with no current table to read it
    from): the warning says so rather than staying silent, which would read as "clean".
    """
    if fallback:
        log.warning(
            "stage %s: coevolution rests on the pairwise FALLBACK alignment (fallback_used=True), which "
            "is not a true MSA; mutual information from it is not trustworthy.", STAGE)
    if n_low_cols is None:
        log.warning(
            "stage %s: the low_n state (columns with fewer than conservation.min_sequences standard "
            "residues) was NOT computed in this dry run, so no low_n statement can be made; its absence "
            "here does not mean the alignment is deep enough.", STAGE)
    elif n_low_cols:
        log.warning(
            "stage %s: %d of %d columns hold fewer than conservation.min_sequences standard residues, so "
            "%d of %d pairs are low_n; plug-in MI is biased upward for thin pairs.",
            STAGE, n_low_cols, n_res, n_low_pairs, n_pairs)


def _missing(aln: Path, meta_path: Path) -> str | None:
    for p in (aln, meta_path):
        if not p.exists():
            return f"{p} is missing; run {ALIGN_STAGE} first"
    return None


def _flag(col: pd.Series) -> bool | None:
    """The single value of a boolean provenance column, or None if the rows disagree."""
    return bool(col.iloc[0]) if len(col) and col.nunique() == 1 else None


def _measured(out_dir: Path) -> dict:
    """What the three CSVs actually say, to compare with the sidecar. Raises on any malformed file."""
    tables = {}
    for name in (RAW, APC):
        t = pd.read_csv(out_dir / name, index_col="residue_num")
        for col in ("fallback_used", "low_n"):
            if t[col].dtype != bool:
                raise ValueError(f"{name}: {col} must be boolean")
        tables[name] = t
    apc, raw = tables[APC], tables[RAW]
    if not (apc[_PROVENANCE].equals(raw[_PROVENANCE]) and list(apc.index) == list(raw.index)):
        raise ValueError("mi_raw.csv and mi_apc.csv disagree on provenance")
    values = apc.drop(columns=_PROVENANCE).to_numpy(dtype=float)
    n_res = len(apc)
    k = int(apc["low_n"].sum())
    top = pd.read_csv(out_dir / PAIRS)
    return {
        "aligner": apc["aligner"].iloc[0] if apc["aligner"].nunique() == 1 else None,
        "fallback_used": _flag(apc["fallback_used"]),
        "n_residues": n_res,
        "n_low_n_columns": k,
        "n_low_n_pairs": comb(n_res, 2) - comb(n_res - k, 2),
        "n_nan_pairs": int(np.isnan(values[np.triu_indices(n_res, 1)]).sum()),
        "n_top_pairs": len(top),
        "n_top_low_n": int(top["low_n"].astype(bool).sum()),
        "n_top_fallback": int(top["fallback_used"].astype(bool).sum()),
        "min_top_n_shared": int(top["n_shared"].min()) if len(top) else None,
    }


def _stale_reason(out_dir: Path, inputs: list[Path], params: dict) -> tuple[str | None, dict | None]:
    """``(None, sidecar)`` if the outputs are current and agree with the sidecar, else ``(reason, None)``.

    The manifest hashes all four outputs (see :func:`_outputs`), which is the check that catches a
    finite-to-finite value edit. Two older defences are kept deliberately, as defence in depth: the
    sidecar's SHA-256 joins the compared params, and every count the sidecar reports is recomputed
    from the CSVs. Both are now redundant with the output hashes -- the sidecar is hashed as an
    output too -- but they are tested and this is the one area where a drift bug has already
    shipped; unifying them is future work on the stage convention. Any problem is "not current",
    never an exception.
    """
    meta_path, out = out_dir / META, out_dir / PAIRS
    try:
        side = json.loads(meta_path.read_text(encoding="utf-8"))
        digest = _sha256(meta_path)
    except (OSError, ValueError):
        return "output missing or sidecar missing or unreadable", None
    if not isinstance(side, dict):
        return "sidecar is not a JSON object", None
    if not all((out_dir / n).exists() for n in (RAW, APC, PAIRS)):
        return "an output file is missing", None
    if not is_current(out, inputs, {**params, "sidecar_sha256": digest}, {}, outputs=_outputs(out_dir)):
        return "output missing or inputs, parameters or sidecar changed", None
    try:
        actual = _measured(out_dir)
    except (OSError, ValueError, KeyError):
        return "an output table is unreadable", None
    if any(side.get(k) != v for k, v in actual.items()):
        return "sidecar and output tables disagree", None
    return None, side


def _hypothesis_pair(cfg: RegimeConfig, apc: np.ndarray, mi: np.ndarray, resnums: list[int]) -> dict:
    """The configured ``hypothesis_pair``; ``apc``/``mi_raw`` are None when a position is not in the alignment.

    It is reported under that same name. The key was once ``pore_pair``, which was untrue twice
    over: the value never came from ``pore_positions``, and the pore is five residues while this is
    one pair.
    """
    i, j = sorted(cfg.hypothesis_pair)
    out = {"i": i, "j": j, "apc": None, "mi_raw": None}
    if i in resnums and j in resnums and i != j:
        a, b = resnums.index(i), resnums.index(j)
        for key, m in (("apc", apc), ("mi_raw", mi)):
            v = float(m[a, b])
            out[key] = None if np.isnan(v) else v
    return out


def _matrix_frame(m: np.ndarray, resnums: list[int], prov: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(m, index=pd.Index(resnums, name="residue_num"), columns=[str(r) for r in resnums])
    return pd.concat([df, prov], axis=1)


def run(cfg: RegimeConfig, io: StageIO) -> StageResult:
    """Compute MI and MI-APC; no-op when current. See ``bmcpore.stages`` for ``io``."""
    aln, meta_path = io.out_dir / ALIGNMENT, io.out_dir / ALIGN_META
    out, side_path = io.out_dir / PAIRS, io.out_dir / META
    outputs = _outputs(io.out_dir)
    inputs, params = [aln, meta_path], _params(cfg)
    min_seqs = cfg.conservation.min_sequences

    problem = _missing(aln, meta_path)
    meta = None
    if problem is None:
        try:
            meta = _read_meta(meta_path)
        except (OSError, ValueError) as exc:
            if not io.dry_run:
                raise
            problem = str(exc)
    if problem is not None:
        if io.dry_run:
            return StageResult(STAGE, [], skipped=False,
                               meta={"dry_run": True, "would_run": False, "blocked_by": problem})
        raise FileNotFoundError(f"{STAGE}: {problem}")

    reason = "forced" if io.force else None
    if reason is None:
        reason, side = _stale_reason(io.out_dir, inputs, params)
        if reason is None:
            n = side["n_residues"]
            _warn_degraded(side["fallback_used"], side["n_low_n_columns"], side["n_low_n_pairs"], comb(n, 2), n)
            return StageResult(STAGE, outputs, skipped=True, meta={**side, "dry_run": io.dry_run, "would_run": False})
    if io.dry_run:
        _warn_degraded(meta["fallback_used"], None, 0, 0, 0)
        return StageResult(STAGE, [], skipped=False,
                           meta={"dry_run": True, "would_run": True, "rerun_reason": reason,
                                 "aligner": meta["aligner"], "fallback_used": meta["fallback_used"],
                                 "low_n": "unknown (not computed in a dry run)",
                                 "would_write": [str(p) for p in outputs]})

    records = read_fasta(aln)
    ref_row = find_reference_row(records, cfg.protein.uniprot)
    codes, resnums, ref_aa = reference_columns(records, ref_row)
    mi = _mi_from_codes(codes)
    apc = apc_correct(mi)

    depth = (codes >= 0).sum(axis=0)
    low_col = depth < min_seqs
    n_res = len(resnums)
    prov = pd.DataFrame({"aligner": meta["aligner"], "fallback_used": meta["fallback_used"], "low_n": low_col},
                        index=pd.Index(resnums, name="residue_num"))

    shared = shared_counts(codes)
    top = top_pairs(apc, resnums, TOP_N)
    pos = {r: k for k, r in enumerate(resnums)}
    a = top["i"].map(pos).to_numpy(dtype=int)
    b = top["j"].map(pos).to_numpy(dtype=int)
    table = pd.DataFrame({
        "i": top["i"].to_numpy(), "j": top["j"].to_numpy(),
        "ref_aa_i": [ref_aa[k] for k in a], "ref_aa_j": [ref_aa[k] for k in b],
        "apc": top["apc"].to_numpy(), "mi_raw": mi[a, b], "n_shared": shared[a, b],
        "aligner": meta["aligner"], "fallback_used": meta["fallback_used"],
        "low_n": low_col[a] | low_col[b],
    })[_PAIR_COLUMNS]

    k = int(low_col.sum())
    sidecar = {
        "stage": STAGE, "aligner": meta["aligner"], "fallback_used": meta["fallback_used"],
        "reference": cfg.protein.uniprot, "min_sequences": min_seqs, "top_n": TOP_N,
        "n_sequences": len(records), "n_residues": n_res, "n_low_n_columns": k,
        "n_low_n_pairs": comb(n_res, 2) - comb(n_res - k, 2),
        "n_nan_pairs": int(np.isnan(mi[np.triu_indices(n_res, 1)]).sum()),
        "n_top_pairs": len(table), "n_top_low_n": int(table["low_n"].sum()),
        "n_top_fallback": int(table["fallback_used"].sum()),
        "min_top_n_shared": int(table["n_shared"].min()) if len(table) else None,
        "hypothesis_pair": _hypothesis_pair(cfg, apc, mi, resnums),
        "contact_output": None, "contact_skipped_reason": _contact_reason(),
    }
    _warn_degraded(meta["fallback_used"], k, sidecar["n_low_n_pairs"], comb(n_res, 2), n_res)

    io.out_dir.mkdir(parents=True, exist_ok=True)
    invalidate(out)
    write_csv(outputs[0], _matrix_frame(mi, resnums, prov))
    write_csv(outputs[1], _matrix_frame(apc, resnums, prov))
    write_csv(out, table, index=False)
    write_json(side_path, sidecar)
    write_manifest(out, inputs, {**params, "sidecar_sha256": _sha256(side_path)}, {}, outputs=outputs)
    return StageResult(STAGE, outputs, skipped=False,
                       meta={**sidecar, "dry_run": False, "would_run": True, "rerun_reason": reason})
