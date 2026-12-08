"""Alignment validation: how much does the choice of alignment change the conservation results?

Usage:
    python scripts/validate_alignment.py [--sequences FASTA] [--baseline ALIGNED] [--config YAML]
                                         [--methods NAME [NAME ...]] [--workdir DIR]
                                         [--legacy-threshold 0.20]

Defaults: the unaligned committed set ``inputs/pdua/homologs.fasta``, the baseline
``inputs/pdua/aligned_legacy_pseudomsa.fasta`` (the pairwise pseudo-MSA the notebook's numbers came
from), ``configs/pdua.yaml``, all three methods, and ``out/validate_alignment/`` for the aligner
output (git-ignored; reused only when the input FASTA is byte-identical).

The measurement is controlled: the sequence set is the same for every alignment, so the alignment
method is the only variable. Each method aligns ``--sequences`` (``muscle-align`` is MUSCLE 5
``-align``, the accurate algorithm; ``muscle-super5`` is the approximate one; ``clustalo`` is Clustal
Omega). A method whose tool is not on PATH is reported as not run, and the script exits 1 if none ran.
Aligning the full 1,082 sequences takes a few minutes (MUSCLE ``-align`` about four).

Every conservation table is ``bmcpore.conservation.conservation_table``, and target sets are chosen by
``bmcpore.targets.select_targets`` with the config's ``targets`` and ``conservation.gap_threshold``,
so the report describes what the pipeline would do. It prints, per method against the baseline:
mean mutability and its change, mean number of residue types per column, Pearson and Spearman of
per-position mutability, the fraction of positions the legacy absolute cut
(``mutability >= --legacy-threshold`` and gap fraction below the config's threshold) would admit, the
size of the pipeline's rank-selected target set and its Jaccard overlap with the baseline's, the pore
versus non-pore mutability ratio, a threshold sweep, top-N overlap, and agreement between methods.

Reading the output: a number that differs from the baseline is a property of the pseudo-MSA only
if the real aligners agree with each other; the between-method block is how to tell.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
try:
    import bmcpore  # noqa: F401
except ImportError:  # not pip-installed: fall back to the source tree
    sys.path.insert(0, str(ROOT / "src"))

from bmcpore.align import UNKNOWN_VERSION, AlignerUnavailable, align, aligner_version, detect_aligner  # noqa: E402
from bmcpore.config import RegimeConfig, load_config  # noqa: E402
from bmcpore.conservation import conservation_table  # noqa: E402
from bmcpore.fasta import Record, read_fasta, write_fasta  # noqa: E402
from bmcpore.targets import VacuousFilterError, select_targets  # noqa: E402

DEFAULT_SEQUENCES = ROOT / "inputs" / "pdua" / "homologs.fasta"
DEFAULT_BASELINE = ROOT / "inputs" / "pdua" / "aligned_legacy_pseudomsa.fasta"
DEFAULT_CONFIG = ROOT / "configs" / "pdua.yaml"
DEFAULT_WORKDIR = ROOT / "out" / "validate_alignment"
# method -> (executable name, super5_above). super5_above=0 forces -super5; a huge value forces -align.
METHODS: dict[str, tuple[str, int]] = {
    "muscle-align": ("muscle", 10**9),
    "muscle-super5": ("muscle", 0),
    "clustalo": ("clustalo", 10**9),
}
SWEEP = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
TOP_N = (10, 20, 30, 41, 50)


# ── pure measurements, unit-tested on their own ───────────────────────────────

def jaccard(a: set, b: set) -> float:
    """``|a & b| / |a | b|``; NaN when both are empty (undefined, not 1.0)."""
    union = a | b
    return len(a & b) / len(union) if union else float("nan")


def admitted(df: pd.DataFrame, threshold: float, gap_threshold: float) -> set[int]:
    """Positions the legacy absolute cut keeps: ``mutability >= threshold`` and gap fraction below the gap threshold."""
    keep = (df["mutability"] >= threshold) & (df["gap_fraction"] < gap_threshold)
    return set(df.index[keep])


def pipeline_targets(df: pd.DataFrame, cfg: RegimeConfig) -> set[int]:
    """The residue numbers stage 04 (target selection) would select; empty (and flagged by the caller) if the selection is vacuous."""
    try:
        selected, _ = select_targets(df, cfg.targets, cfg.conservation.gap_threshold)
    except VacuousFilterError:
        return set()
    return set(selected.index)


def top_n(df: pd.DataFrame, n: int, gap_threshold: float) -> set[int]:
    return set(df[df["gap_fraction"] < gap_threshold]["mutability"].nlargest(n).index)


def pore_split(df: pd.DataFrame, pore: list[int]) -> tuple[float, float, float]:
    in_pore = df.index.isin(pore)
    p, q = float(df.loc[in_pore, "mutability"].mean()), float(df.loc[~in_pore, "mutability"].mean())
    return p, q, p / q


def compare(base: pd.DataFrame, other: pd.DataFrame) -> dict:
    """Agreement of ``other`` with ``base`` over their shared residue numbers."""
    shared = base.index.intersection(other.index)
    a, b = base.loc[shared], other.loc[shared]
    ok = a["mutability"].notna() & b["mutability"].notna()
    return {
        "n_shared": len(shared),
        "ref_aa_agree": int((a["ref_aa"] == b["ref_aa"]).sum()),
        "mean_mutability": float(other["mutability"].mean()),
        "delta_mutability": float(b.loc[ok, "mutability"].mean() - a.loc[ok, "mutability"].mean()),
        "mean_n_aa_types": float(other["n_aa_types"].mean()),
        "delta_n_aa_types": float((b["n_aa_types"] - a["n_aa_types"]).mean()),
        "pearson": float(pearsonr(a.loc[ok, "mutability"], b.loc[ok, "mutability"])[0]),
        "spearman": float(spearmanr(a.loc[ok, "mutability"], b.loc[ok, "mutability"])[0]),
    }


# ── running the aligners ──────────────────────────────────────────────────────

def _digest(records: list[Record]) -> str:
    return hashlib.sha256("\n".join(f"{h}\t{s}" for h, s in records).encode()).hexdigest()


def run_method(name: str, records: list[Record], workdir: Path) -> tuple[list[Record] | None, str]:
    """Align ``records`` with ``name``; ``(None, reason)`` if its tool is missing. Cached by input digest."""
    exe, super5_above = METHODS[name]
    found = detect_aligner([exe])
    if found is None:
        return None, f"{exe} not on PATH"
    version = aligner_version(found)
    mode = "clustalo" if found == "clustalo" else ("super5" if super5_above == 0 else "align")
    workdir.mkdir(parents=True, exist_ok=True)
    out, stamp = workdir / f"{name}.fasta", workdir / f"{name}.json"
    digest = _digest(records)
    # Same input AND the same tool build and mode: output from another MUSCLE build is a different
    # measurement (byte identity is build-specific), never served as "cached". An unreadable version
    # probe records UNKNOWN_VERSION, and "unknown" == "unknown" forever, so two different builds
    # would compare equal; an unknown version therefore never counts as cached and the aligner is
    # re-run. Same rule, same reason, as bmcpore.stages.s02_align.
    if out.is_file() and stamp.is_file() and version != UNKNOWN_VERSION:
        try:
            old = json.loads(stamp.read_text())
            if (old["input_sha256"], old["aligner_version"], old["mode"]) == (digest, version, mode):
                return read_fasta(out), "cached"
        except (ValueError, KeyError):
            pass
    try:
        aligned, meta = align(records, exe, workdir / f"{name}.run", allow_fallback=False, super5_above=super5_above)
    except AlignerUnavailable as exc:
        return None, str(exc)
    write_fasta(out, aligned)
    stamp.write_text(json.dumps({"input_sha256": digest, "aligner_version": meta["aligner_version"], "mode": meta["mode"]}))
    return aligned, f"ran {meta['aligner_version']} ({meta['mode']})"


def ungapped(records: list[Record]) -> dict[str, str]:
    return {h.split()[0]: s.replace("-", "").replace(".", "").upper() for h, s in records}


# ── the report ────────────────────────────────────────────────────────────────

def report(tables: dict[str, pd.DataFrame], lengths: dict[str, int], baseline: str, cfg: RegimeConfig,
           legacy_threshold: float) -> str:
    gap, pore = cfg.conservation.gap_threshold, list(cfg.pore_positions)
    base = tables[baseline]
    n_pos = len(base)
    targets = {k: pipeline_targets(df, cfg) for k, df in tables.items()}
    others = [k for k in tables if k != baseline]
    L: list[str] = []
    bar = "=" * 78

    L += [bar, f"Per method against the baseline ({baseline}); {n_pos} reference positions", bar,
          f"{'method':<16}{'aln_len':>8}{'meanMut':>9}{'dMut':>8}{'r_p':>7}{'r_s':>7}{'nAAtyp':>8}{'dnAA':>7}"
          f"{'targets':>9}{'jaccard':>9}"]
    L.append(f"{baseline + ' *':<16}{lengths[baseline]:>8}{base['mutability'].mean():>9.4f}{'-':>8}{'-':>7}{'-':>7}"
             f"{base['n_aa_types'].mean():>8.2f}{'-':>7}{len(targets[baseline]):>9}{'-':>9}")
    for k in others:
        c = compare(base, tables[k])
        L.append(f"{k:<16}{lengths[k]:>8}{c['mean_mutability']:>9.4f}{c['delta_mutability']:>+8.4f}{c['pearson']:>7.3f}"
                 f"{c['spearman']:>7.3f}{c['mean_n_aa_types']:>8.2f}{c['delta_n_aa_types']:>+7.2f}"
                 f"{len(targets[k]):>9}{jaccard(targets[baseline], targets[k]):>9.4f}")
    L.append("  * baseline.  targets = the rank-selected set from stage 04 (target selection); jaccard = overlap of that set with the baseline's.")
    for k in others:
        c = compare(base, tables[k])
        L.append(f"  {k}: ref_aa agrees at {c['ref_aa_agree']}/{c['n_shared']} shared positions")

    L += ["", bar, f"Did the legacy absolute cut filter anything? (mutability >= {legacy_threshold:.2f}, gap < {gap})", bar]
    for k, df in tables.items():
        n = len(admitted(df, legacy_threshold, gap))
        L.append(f"  {k:<16} admitted {n:>3}/{n_pos} ({100 * n / n_pos:>5.1f}%)   mean_mut={df['mutability'].mean():.4f}")

    L += ["", bar, f"Threshold sweep: positions admitted at mutability >= t (gap < {gap})", bar,
          f"  {'t':>6}" + "".join(f"{k:>15}" for k in tables)]
    for t in SWEEP:
        L.append(f"  {t:>6.2f}" + "".join(f"{len(admitted(df, t, gap)):>15}" for df in tables.values()))

    L += ["", bar, "Is the ranking preserved? top-N overlap with the baseline (gap filter applied first)", bar,
          f"  {'N':>4}" + "".join(f"{k:>16}" for k in others)]
    for n in TOP_N:
        L.append(f"  {n:>4}" + "".join(f"{len(top_n(base, n, gap) & top_n(tables[k], n, gap)):>13}/{n:<2}" for k in others))

    L += ["", bar, "Agreement BETWEEN the other methods (is the signal stable across real aligners?)", bar]
    if len(others) < 2:
        L.append("  fewer than two non-baseline methods ran; nothing to compare")
    for i, a in enumerate(others):
        for b in others[i + 1:]:
            c = compare(tables[a], tables[b])
            L.append(f"  {a:<15} vs {b:<15} pearson={c['pearson']:.4f} spearman={c['spearman']:.4f} "
                     f"target jaccard={jaccard(targets[a], targets[b]):.4f}  (n={len(targets[a])}, {len(targets[b])})")
    if others:
        sets = [targets[k] for k in others]
        L.append(f"  targets chosen by ALL of {', '.join(others)}: {len(set.intersection(*sets))}; "
                 f"by ANY: {len(set.union(*sets))}; baseline targets surviving all: "
                 f"{len(targets[baseline] & set.intersection(*sets))}/{len(targets[baseline])}")

    L += ["", bar, f"Pore positions {pore}: pore vs non-pore mean mutability", bar]
    for k, df in tables.items():
        p, q, r = pore_split(df, pore)
        per = "  ".join(f"{pos}{df.loc[pos, 'ref_aa']}={df.loc[pos, 'mutability']:.4f}" for pos in pore)
        L.append(f"  {k:<16} pore={p:.4f}  non-pore={q:.4f}  ratio={r:.3f}   {per}")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sequences", type=Path, default=DEFAULT_SEQUENCES, help="unaligned FASTA to align with each method")
    p.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="the alignment to compare against")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    p.add_argument("--legacy-threshold", type=float, default=0.20)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    ref = cfg.protein.uniprot
    records = read_fasta(args.sequences)
    baseline = read_fasta(args.baseline)
    print(f"sequences: {len(records)} from {args.sequences.name}; baseline: {len(baseline)} rows x "
          f"{len(baseline[0][1])} columns from {args.baseline.name}; reference {ref}")
    if ungapped(baseline) != ungapped(records):
        print("WARNING: the baseline does not hold exactly the sequences in --sequences, so the comparison "
              "is NOT controlled (more than the alignment method differs).")

    base_name = "baseline"
    tables = {base_name: conservation_table(baseline, ref)}
    lengths = {base_name: len(baseline[0][1])}
    for name in args.methods:
        aligned, note = run_method(name, records, args.workdir)
        print(f"  [{name}] {note if aligned is not None else 'NOT RUN: ' + note}")
        if aligned is not None:
            tables[name] = conservation_table(aligned, ref)
            lengths[name] = len(aligned[0][1])
    if len(tables) == 1:
        print("no method ran; nothing to compare")
        return 1
    print()
    print(report(tables, lengths, base_name, cfg, args.legacy_threshold))
    return 0


if __name__ == "__main__":
    sys.exit(main())
