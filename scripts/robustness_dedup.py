"""How redundant is the committed alignment, and do the conclusions survive removing redundancy?

Usage:
    python scripts/robustness_dedup.py [--alignment FASTA] [--config YAML] [--reference ACC]
                                       [--thresholds T [T ...]]

Defaults: ``inputs/pdua/aligned_muscle5.fasta``, ``configs/pdua.yaml``, its reference and
``pore_positions``, thresholds 0.98 0.95 0.90 0.80 0.70 0.50, 20 tie orders (seed 20261206).

Exact-sequence dedup removes identical sequences, but near-duplicates survive it: on the committed
alignment 89.1% of the 1,082 sequences have a partner at least 90% identical. Over-sampled clades are then
weighted more heavily than diverse ones, so every column's entropy leans toward whichever organisms
were sequenced most. This script measures the redundancy profile, then recomputes the conservation
table on greedy-clustered representative subsets and reports whether the quantities the analysis
rests on move:

* the pore / non-pore mean mutability ratio (2.272 on the full set; about 2.13 to 2.14 at 90%),
* the Spearman and Pearson agreement of per-position mutability with the full set (rho 0.987 at 90%),
* the mutability rank of each pore position (K37 moves 10 -> 11 and S40 18 -> 20 at 90%).

Greedy clustering is order-sensitive: which of two near-identical sequences survives depends on
the order they are visited, and many sequences tie on gap count. The deterministic series above
breaks ties by file order. The script also repeats each threshold under ``--tie-orders`` random tie
orders (seeded) and prints the range, so a number is never quoted without its sensitivity. Earlier
notes quoted 2.130 at 90%: that is one specific tie order (NumPy's unstable default sort), inside
the 2.124-2.161 range here. They also quoted "84.8% of sequences have a >=90%-identical partner":
that figure is the legacy pseudo-MSA with identities held in float32 and compared against a float64
identity matrix, which drops pairs at exactly 0.90. Counted exactly (>=, in float64) it is 85.3% on
the legacy file and 89.1% on the canonical MUSCLE alignment.

Method. Pairwise identity is over the columns where both sequences hold a standard-or-other residue
(``-``, ``.`` and ``X`` are gaps). Greedy clustering takes sequences in order of fewest gaps (a
stable sort, so ties keep file order and the result does not depend on the sort algorithm or the NumPy build), keeps
one, and discards everything at or above the identity threshold to it. The reference is always
kept. Mutability is :func:`bmcpore.conservation.conservation_table`'s, so it is the number the
pipeline reports. Rank 1 is the most mutable position; ties go to the lower residue number.
A representative set smaller than ``conservation.min_sequences`` is marked ``*``: its numbers are
not trustworthy (the 50% row keeps 2 sequences and is shown only to bound the series).
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
try:
    import bmcpore  # noqa: F401
except ImportError:  # not pip-installed: fall back to the source tree
    sys.path.insert(0, str(ROOT / "src"))

from bmcpore.align import find_reference_row  # noqa: E402
from bmcpore.config import load_config  # noqa: E402
from bmcpore.conservation import conservation_table  # noqa: E402
from bmcpore.fasta import Record, read_fasta  # noqa: E402

GAPS = frozenset("-.X")
DEFAULT_ALIGNMENT = ROOT / "inputs" / "pdua" / "aligned_muscle5.fasta"
DEFAULT_CONFIG = ROOT / "configs" / "pdua.yaml"
DEFAULT_SEED = 20261206
DEFAULT_THRESHOLDS = (0.98, 0.95, 0.90, 0.80, 0.70, 0.50)
PROFILE_THRESHOLDS = (1.00, 0.98, 0.95, 0.90, 0.80, 0.70, 0.50)
RANK_THRESHOLDS = (0.95, 0.90, 0.70)
CHUNK = 128


def encode(records: list[Record]) -> tuple[np.ndarray, np.ndarray]:
    """``(codes, is_gap)``: an ``n x L`` int16 residue-code matrix (gaps are -1) and its gap mask."""
    seqs = [s.upper() for _, s in records]
    if len({len(s) for s in seqs}) != 1:
        raise ValueError("sequences are not all the same length")
    aln = np.array([list(s) for s in seqs])
    alphabet = {c: i for i, c in enumerate(sorted(set(aln.ravel()) - GAPS))}
    is_gap = np.isin(aln, list(GAPS))
    codes = np.full(aln.shape, -1, dtype=np.int16)
    for ch, i in alphabet.items():
        codes[aln == ch] = i
    return codes, is_gap


def identity_matrix(codes: np.ndarray) -> np.ndarray:
    """Pairwise identity over the columns where both sequences hold a residue (0.0 where none overlap)."""
    n = codes.shape[0]
    ident = np.zeros((n, n), dtype=np.float64)
    for i0 in range(0, n, CHUNK):
        a, b = codes[i0:i0 + CHUNK, None, :], codes[None, :, :]
        both = (a >= 0) & (b >= 0)
        matches = (both & (a == b)).sum(2).astype(np.float64)
        denom = both.sum(2).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            ident[i0:i0 + CHUNK] = matches / denom
    ident = np.nan_to_num(ident, nan=0.0)
    np.fill_diagonal(ident, 1.0)
    return ident


def visit_order(is_gap: np.ndarray, perm: np.ndarray | None = None) -> np.ndarray:
    """Rows by fewest gaps first. Ties keep the order of ``perm`` (default: file order), via a stable sort."""
    rows = np.arange(is_gap.shape[0]) if perm is None else perm
    return rows[np.argsort(-(~is_gap).sum(1)[rows], kind="stable")]


def representatives(ident: np.ndarray, is_gap: np.ndarray, threshold: float, keep: int | None = None,
                    order: np.ndarray | None = None) -> list[int]:
    """Row indices kept by greedy clustering at ``threshold``, sorted; ``keep`` (the reference) is always included."""
    n = ident.shape[0]
    order = visit_order(is_gap) if order is None else order
    taken = np.zeros(n, dtype=bool)
    reps: list[int] = []
    for i in order:
        if taken[i]:
            continue
        reps.append(int(i))
        taken |= ident[i] >= threshold
    if keep is not None and keep not in reps:
        reps.append(keep)
    return sorted(reps)


def mutability_of(records: list[Record], rows: list[int], ref_accession: str):
    """Per-residue mutability (indexed by reference residue number) over the chosen rows."""
    return conservation_table([records[i] for i in rows], ref_accession)["mutability"]


def pore_ratio(mut, pore: list[int]) -> tuple[float, float, float]:
    """``(pore_mean, non_pore_mean, ratio)`` ignoring unobserved (NaN) positions."""
    pore_vals = [mut[p] for p in pore if not np.isnan(mut[p])]
    rest = [v for k, v in mut.items() if k not in pore and not np.isnan(v)]
    pm, nm = float(np.mean(pore_vals)), float(np.mean(rest))
    return pm, nm, pm / nm


def ranks(mut) -> dict[int, int]:
    """Residue number -> rank by mutability, 1 = most mutable, ties to the lower residue number."""
    items = sorted(((v, k) for k, v in mut.items() if not np.isnan(v)), key=lambda t: (-t[0], t[1]))
    return {k: i for i, (_, k) in enumerate(items, start=1)}


def redundancy_profile(records: list[Record], ident: np.ndarray, is_gap: np.ndarray) -> dict:
    n = len(records)
    ungapped = ["".join(c for c in s if c not in GAPS) for _, s in records]
    off = ident[~np.eye(n, dtype=bool)]
    nn = (ident - np.eye(n)).max(1)
    return {
        "n": n,
        "distinct_aligned": len({s for _, s in records}),
        "distinct_ungapped": len(set(ungapped)),
        "percentiles": {q: float(np.percentile(off, q)) for q in (50, 75, 90, 95, 99)},
        "mean_identity": float(off.mean()),
        "median_nearest_neighbour": float(np.median(nn)),
        "with_partner": {t: int((nn >= t).sum()) for t in (0.99, 0.95, 0.90)},
        "representatives": {t: len(representatives(ident, is_gap, t)) for t in PROFILE_THRESHOLDS},
    }


def organism_counts(records: list[Record]) -> Counter:
    orgs = []
    for header, _ in records:
        m = re.search(r"OS=(.*?)(?: OX=| GN=| PE=| SV=|$)", header)
        orgs.append(m.group(1).strip() if m else "?")
    return Counter(orgs)


def analyse(records: list[Record], ref_accession: str, pore: list[int], thresholds=DEFAULT_THRESHOLDS,
            tie_orders: int = 20, seed: int = DEFAULT_SEED) -> dict:
    """Everything the report prints, as numbers."""
    ref_row = find_reference_row(records, ref_accession)
    codes, is_gap = encode(records)
    ident = identity_matrix(codes)
    full = mutability_of(records, list(range(len(records))), ref_accession)
    positions = [k for k in full.index]
    pm, nm, ratio = pore_ratio(full, pore)
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(len(records)) for _ in range(tie_orders)]

    def measure(reps: list[int]) -> dict:
        m = mutability_of(records, reps, ref_accession)
        a, b = full.to_numpy(float), m.to_numpy(float)
        ok = ~(np.isnan(a) | np.isnan(b))
        p2, n2, r2 = pore_ratio(m, pore)
        rk = ranks(m)
        return {"n_seqs": len(reps), "pore": p2, "non_pore": n2, "ratio": r2,
                "spearman": float(spearmanr(a[ok], b[ok])[0]), "pearson": float(pearsonr(a[ok], b[ok])[0]),
                "max_abs_delta": float(np.abs(a[ok] - b[ok]).max()), "ranks": {p: rk[p] for p in pore}}

    series = []
    for t in thresholds:
        row = {"threshold": t, **measure(representatives(ident, is_gap, t, keep=ref_row))}
        tie = [measure(representatives(ident, is_gap, t, keep=ref_row, order=visit_order(is_gap, perm))) for perm in perms]
        if tie:
            row["tie"] = {
                "n_orders": len(tie),
                "n_seqs": (min(x["n_seqs"] for x in tie), max(x["n_seqs"] for x in tie)),
                "ratio": (min(x["ratio"] for x in tie), max(x["ratio"] for x in tie)),
                "spearman": (min(x["spearman"] for x in tie), max(x["spearman"] for x in tie)),
                "ranks": {p: sorted({x["ranks"][p] for x in tie}) for p in pore},
            }
        series.append(row)
    full_rank = ranks(full)
    return {
        "ref_row": ref_row, "n": len(records), "n_columns": codes.shape[1], "n_positions": len(positions),
        "full": {"pore": pm, "non_pore": nm, "ratio": ratio, "ranks": {p: full_rank[p] for p in pore},
                 "n_ranked": len(full_rank)},
        "series": series, "profile": redundancy_profile(records, ident, is_gap),
        "organisms": organism_counts(records),
    }


def format_report(res: dict, pore: list[int], min_sequences: int) -> str:
    L = [f"reference row {res['ref_row']}; {res['n']} records, {res['n_columns']} columns"]
    pr = res["profile"]
    n = pr["n"]
    L += ["", "=" * 76, "EXACT duplication", "=" * 76,
          f"  distinct aligned strings : {pr['distinct_aligned']}/{n}",
          f"  distinct ungapped seqs   : {pr['distinct_ungapped']}/{n}"]
    L += ["", "=" * 76, "PAIRWISE identity (over columns where both have a residue)", "=" * 76]
    L += [f"  {q}th percentile: {v:.3f}" for q, v in pr["percentiles"].items()]
    L += [f"  mean: {pr['mean_identity']:.3f}", f"  nearest-neighbour identity, median: {pr['median_nearest_neighbour']:.3f}"]
    L += [f"  sequences with a >={t:.2f}-identical partner: {k}/{n} ({100 * k / n:.1f}%)" for t, k in pr["with_partner"].items()]
    L += ["", "=" * 76, "GREEDY clustering: representatives surviving each threshold", "=" * 76]
    L += [f"  >= {t:.2f} identity -> {k:>4} representatives ({100 * k / n:>5.1f}% of {n})" for t, k in pr["representatives"].items()]
    orgs = res["organisms"]
    L += ["", "=" * 76, "ORGANISM concentration (OS= field)", "=" * 76, f"  distinct organisms: {len(orgs)}/{n}", "  top 8:"]
    L += [f"    {k:>4}  {o[:60]}" for o, k in orgs.most_common(8)]
    f = res["full"]
    L += ["", "=" * 76, "Do the conclusions survive removing redundancy?", "=" * 76,
          f"FULL SET  n={res['n']}   pore mean {f['pore']:.4f}  non-pore {f['non_pore']:.4f}  ratio {f['ratio']:.3f}", "",
          f"{'threshold':>10}{'n_seqs':>8}{'pore':>9}{'non-pore':>10}{'ratio':>8}{'spearman':>10}{'pearson':>9}{'max|d|':>8}"]
    for s in res["series"]:
        flag = "*" if s["n_seqs"] < min_sequences else " "
        L.append(f"{s['threshold']:>10.2f}{s['n_seqs']:>7}{flag}{s['pore']:>9.4f}{s['non_pore']:>10.4f}"
                 f"{s['ratio']:>8.3f}{s['spearman']:>10.4f}{s['pearson']:>9.4f}{s['max_abs_delta']:>8.3f}")
    L.append(f"  * fewer than conservation.min_sequences={min_sequences} representatives: not trustworthy")
    L += ["", "Mutability rank of the pore positions (1 = most mutable):",
          f"  {'full set':>9}  " + "   ".join(f"{p} rank {f['ranks'][p]:>3}/{f['n_ranked']}" for p in pore)]
    for s in res["series"]:
        if s["threshold"] in RANK_THRESHOLDS:
            L.append(f"  {'>=' + format(s['threshold'], '.2f'):>9}  " + "   ".join(f"{p} rank {s['ranks'][p]:>3}/{f['n_ranked']}" for p in pore))
    if res["series"] and "tie" in res["series"][0]:
        k = res["series"][0]["tie"]["n_orders"]
        L += ["", f"Sensitivity to the order ties are broken in ({k} seeded random tie orders per threshold):",
              f"{'threshold':>10}{'n_seqs':>12}{'ratio':>16}{'spearman':>18}   pore ranks seen"]
        for s in res["series"]:
            t = s["tie"]
            ranks_seen = "  ".join(f"{p}: {','.join(map(str, t['ranks'][p]))}" for p in pore)
            L.append(f"{s['threshold']:>10.2f}{t['n_seqs'][0]:>7}-{t['n_seqs'][1]:<4}"
                     f"{t['ratio'][0]:>9.3f}-{t['ratio'][1]:<6.3f}{t['spearman'][0]:>9.4f}-{t['spearman'][1]:<8.4f}   {ranks_seen}")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--alignment", type=Path, default=DEFAULT_ALIGNMENT)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--reference", default=None, help="reference accession (default: the config's)")
    p.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    p.add_argument("--tie-orders", type=int, default=20, help="random tie orders per threshold for the sensitivity table (0 = skip)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed for the tie orders")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    res = analyse(read_fasta(args.alignment), args.reference or cfg.protein.uniprot, list(cfg.pore_positions), args.thresholds,
                  args.tie_orders, args.seed)
    print(format_report(res, list(cfg.pore_positions), cfg.conservation.min_sequences))
    return 0


if __name__ == "__main__":
    sys.exit(main())
