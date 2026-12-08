"""What residues actually occupy the alignment columns of the pore positions (PduA K37 and S40)?

Usage:
    python scripts/check_pore_columns.py [--alignment FASTA] [--config YAML] [--reference ACC]
                                         [--positions N [N ...]]

Defaults: ``inputs/pdua/aligned_muscle5.fasta``, ``configs/pdua.yaml``, and the config's reference
and ``pore_positions``.

Why this exists. The pipeline reports conservation per *PduA residue number*. That is a statement
about **positional homology** (the alignment column that holds PduA's residue 37), not about
**residue identity**: it does not claim that homologs carry K37 or S40. A high mutability at those
columns means the position tolerates many residues across the family, which is the quantity the
pore analysis uses. This script prints the observed distribution so the reader can check that for
themselves.

What it shows (1,082 sequences, the reference included):

=====================================  ==============  ==========================
alignment                              K at 37         position 40
=====================================  ==============  ==========================
``aligned_muscle5.fasta`` (canonical)  352 (32.5%)     G 55.9%, S 28.7%
``aligned_legacy_pseudomsa.fasta``     306 (28.3%)     G 46.8%, S 23.4%
=====================================  ==============  ==========================

The 28.3% / 46.8% / 23.4% figures quoted in earlier notes come from the legacy pairwise pseudo-MSA
(``--alignment inputs/pdua/aligned_legacy_pseudomsa.fasta``), the alignment the project superseded.
The canonical MUSCLE figures are higher, but the conclusion is the same under both: at least two
thirds of homologs do **not** carry K at 37, and glycine, not serine, is the commonest occupant of
position 40. The pipeline assumes positional homology, not residue identity.

``-``, ``.`` and ``X`` count as "no residue", as in the pipeline's gap fraction. Percentages are
over every sequence in the alignment, the reference included.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import bmcpore  # noqa: F401
except ImportError:  # not pip-installed: fall back to the source tree
    sys.path.insert(0, str(ROOT / "src"))

from bmcpore.align import find_reference_row  # noqa: E402
from bmcpore.config import load_config  # noqa: E402
from bmcpore.fasta import Record, read_fasta  # noqa: E402

GAPS = frozenset("-.X")
DEFAULT_ALIGNMENT = ROOT / "inputs" / "pdua" / "aligned_muscle5.fasta"
DEFAULT_CONFIG = ROOT / "configs" / "pdua.yaml"
TOP = 8


def column_of(ref_aligned: str, residue_num: int) -> int:
    """0-based alignment column of the reference's ``residue_num``-th residue (1-based, gaps skipped)."""
    n = 0
    for col, ch in enumerate(ref_aligned):
        if ch not in GAPS:
            n += 1
            if n == residue_num:
                return col
    raise ValueError(f"the reference has only {n} residues; no residue {residue_num}")


def column_composition(records: list[Record], ref_accession: str, residue_num: int) -> tuple[Counter, str, int]:
    """``(counts, ref_aa, column)``: what every sequence holds in the column of the reference's residue.

    ``counts`` keys are upper-cased residue letters, with every no-residue character kept as written.
    """
    ref_aligned = records[find_reference_row(records, ref_accession)][1]
    col = column_of(ref_aligned, residue_num)
    counts = Counter(seq[col].upper() for _, seq in records)
    return counts, ref_aligned[col].upper(), col


def report(records: list[Record], ref_accession: str, positions: list[int]) -> str:
    total = len(records)
    lines = [f"alignment: {total} sequences, {len(records[0][1])} columns", f"reference: {ref_accession}"]
    for pos in positions:
        counts, ref_aa, col = column_composition(records, ref_accession, pos)
        observed = sum(v for k, v in counts.items() if k not in GAPS)
        lines += [
            "", "=" * 70,
            f"PduA residue {pos} ({ref_aa})  ->  alignment column index {col}", "=" * 70,
            f"  sequences with a residue here: {observed}/{total} ({100 * observed / total:.1f}%)",
            f"  distinct residue types: {len([k for k in counts if k not in GAPS])}",
            f"  how often a sequence has the reference's own {ref_aa}: "
            f"{counts[ref_aa]}/{total} ({100 * counts[ref_aa] / total:.1f}%)",
            "  top occupants:",
        ]
        for aa, k in counts.most_common(TOP):
            label = "gap" if aa in GAPS else aa
            lines.append(f"    {label:>4} {k:>5} ({100 * k / total:>5.1f}%) {'#' * int(60 * k / total)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--alignment", type=Path, default=DEFAULT_ALIGNMENT)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--reference", default=None, help="reference accession (default: the config's)")
    p.add_argument("--positions", type=int, nargs="+", default=None, help="reference residue numbers (default: the config's pore_positions)")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    ref = args.reference or cfg.protein.uniprot
    positions = args.positions or list(cfg.pore_positions)
    print(report(read_fasta(args.alignment), ref, positions))
    return 0


if __name__ == "__main__":
    sys.exit(main())
