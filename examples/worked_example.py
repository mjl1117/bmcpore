"""Worked example: per-residue conservation of PduA from a committed 50-sequence alignment.

Usage:
    python examples/worked_example.py [--alignment FASTA] [--out CSV]

Runs offline and takes about a second. It reads ``examples/pdua_aligned_subset.fasta`` (a seeded
sample of the committed homolog set, aligned with MUSCLE 5.3; the header block of that file records
how), computes the table with ``bmcpore.conservation.conservation_table`` and writes it to
``out/worked_example/conservation_subset.csv`` (git-ignored). The committed expected output is
``examples/expected/conservation_subset.csv``; ``tests/test_worked_example.py`` compares the two.

The subset has 50 sequences, below ``conservation.min_sequences`` (100), so these numbers
illustrate the computation and are not a result. The real analysis uses the 1,082-sequence
alignment, ``inputs/pdua/aligned_muscle5.fasta``. Nothing here reaches the network.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import bmcpore  # noqa: F401
except ImportError:  # not pip-installed: fall back to the source tree
    sys.path.insert(0, str(ROOT / "src"))

from bmcpore.align import find_reference_row  # noqa: E402
from bmcpore.config import load_config  # noqa: E402
from bmcpore.conservation import conservation_table  # noqa: E402
from bmcpore.fasta import read_fasta  # noqa: E402

DEFAULT_ALIGNMENT = ROOT / "examples" / "pdua_aligned_subset.fasta"
DEFAULT_OUT = ROOT / "out" / "worked_example" / "conservation_subset.csv"
CONFIG = ROOT / "configs" / "pdua.yaml"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--alignment", type=Path, default=DEFAULT_ALIGNMENT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where to write the table (default: out/worked_example/)")
    args = p.parse_args(argv)

    cfg = load_config(CONFIG)
    ref = cfg.protein.uniprot
    records = read_fasta(args.alignment)
    df = conservation_table(records, ref)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out)

    min_seqs = cfg.conservation.min_sequences
    print(f"alignment : {args.alignment.name}: {len(records)} sequences x {len(records[0][1])} columns")
    print(f"reference : {ref} (row {find_reference_row(records, ref)}), {len(df)} residues")
    print(f"table     : {len(df)} rows -> {args.out.name}")
    print(f"mean mutability {df['mutability'].mean():.4f}; "
          f"{int((df['gap_fraction'] >= cfg.conservation.gap_threshold).sum())} positions at or above the "
          f"{cfg.conservation.gap_threshold} gap threshold")
    cols = ["ref_aa", "mutability", "gap_fraction", "n_aa_types"]
    print("\nMost conserved positions (lowest mutability):")
    print(df.nsmallest(5, "mutability")[cols].round(4).to_string())
    print("\nMost mutable positions:")
    print(df.nlargest(5, "mutability")[cols].round(4).to_string())
    print("\nPore positions from the config:")
    print(df.loc[list(cfg.pore_positions), cols].round(4).to_string())
    print(f"\nNote: {len(records)} sequences is below conservation.min_sequences={min_seqs}. "
          "This subset is illustrative, not a result; the analysis uses inputs/pdua/aligned_muscle5.fasta.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
