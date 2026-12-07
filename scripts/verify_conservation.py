"""Acceptance check: reproduce a committed conservation table from its alignment.

Usage:
    python scripts/verify_conservation.py ALIGNED.fasta SCORES.csv ACCESSION

Both input files live outside this repository and are never committed.  Records
are read as ``(first header token, sequence)``: the ``record.id`` Bio.SeqIO gave the
notebook, which matched ``ACCESSION`` as a substring of it.  Exits non-zero unless the Pearson r
between the ``mutability`` columns rounds to 1.000000 over *every* row (no rows
are dropped or excluded).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from bmcpore.conservation import conservation_table
except ImportError:  # not pip-installed: fall back to the source tree
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from bmcpore.conservation import conservation_table


def read_fasta(path: str) -> list[tuple[str, str]]:
    """Read ``(id, sequence)`` pairs; id is the first whitespace-delimited header
    token, which is what ``Bio.SeqIO`` exposes as ``record.id``."""
    records: list[tuple[str, str]] = []
    name, buf = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(buf)))
                name, buf = line[1:].split()[0], []
            elif name is not None:
                buf.append(line.strip())
    if name is not None:
        records.append((name, "".join(buf)))
    return records


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    fasta, csv, accession = argv
    records = read_fasta(fasta)
    port = conservation_table(records, accession)
    ref = pd.read_csv(csv, index_col="residue_num")

    print(f"sequences: {len(records)}   port rows: {len(port)}   csv rows: {len(ref)}")
    if not port.index.equals(ref.index):
        print("FAIL: residue_num index differs between port and committed table")
        return 1
    n_nan = int(port["mutability"].isna().sum())
    print(f"port mutability NaN rows: {n_nan}")
    if n_nan:
        print("FAIL: unobserved positions in the port; r is undefined. Not excluding rows.")
        return 1
    r = float(np.corrcoef(port["mutability"].to_numpy(float), ref["mutability"].to_numpy(float))[0, 1])
    print(f"Pearson r (mutability) = {r:.6f}")
    print(f"max |delta| mutability = {np.abs(port['mutability'] - ref['mutability']).max():.3e}")
    for col in ("msa_col", "n_sequences", "n_aa_types"):
        print(f"{col}: identical = {bool((port[col] == ref[col]).all())}")
    print(f"ref_aa: identical = {bool((port['ref_aa'] == ref['ref_aa']).all())}")
    shared = [c for c in ref.columns if c in port.columns and c not in ("ref_aa",)]
    worst = max(np.abs(port[c].astype(float) - ref[c].astype(float)).max() for c in shared)
    print(f"max |delta| over all {len(shared)} shared numeric columns = {worst:.3e}")
    return 0 if f"{r:.6f}" == "1.000000" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
