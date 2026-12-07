"""Acceptance check: reproduce a committed conservation table from its alignment.

Usage:
    python scripts/verify_conservation.py ALIGNED.fasta SCORES.csv ACCESSION

Both input files live outside this repository and are never committed.  Records
are read as ``(first header token, sequence)``: the ``record.id`` Bio.SeqIO gave the
notebook, which matched ``ACCESSION`` as a substring of it.

Exits non-zero unless, over *every* row (none dropped or excluded), ``mutability`` and every other shared float column
agree within atol 1e-12 and ``msa_col``, ``n_sequences``, ``n_aa_types`` and
``ref_aa`` are identical. Pearson r is printed but is not a gate (it is
invariant to shift and scale).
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


ATOL = 1e-12  # absolute tolerance for every float column; no relative slack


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
    # Pearson r is informative only: it is invariant under shift and scale, so
    # it cannot gate. The gates below can: they fail on any offset or rescale.
    r = float(np.corrcoef(port["mutability"].to_numpy(float), ref["mutability"].to_numpy(float))[0, 1])
    print(f"Pearson r (mutability) = {r:.6f}   (informative, not a gate)")
    failures: list[str] = []

    d_mut = float(np.abs(port["mutability"] - ref["mutability"]).max())
    print(f"max |delta| mutability = {d_mut:.3e}")
    if not np.allclose(port["mutability"].to_numpy(float), ref["mutability"].to_numpy(float),
                       atol=ATOL, rtol=0):
        failures.append(f"mutability differs by up to {d_mut:.3e} (atol {ATOL:g})")

    for col in ("msa_col", "n_sequences", "n_aa_types", "ref_aa"):
        same = bool(np.array_equal(port[col].to_numpy(), ref[col].to_numpy()))
        print(f"{col}: identical = {same}")
        if not same:
            failures.append(f"{col} not identical")

    shared = [c for c in ref.columns if c in port.columns and c != "ref_aa"]
    worst = max(np.abs(port[c].astype(float) - ref[c].astype(float)).max() for c in shared)
    print(f"max |delta| over all {len(shared)} shared numeric columns = {worst:.3e}")
    for c in shared:
        if not np.allclose(port[c].to_numpy(float), ref[c].to_numpy(float), atol=ATOL, rtol=0):
            failures.append(f"column {c} differs (atol {ATOL:g})")

    if failures:
        print("FAIL:")
        for f in failures:
            print("  -", f)
        return 1
    print("PASS: all gates satisfied")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
