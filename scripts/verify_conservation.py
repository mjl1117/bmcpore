"""Port-fidelity check: does ``bmcpore.conservation`` compute what the notebook computed?

Usage:
    python scripts/verify_conservation.py ALIGNED.fasta SCORES.csv ACCESSION

The intended input is ``inputs/pdua/aligned_legacy_pseudomsa.fasta``, the alignment the
notebook's committed conservation table was computed from (see ``inputs/pdua/PROVENANCE.md``).
That alignment is the pairwise fallback pseudo-MSA, not a real multiple alignment, so passing
here proves "this code computes what the notebook computed", NOT "these are the right
numbers". The scientific alignment is ``inputs/pdua/aligned_muscle5.fasta``.

The script will refuse to run (exit 2) on ``aligned_muscle5.fasta``, on any file whose name
contains ``muscle``, or on any copy of that file: the committed CSV was computed from the
pseudo-MSA, so comparing it against a MUSCLE alignment is meaningless.

Both input files live outside this repository's tracked tree except the legacy alignment.
Records are read as ``(first header token, sequence)``: the ``record.id`` Bio.SeqIO gave the
notebook, which matched ``ACCESSION`` as a substring of it.

Exits non-zero unless, over *every* row (none dropped or excluded), ``mutability`` and every other shared float column
agree within atol 1e-12 and ``msa_col``, ``n_sequences``, ``n_aa_types`` and
``ref_aa`` are identical. Pearson r is printed but is not a gate (it is
invariant to shift and scale).
"""
from __future__ import annotations

import hashlib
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


MUSCLE_ALIGNMENT = Path(__file__).resolve().parents[1] / "inputs" / "pdua" / "aligned_muscle5.fasta"
LEGACY_NAME = "aligned_legacy_pseudomsa.fasta"


def refusal(fasta: str) -> str | None:
    """Return the reason this alignment must not be compared with the committed CSV, else ``None``.

    Refuses by file name (anything containing ``muscle``) and by content (a byte-identical copy
    of the committed MUSCLE alignment), so renaming the file does not get around it.
    """
    path = Path(fasta)
    by_name = "muscle" in path.name.lower()
    by_content = False
    if MUSCLE_ALIGNMENT.exists() and path.is_file():
        by_content = hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(MUSCLE_ALIGNMENT.read_bytes()).digest()
    if not (by_name or by_content):
        return None
    return (
        f"REFUSING to run on {path.name}: it is (or is named like) the MUSCLE alignment.\n"
        "The committed conservation CSV was computed from the legacy pairwise pseudo-MSA, so a comparison\n"
        "against a MUSCLE alignment is meaningless: it would report a large difference that says nothing\n"
        "about whether the port is faithful. This script only proves the port reproduces the notebook.\n"
        f"Use inputs/pdua/{LEGACY_NAME} instead. (The scientific alignment is aligned_muscle5.fasta; its\n"
        "scores come from bmcpore.conservation and have no committed table to compare with.)"
    )


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    fasta, csv, accession = argv
    why = refusal(fasta)
    if why:
        print(why)
        return 2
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
