"""Run the biological validation suite on an alignment and print a PASS/FAIL table.

Usage:
    python scripts/check_biology.py [--alignment FASTA] [--burial CSV] [--config YAML]
                                    [--legacy FASTA] [--paralog ACCESSION]
    python scripts/check_biology.py --make-burial PDB --out CSV      # regenerate the burial annotation

Defaults are the committed files: the canonical MUSCLE alignment ``inputs/pdua/aligned_muscle5.fasta``,
``inputs/pdua/burial_3ngk.csv``, ``configs/pdua.yaml`` and the legacy pseudo-MSA as the T7 control.
Run it on either committed alignment: T4 passes on the MUSCLE alignment and fails on the legacy one,
and T7 (the legacy pseudo-MSA must fail T4) passes on both. Exit status is 1 if any check fails.

The checks are T1-T7 of ``bmcpore.validation``. The pore positions from the config are then REPORTED
-- burial and mutability -- and nothing about them is asserted: those numbers are the measurement the
analysis exists to make, so judging them here would impose the conclusion.

``--make-burial`` is the only mode that reads a structure. The PDB is outside the repository and is
named on the command line with no default; only the derived ``residue_num, neighbour_count`` table is
written, so no coordinates enter version control.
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

from bmcpore import validation as V  # noqa: E402
from bmcpore.align import find_reference_row  # noqa: E402
from bmcpore.config import load_config  # noqa: E402
from bmcpore.conservation import conservation_table  # noqa: E402
from bmcpore.fasta import read_fasta  # noqa: E402

INPUTS = ROOT / "inputs" / "pdua"
DEFAULT_ALIGNMENT = INPUTS / "aligned_muscle5.fasta"
DEFAULT_LEGACY = INPUTS / "aligned_legacy_pseudomsa.fasta"
DEFAULT_BURIAL = INPUTS / "burial_3ngk.csv"
DEFAULT_CONFIG = ROOT / "configs" / "pdua.yaml"
DEFAULT_PARALOG = "H9L478"  # PduJ


def make_burial(pdb: Path, out: Path, cfg, alignment: Path = DEFAULT_ALIGNMENT) -> int:
    records = read_fasta(alignment)
    ref = V.reference_sequence(records, cfg.protein.uniprot)
    seq = V.pdb_chain_sequence(pdb, "A")
    wrong = {}
    for n, aa in seq.items():
        if not 1 <= n <= len(ref):
            wrong[n] = f"structure {aa}, but the reference has only residues 1-{len(ref)}"
        elif ref[n - 1] != aa:
            wrong[n] = f"structure {aa}, reference {ref[n - 1]}"
    if wrong:
        print("refusing to write: the structure's numbering disagrees with the reference: "
              + "; ".join(f"residue {n}: {msg}" for n, msg in sorted(wrong.items())), file=sys.stderr)
        return 1
    df = V.burial_from_pdb(pdb, "A")
    V.write_burial_csv(df, out, n_total=len(ref))
    print(f"wrote {out}: {len(df)} of {len(ref)} residues; numbering checked against the reference")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--alignment", type=Path, default=DEFAULT_ALIGNMENT)
    ap.add_argument("--burial", type=Path, default=DEFAULT_BURIAL)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--legacy", type=Path, default=DEFAULT_LEGACY, help="T7 control: must fail T4")
    ap.add_argument("--paralog", default=DEFAULT_PARALOG, help="accession for T6 (default: PduJ)")
    ap.add_argument("--make-burial", type=Path, metavar="PDB", help="regenerate the burial CSV from this structure")
    ap.add_argument("--out", type=Path, help="with --make-burial: where to write the CSV")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.make_burial:
        if not args.out:
            ap.error("--make-burial requires --out")
        return make_burial(args.make_burial, args.out, cfg, args.alignment)

    records = read_fasta(args.alignment)
    burial = V.read_burial(args.burial)
    checks = V.run_checks(records, burial, read_fasta(args.legacy), cfg.protein.uniprot, args.paralog,
                          cfg.protein.length)
    print(f"alignment: {args.alignment.name}  ({len(records)} sequences x {len(records[0][1])} columns, "
          f"reference at row {find_reference_row(records, cfg.protein.uniprot)})")
    for c in checks:
        print(f"{c.id}  {'PASS' if c.passed else 'FAIL'}  {c.name}")
        print(f"        {c.detail}")

    table = conservation_table(records, cfg.protein.uniprot)
    print()
    for r in V.pore_report(table, burial, cfg.pore_positions):
        extra = (f"neighbour_count {r['neighbour_count']} ({r['burial_pctile']:.0f}th pctile burial), "
                 if "neighbour_count" in r else "no burial value, ")
        print(f"[reported, not asserted] residue {r['aa']}{r['residue']}: {extra}mutability {r['mutability']:.4f}")
    failed = [c.id for c in checks if not c.passed]
    print(f"\n{len(checks) - len(failed)} of {len(checks)} checks passed" + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
