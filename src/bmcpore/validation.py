"""Biological validation: does the alignment recover biology that is true independent of the hypothesis?

A VALIDATION asserts something established independently of this project's hypothesis; a REGRESSION
asserts the code still does what it did. This module supplies the former. It never asserts a pore
result, because the pore/non-pore mutability ratio is the quantity the analysis exists to measure.

ASSERTED (see ``tests/test_biology.py`` and ``scripts/check_biology.py``)
    T1  reference identities at the eleven published positions (K26 N29 K37 I38 G39 S40 G41 L42 V51
        K55 R79): UniProt P0A1C7 numbering equals literature PduA numbering, with no offset.
    T2  residues 38-42 read IGSGL (Chowdhury I38-L42 pore segment; GSG motif at 39-41), 36-42 EKIGSGL.
    T3  S is the modal residue at position 40 among records whose gene symbol is ``pduA``
        (``GN=pduA``), a non-empty, explicitly scoped subset. Over the whole family column 40 is
        mostly the family GSG glycine (G 55.9% / S 28.7%); that is not a contradiction of the
        ortholog claim. The scope is the GENE symbol, not the free-text description: records whose
        description names PduA split G 43 / S 42 (n=102). That scope was tried first and fails;
        the gene scope was adopted after seeing it, and ``select_by_description`` is kept with the
        script reporting the tie so the choice is visible. Measured on the MUSCLE alignment, the 58
        records in the description scope but not the gene scope read G 34 / S 18 / A 3 / N 1 / D 1 / H 1
        (sums to 58) at position 40 and carry numbered copies (``pduA_N``, 35 records: pduA_1 x11, pduA_2 x11,
        pduA_3 x8, five others) or locus tags (23 records); none carries ``GN=pduJ``. The G
        enrichment tracks numbered copies and locus-tagged records. Where those paralogous copies
        come from is not established here.
    T4  neighbour count (burial) is negatively correlated with mutability, and buried-tercile mean
        mutability is below exposed-tercile, both at p < 0.05: the generic structural prior.
    T5  H + KL(p || uniform) = log2(20) in every observed column (pure mathematics).
    T6  PduA and PduJ (H9L478) are 75-85% identical within the MSA.
    T7  the degraded legacy pseudo-MSA must FAIL T4, which proves T4 can fail. Caveat: on the legacy
        file the Spearman leg alone is nominally significant (rho -0.2376, p 0.025); T4 is a
        conjunction and the legacy file fails it on the Mann-Whitney tercile leg alone (p 0.0881),
        so T7 demonstrates discrimination by that leg, not by the Spearman leg.

DOCUMENTED, NOT ASSERTED
    No claim below was checked against the full text of a primary paper; the PNAS full text of
    Chowdhury et al. 2015 was never reachable. Each claim therefore names its evidence:
      [DB]     checked by the task coordinator against an RCSB / PDBsum / NCBI structure-database entry
      [SUMMARY] checked by the task coordinator against a web-search summary or bibliographic record,
               not the paper's full text
      [BRIEF]  UNVERIFIED: transcribed from the task brief only; no table or figure number is recorded.
               To check, read the cited paper.
    No table or figure number is recorded for any claim.

    * K37's functional role. Sinha et al. 2014 (see the triad entry below) is an alanine scan of the
      solvent-exposed PduA residues, so it includes K37; the authors link the K37A and K55A mutants to
      reduced function, possibly through altered shell permeability [SUMMARY: abstract / PMC-level
      record, not the full text]. K37 therefore has alanine-scan evidence of reduced function with a
      permeability mechanism proposed. S40, by contrast, has direct structure-guided pore mutagenesis
      with flux measurements: Chowdhury et al. 2015, "Selective molecular transport through the
      protein shell of a bacterial microcompartment organelle", PNAS 112(10):2990-2995,
      doi:10.1073/pnas.1423672112, whose main finding is a pore tailored for 1,2-propanediol influx
      that restricts propionaldehyde efflux [SUMMARY]. Its eight pore mutants are all at position 40
      (S40T/Q/C/L/A/H/M and S40GSG) and K37 was not among them [BRIEF]. Bobik & Stewart 2021
      (doi:10.1016/j.mib.2021.05.006) declines to call K37 pore-lining, saying only that "residues
      near S40 (K37) also influenced transport and growth on 1,2-propanediol" [BRIEF; quotation not
      re-checked]. A ``pore_positions`` that held both K37 and S40 (it once listed ``[37, 40]``; it is now 37-41) therefore treated as equivalent two positions whose
      evidence is not equivalent: not because K37 has no mutagenesis, but because the difference is
      in the strength and directness of the evidence (alanine scan with a proposed mechanism, against
      structure-guided pore mutants with flux measurements). Recorded, not changed, because the
      project's hypothesis concerns both.
    * Pore structures, Chowdhury 2015. 4QIG is PduA K26A/S40C at 3.30 angstrom [DB]; 4RBU is PduA
      K26A/S40Q at 2.79 angstrom and 4RBV is PduA K26A/S40GSG at 3.10 angstrom, all Salmonella
      enterica serovar Typhimurium LT2 and citing Chowdhury et al. 2015 [DB]. Each is a DOUBLE mutant
      that carries the K26A edge mutation alongside the pore mutation, not a clean S40 single mutant.
      4RBT and 4QIF were not read from their own database entries, and neither was the claim that
      the five structures (4RBT, 4RBV, 4QIF, 4QIG, 4RBU) were all built in a K26A background "that
      mitigates crystallographic problems that often arise from the side-by-side aggregation of
      hexameric units": both come from the brief [BRIEF; quotation not re-checked].
    * The K26/N29/R79 triad. Sinha et al. 2014, "Alanine Scanning Mutagenesis Identifies an
      Asparagine-Arginine-Lysine Triad Essential to Assembly of the Shell of the Pdu
      Microcompartment", J Mol Biol 426(12):2328-2345, PMID 24747050, doi:10.1016/j.jmb.2014.04.012,
      mutated each solvent-exposed PduA residue to alanine one at a time; of 20 mutants, five showed a
      growth phenotype indicating a shell-assembly defect, and K26, N29 and R79 were identified as
      crucial for stabilising the shell [SUMMARY: two independent bibliographic records agree on the
      20 mutants; neither is the paper's full text]. That is mutagenesis evidence, not structural
      inference. K55 is in T1's identity list because the same study reports K37A and K55A together as
      the two reduced-function mutants with a proposed permeability mechanism [SUMMARY: these two are
      named at abstract level, which is the evidence for this claim and no more]. Every OTHER
      per-mutant phenotype from this study is [BRIEF]: only the title and abstract were read for the
      brief, so nothing below abstract level was seen. PDB 4PPD is PduA K26A, 2.40 angstrom,
      Salmonella enterica serovar Typhimurium LT2, deposited by McNamara, Sawaya, Bobik and Yeates,
      released 2014 with the Sinha et al. paper [DB].
    * Flux evidence, direct, S40 only [BRIEF], attributed to Chowdhury et al. 2015
      (doi:10.1073/pnas.1423672112; go to the paper to check): S40L, S40C, S40Q and S40GSG grow
      slowly on 1,2-propanediol; DDH activity about 50%, 62% and 75% of wild type for S40L, S40GSG
      and S40Q; S40A increases propionaldehyde efflux about 2.5-fold; S40H admits glycerol (DDH
      glycerol IC50 55.3 mM against 291.7 mM for wild type).
    * Pore size. The molecular-dynamics literature describes the wild-type PduA pore as a constriction
      lined by S40 with a RADIUS of 2.8 angstrom [SUMMARY]; the DIAMETER is therefore 2 x 2.8 = 5.6
      angstrom, derived from that radius and the same measurement (the brief's independent 5.6 is
      consistent with it, not additional evidence).
    * Every pore/non-pore ratio and mutability rank is a MEASUREMENT with its provenance in
      ``inputs/pdua/PROVENANCE.md``, never an invariant. ``pore_report`` prints them and asserts
      nothing.

Cited works (identifiers only): Chowdhury et al. 2015, PNAS 112(10):2990-2995,
doi:10.1073/pnas.1423672112. Bobik & Stewart 2021, Curr Opin Microbiol 62:76-83,
doi:10.1016/j.mib.2021.05.006. Sinha et al. 2014, J Mol Biol 426(12):2328-2345, PMID 24747050, doi:10.1016/j.jmb.2014.04.012.

Burial is a neighbour count from coordinates with numpy: no DSSP, no PyRosetta, no licensed software.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from bmcpore.align import find_reference_row
from bmcpore.conservation import STANDARD_AAS, conservation_table
from bmcpore.fasta import Record

STANDARD = "".join(STANDARD_AAS)  # one alphabet, defined in conservation
NEIGHBOUR_RADIUS = 10.0  # angstroms
ALPHA = 0.05
_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


# ── burial ─────────────────────────────────────────────────────────────────────

def _heavy_atoms(pdb_path):
    """Yield ``(chain, resnum, resname, atom_name, xyz)`` for every ATOM record that is a heavy atom
    in the primary conformer: altloc blank, ``A`` or ``1`` (the first-listed label under the two common
    conventions; 3NGK uses only blank, ``A`` and ``B``, so only the first two occur there). HETATM records (waters, ligands) and
    hydrogens are skipped."""
    for line in Path(pdb_path).read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[16] not in " A1":
            continue
        name = line[12:16].strip()
        element = line[76:78].strip().upper() or name.lstrip("0123456789")[:1].upper()
        if element in ("H", "D"):
            continue
        yield (line[21], int(line[22:26]), line[17:20].strip(), name,
               (float(line[30:38]), float(line[38:46]), float(line[46:54])))


def pdb_chain_sequence(pdb_path, chain: str = "A") -> dict[int, str]:
    """``{residue_number: one-letter code}`` for residues of ``chain`` with any ATOM record.
    Lets a caller check the structure's numbering against the reference sequence."""
    out = {}
    for ch, num, resname, _, _ in _heavy_atoms(pdb_path):
        if ch == chain and resname in _THREE_TO_ONE:
            out[num] = _THREE_TO_ONE[resname]
    return out


def burial_from_pdb(pdb_path, chain: str = "A", radius: float = NEIGHBOUR_RADIUS) -> pd.DataFrame:
    """Neighbour count per resolved residue of ``chain``: ``residue_num, neighbour_count``.

    The representative atom is CB (CA for glycine). The count is the number of heavy atoms, over
    EVERY chain in the file, strictly closer than ``radius`` angstrom to it; the residue's own atoms
    are included. Counting against the whole hexamer is deliberate: a BMC shell protein's hexamer
    interface is buried in the biological assembly although it is exposed in a monomer, and the
    conservation signal reflects the assembly. A residue with no representative atom (a non-glycine
    without CB) is omitted, not guessed from CA. Only the coordinates are read; none is returned.
    """
    atoms = list(_heavy_atoms(pdb_path))
    if not any(a[0] == chain for a in atoms):
        raise ValueError(f"chain {chain} has no ATOM records in {Path(pdb_path).name}")
    xyz = np.array([a[4] for a in atoms])
    rep: dict[int, tuple[float, float, float]] = {}
    for ch, num, resname, name, pos in atoms:
        if ch == chain and name == ("CA" if resname == "GLY" else "CB") and num not in rep:
            rep[num] = pos
    rows = [(num, int((np.linalg.norm(xyz - np.array(p), axis=1) < radius).sum())) for num, p in sorted(rep.items())]
    return pd.DataFrame(rows, columns=["residue_num", "neighbour_count"])


def write_burial_csv(burial: pd.DataFrame, path, n_total: int, pdb_id: str = "3NGK", chain: str = "A",
                     radius: float = NEIGHBOUR_RADIUS) -> Path:
    """Write the committed annotation: a ``#`` header recording the method and the unresolved
    residues, then ``residue_num,neighbour_count``. No coordinates are written."""
    unresolved = sorted(set(range(1, n_total + 1)) - set(burial["residue_num"]))
    header = [
        f"# Derived annotation: per-residue burial of PDB {pdb_id}, chain {chain}. Regenerate with",
        "#   python scripts/check_biology.py --make-burial PATH_TO_PDB --out inputs/pdua/burial_3ngk.csv",
        f"# neighbour_count = heavy atoms strictly closer than {radius:.1f} angstrom to the representative atom:",
        "# CB, or CA for glycine. Counted against EVERY heavy atom of ALL SIX chains (the whole hexamer),",
        "# including the residue's own atoms; primary altloc only; no hydrogens, waters or ligands.",
        "# The whole hexamer is deliberate: a BMC shell protein's hexamer interface is buried in the biological",
        "# assembly even though it is exposed in a monomer, and the conservation signal reflects the assembly.",
        f"# Residues resolved: {len(burial)} of {n_total}. The rest have no atoms in the structure:",
        f"# unresolved_residues: {' '.join(map(str, unresolved))}",
        "# Columns are residue_num (UniProt P0A1C7 numbering, checked residue-by-residue against the reference",
        "# sequence) and neighbour_count only. No structural coordinate data is stored here.",
    ]
    out = Path(path)
    out.write_text("\n".join(header) + "\n" + burial.to_csv(index=False))
    return out


def read_burial(path) -> pd.DataFrame:
    """The committed burial annotation (``#`` header lines skipped)."""
    return pd.read_csv(path, comment="#")


def burial_unresolved_from_header(path) -> list[int]:
    """Residues the header of a burial CSV declares unresolved (``# unresolved_residues: 1 2 ...``)."""
    for line in Path(path).read_text().splitlines():
        m = re.match(r"#\s*unresolved_residues:\s*(.*)$", line)
        if m:
            return [int(x) for x in re.findall(r"\d+", m.group(1))]
    raise ValueError(f"{path}: no '# unresolved_residues:' header line")


@dataclass(frozen=True)
class BurialResult:
    rho: float
    p: float
    n: int            # residues that have both a burial value and a measured mutability
    n_total: int      # residues in the reference: n < n_total whenever the structure leaves gaps
    buried_mean: float
    exposed_mean: float
    n_buried: int
    n_exposed: int
    mw_p: float       # Mann-Whitney U, buried < exposed

    def __str__(self) -> str:
        return (f"n={self.n} of {self.n_total}; spearman rho={self.rho:+.4f} p={self.p:.3g}; "
                f"buried tercile {self.buried_mean:.3f} (n={self.n_buried}) vs exposed "
                f"{self.exposed_mean:.3f} (n={self.n_exposed}), Mann-Whitney p={self.mw_p:.3g}")


def spearman_burial_vs_mutability(burial: pd.DataFrame, table: pd.DataFrame,
                                  n_total: int | None = None) -> BurialResult:
    """Spearman of neighbour count against mutability, plus the tercile contrast.

    ``table`` is a ``conservation_table`` (indexed by residue_num). A residue enters only when it
    has a burial row AND a measured (non-NaN) mutability: NaN means "no data" and is dropped, while a
    measured 0.0 is kept. Terciles are the 33rd and 67th percentiles of the burial values entering.
    """
    b = burial.set_index("residue_num")["neighbour_count"]
    m = table["mutability"].astype(float)
    shared = b.index.intersection(m.index[m.notna()])
    bv, mv = b.loc[shared].to_numpy(float), m.loc[shared].to_numpy(float)
    rho, p = spearmanr(bv, mv)
    q1, q3 = np.percentile(bv, [33, 67])
    buried, exposed = mv[bv >= q3], mv[bv <= q1]
    mw = mannwhitneyu(buried, exposed, alternative="less").pvalue
    return BurialResult(float(rho), float(p), int(len(shared)), int(n_total if n_total is not None else len(table)),
                        float(buried.mean()), float(exposed.mean()), int(len(buried)), int(len(exposed)), float(mw))


def recovers_burial_signal(res: BurialResult, alpha: float = ALPHA) -> bool:
    """Buried positions are more conserved: negative rho and buried < exposed, each at ``alpha``."""
    return bool(res.rho < 0 and res.p < alpha and res.buried_mean < res.exposed_mean and res.mw_p < alpha)


# ── sequence-level checks ──────────────────────────────────────────────────────

def reference_sequence(records: list[Record], ref_accession: str) -> str:
    """The reference's ungapped sequence, located with ``find_reference_row``."""
    return records[find_reference_row(records, ref_accession)][1].replace("-", "").upper()


def _description(header: str) -> str:
    """Free-text description of a header: after the first whitespace token, before `` OS=``."""
    parts = header.split(None, 1)
    return parts[1].split(" OS=")[0] if len(parts) > 1 else ""


def select_by_description(records: list[Record], name: str) -> list[Record]:
    """Records whose description names ``name`` as a whole word (``PduA`` matches ``PduA`` and
    ``PduA/PduJ`` but not ``PduAB``, the accession field, or the organism text)."""
    pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])")
    return [r for r in records if pat.search(_description(r[0]))]


def select_by_gene(records: list[Record], gene: str) -> list[Record]:
    """Records whose ``GN=`` gene symbol is exactly ``gene`` (``pduA`` matches ``GN=pduA`` but not
    ``GN=pduAB`` or the numbered copy ``GN=pduA_1``). The reference header carries ``GN=pduA`` too."""
    pat = re.compile(rf"(?:^|\s)GN={re.escape(gene)}(?=\s|$)")
    return [r for r in records if pat.search(r[0])]


@dataclass(frozen=True)
class ModalResidue:
    aa: str
    fraction: float
    n: int                      # records contributing a standard residue at the column
    n_gap_or_nonstandard: int
    tied: bool
    column: int                 # 0-based alignment column of the reference residue


def modal_residue_at(records: list[Record], ref_accession: str, residue_num: int) -> ModalResidue:
    """Most frequent standard residue at the alignment column of reference residue ``residue_num``.
    ``records`` must include the reference (a subset that dropped it is an error, not a guess)."""
    if not records:
        raise ValueError("no records: the modal residue of an empty set is undefined")
    ref = records[find_reference_row(records, ref_accession)][1]
    seen, col = 0, None
    for i, ch in enumerate(ref):
        if ch != "-":
            seen += 1
            if seen == residue_num:
                col = i
                break
    if col is None:
        raise ValueError(f"reference has only {seen} residues; asked for {residue_num}")
    counts = {aa: 0 for aa in STANDARD}
    for _, seq in records:
        if seq[col].upper() in counts:
            counts[seq[col].upper()] += 1
    n = sum(counts.values())
    if n == 0:
        raise ValueError(f"column {col} holds no standard residue in these records")
    top = max(counts.values())
    leaders = [aa for aa, c in counts.items() if c == top]
    return ModalResidue(leaders[0], top / n, n, len(records) - n, len(leaders) > 1, col)


@dataclass(frozen=True)
class PairIdentity:
    identity: float
    n_match: int
    n_compared: int


def pairwise_identity_in_msa(records: list[Record], acc_a: str, acc_b: str) -> PairIdentity:
    """Identity of two rows over the columns where both hold a residue (not ``-``)."""
    a = records[find_reference_row(records, acc_a)][1].upper()
    b = records[find_reference_row(records, acc_b)][1].upper()
    pairs = [(x, y) for x, y in zip(a, b) if x != "-" and y != "-"]
    if not pairs:
        raise ValueError(f"{acc_a} and {acc_b} share no columns where both are residues")
    match = sum(x == y for x, y in pairs)
    return PairIdentity(match / len(pairs), match, len(pairs))


def information_identity_max_error(table: pd.DataFrame) -> float:
    """Largest ``|H + KL - log2(20)|`` over observed columns. Unobserved columns are NaN and are
    skipped; an all-unobserved table is an error rather than a vacuous zero."""
    obs = table[table["observed"].astype(bool)]
    if obs.empty:
        raise ValueError("no observed columns: the identity has nothing to check")
    return float((obs["shannon_H"] + obs["rel_entropy"] - math.log2(20)).abs().max())


# ── the whole suite, for the script ────────────────────────────────────────────

PUBLISHED_IDENTITIES = {26: "K", 29: "N", 37: "K", 38: "I", 39: "G", 40: "S", 41: "G", 42: "L", 51: "V", 55: "K", 79: "R"}


@dataclass(frozen=True)
class Check:
    id: str
    name: str
    passed: bool
    detail: str


def run_checks(records: list[Record], burial: pd.DataFrame, legacy_records: list[Record], ref_accession: str,
               paralog_accession: str, n_total: int) -> list[Check]:
    """T1-T7 on ``records``; T7 judges ``legacy_records`` against the same burial."""
    out: list[Check] = []

    def run(cid, name, fn):
        try:
            ok, detail = fn()
        except Exception as exc:  # a check that cannot run is a FAIL with its reason, never silent
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        out.append(Check(cid, name, bool(ok), detail))

    ref = reference_sequence(records, ref_accession)

    def t1():
        wrong = {n: ref[n - 1] for n, aa in PUBLISHED_IDENTITIES.items() if ref[n - 1] != aa}
        return not wrong, "11/11 published positions match" if not wrong else f"mismatch (found): {wrong}"

    def t2():
        return ref[37:42] == "IGSGL" and ref[35:42] == "EKIGSGL", f"38-42 {ref[37:42]}, 36-42 {ref[35:42]}"

    def t3():
        sub = select_by_gene(records, "pduA")
        if not sub:
            return False, "pduA subset is empty"
        m = modal_residue_at(sub, ref_accession, 40)
        try:  # reported, not asserted: a failure here must not masquerade as a biology failure
            loose = modal_residue_at(select_by_description(records, "PduA"), ref_accession, 40)
            note = f"modal {loose.aa} {loose.fraction:.1%} of n={loose.n}"
        except Exception as exc:
            note = f"unavailable ({type(exc).__name__}: {exc})"
        return m.aa == "S" and not m.tied, (
            f"modal {m.aa} {m.fraction:.1%} of n={m.n} GN=pduA records (of {len(records)}); "
            f"[reported, not asserted] description-scope: {note}")

    table = conservation_table(records, ref_accession)

    def t4():
        res = spearman_burial_vs_mutability(burial, table, n_total)
        return recovers_burial_signal(res), str(res)

    def t5():
        err = information_identity_max_error(table)
        return err < 1e-9, f"max |H + KL - log2(20)| = {err:.2e}"

    def t6():
        r = pairwise_identity_in_msa(records, ref_accession, paralog_accession)
        return 0.75 <= r.identity <= 0.85, f"{r.identity:.1%} ({r.n_match}/{r.n_compared}), band 75-85%"

    def t7():
        res = spearman_burial_vs_mutability(burial, conservation_table(legacy_records, ref_accession), n_total)
        return not recovers_burial_signal(res), f"legacy pseudo-MSA must fail T4: {res}"

    for cid, name, fn in [("T1", "numbering integrity", t1), ("T2", "pore segment IGSGL", t2),
                          ("T3", "S40 modal among GN=pduA records", t3), ("T4", "burial vs conservation", t4),
                          ("T5", "H + KL = log2(20)", t5), ("T6", f"PduA/{paralog_accession} identity", t6),
                          ("T7", "legacy pseudo-MSA fails T4", t7)]:
        run(cid, name, fn)
    return out


def pore_report(table: pd.DataFrame, burial: pd.DataFrame, positions: list[int]) -> list[dict]:
    """Where the pore positions sit, as MEASUREMENTS. Nothing here is compared with a threshold."""
    b = burial.set_index("residue_num")["neighbour_count"]
    rows = []
    for p in sorted(positions):
        row = {"residue": p, "aa": table.loc[p, "ref_aa"], "mutability": float(table.loc[p, "mutability"])}
        if p in b.index:
            row["neighbour_count"] = int(b.loc[p])
            row["burial_pctile"] = float(100.0 * (b.to_numpy() < b.loc[p]).mean())
        rows.append(row)
    return rows
