"""The biological validation suite.

A VALIDATION test asserts something true independently of this project's hypothesis. A REGRESSION
test asserts the code still does what it did. This file is the former. Seven biology tests (T1-T7,
named in their docstrings) run on the committed alignments and the committed burial annotation;
below them sit unit tests that check the *machinery* the biology tests rely on, on toy inputs whose
answer is computable by hand, because a validation that cannot fail proves nothing.

Deliberately NOT asserted anywhere in this file, because each is a measurement the analysis exists
to make and asserting it would impose the conclusion: the pore/non-pore mutability ratio, the
mutability rank of K37 or S40, any frustration claim. The pore-related checks below assert only
residue IDENTITY (K37 is a lysine) and the pduA-gene-ortholog consensus at 40, both published facts.
"""
import math
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from bmcpore import validation as V
from bmcpore.align import ReferenceNotFound
from bmcpore.config import load_config
from bmcpore.conservation import conservation_table
from bmcpore.fasta import read_fasta

from .conftest import CONFIGS, ROOT

INPUTS = ROOT / "inputs" / "pdua"
CANONICAL = INPUTS / "aligned_muscle5.fasta"
LEGACY = INPUTS / "aligned_legacy_pseudomsa.fasta"
BURIAL = INPUTS / "burial_3ngk.csv"
SCRIPT = ROOT / "scripts" / "check_biology.py"
PDUJ = "H9L478"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIGS / "pdua.yaml")


@pytest.fixture(scope="module")
def records():
    return read_fasta(CANONICAL)


@pytest.fixture(scope="module")
def table(records, cfg):
    return conservation_table(records, cfg.protein.uniprot)


@pytest.fixture(scope="module")
def burial():
    return V.read_burial(BURIAL)


@pytest.fixture(scope="module")
def legacy_records():
    return read_fasta(LEGACY)


# ── T1-T3: sequence-level facts from the literature ──────────────────────────────

PUBLISHED = {26: "K", 29: "N", 37: "K", 38: "I", 39: "G", 40: "S", 41: "G", 42: "L", 51: "V", 55: "K", 79: "R"}


def test_T1_numbering_integrity_at_the_eleven_published_positions(records, table, cfg):
    """UniProt P0A1C7 numbering equals literature PduA numbering, with no offset. Asserts residue
    IDENTITY only; K37's identity is not a claim about K37's function."""
    assert len(PUBLISHED) == 11
    ref = V.reference_sequence(records, cfg.protein.uniprot)
    wrong = {n: (aa, ref[n - 1]) for n, aa in PUBLISHED.items() if ref[n - 1] != aa}
    assert not wrong, f"position -> (published, found): {wrong}"
    # the table the pipeline scores from must use the same coordinate frame
    assert {n: table.loc[n, "ref_aa"] for n in PUBLISHED} == PUBLISHED


def test_T2_pore_segment_reads_IGSGL(records, cfg):
    """Chowdhury 2015: the I38-L42 pore segment, GSG motif at 39-41; 36-42 reads EKIGSGL."""
    ref = V.reference_sequence(records, cfg.protein.uniprot)
    assert ref[37:42] == "IGSGL"  # residues 38-42
    assert ref[35:42] == "EKIGSGL"  # residues 36-42


def test_T3_S40_is_the_modal_residue_among_pduA_gene_records(records, cfg):
    """The published claim concerns PduA ORTHOLOGS. The scope is the gene symbol (GN=pduA) and is
    asserted non-empty: a modal-residue test over an empty subset passes vacuously. (The free-text
    description is a worse scope: the 58 records it adds beyond GN=pduA are numbered copies
    (pduA_N, 35) or locus-tagged records (23), none GN=pduJ, and read G 34 / S 18 / A 3 / N 1 / D 1 /
    H 1 at position 40. Order of discovery: the description scope was tried FIRST and fails (G 43 /
    S 42, n=102); the gene scope was adopted after seeing that, so it is a post hoc choice.)"""
    pdua = V.select_by_gene(records, "pduA")
    assert len(pdua) > 0, "the pduA subset is empty: the test would pass vacuously"
    assert len(pdua) < 0.25 * len(records), "the subset has grown to the whole family: scope was lost"
    modal = V.modal_residue_at(pdua, cfg.protein.uniprot, 40)
    assert modal.aa == "S" and not modal.tied, modal
    assert modal.n > 50  # an ortholog claim needs orthologs, not a handful of rows


def test_T3_description_scope_is_reported_but_not_asserted(records, cfg):
    """Scope documentation, not a pin on the split: the description-named set is non-empty and is a
    different set from the gene-named one, which is why T3 does not use it. No claim about its mode."""
    by_desc = V.select_by_description(records, "PduA")
    assert len(by_desc) > 0
    gene = {h for h, _ in V.select_by_gene(records, "pduA")}
    assert {h for h, _ in by_desc} != gene
    extra = [r for r in by_desc if r[0] not in gene]
    assert extra and not any("GN=pduJ" in h for h, _ in extra)  # the remainder is not PduJ-annotated
    # a measurement, not the hypothesis: the remainder is G-enriched, which is why it is not the scope
    col = V.modal_residue_at(records, cfg.protein.uniprot, 40).column
    from collections import Counter
    c = Counter(s[col] for _, s in extra)
    assert c["G"] > c["S"]


def test_T3_scope_matters_the_family_wide_mode_is_not_S(records, cfg):
    """Why T3 needs its subset: over the whole family column 40 is the family GSG glycine, which is
    not a contradiction of the ortholog claim. If this ever flips, T3 has stopped discriminating."""
    assert V.modal_residue_at(records, cfg.protein.uniprot, 40).aa != "S"


# ── T4: burial versus conservation ──────────────────────────────────────────────

def test_T4_buried_positions_are_more_conserved_than_exposed(table, burial, cfg):
    """The generic structural prior: substitutions in a packed core are more often destabilising.
    Independent of the pore hypothesis. n is stated, not implied: only residues resolved in chain A
    of 3NGK have a burial value."""
    res = V.spearman_burial_vs_mutability(burial, table)
    n_total = cfg.protein.length
    # state n: this test covers the resolved residues, not all of them
    assert res.n_total == n_total == 94
    assert res.n == 89, f"T4 covers n={res.n} of {n_total} residues"
    assert res.n < res.n_total
    assert res.rho < 0 and res.p < 0.05, res
    assert res.buried_mean < res.exposed_mean and res.mw_p < 0.05, res
    assert V.recovers_burial_signal(res)


def test_T4_n_equals_resolved_residues_with_data_and_the_five_gaps_are_documented(burial, table):
    """The 94 - 89 = 5 shortfall is accounted for in the file header, not silent."""
    unresolved = V.burial_unresolved_from_header(BURIAL)
    assert len(unresolved) == 5
    assert set(burial["residue_num"]) | set(unresolved) == set(range(1, 95))
    assert not set(burial["residue_num"]) & set(unresolved)
    assert set(burial.columns) == {"residue_num", "neighbour_count"}, "no coordinates in the committed file"


def test_burial_csv_carries_no_coordinates_and_documents_its_counting():
    head = "".join(ln for ln in BURIAL.read_text().splitlines(True) if ln.startswith("#"))
    for must in ("hexamer", "10.0", "CB", "glycine", "unresolved"):
        assert must in head, must
    assert not re.search(r"/(Users|home|private|tmp)/", BURIAL.read_text())
    assert not re.search(r"^(ATOM|HETATM)", BURIAL.read_text(), re.M)


# ── T5: information-theoretic invariant ─────────────────────────────────────────

def test_T5_entropy_plus_relative_entropy_is_log2_20_in_every_column(table):
    """H + KL(p || uniform) = log2(20) for any distribution over 20 states. Pure mathematics: it
    catches sign errors and log-base errors, with no reference to any protein."""
    obs = table[table["observed"].astype(bool)]
    assert len(obs) == len(table) == 94
    resid = (obs["shannon_H"] + obs["rel_entropy"] - math.log2(20)).abs()
    assert resid.max() < 1e-9, resid.idxmax()
    assert V.information_identity_max_error(table) < 1e-9


def test_T5_identity_fails_on_a_wrong_log_base_or_sign(table):
    bad_sign = table.copy()
    bad_sign["rel_entropy"] = -bad_sign["rel_entropy"]
    assert V.information_identity_max_error(bad_sign) > 1.0
    bad_base = table.copy()
    bad_base["shannon_H"] = bad_base["shannon_H"] * math.log(2)  # nats mislabelled as bits
    assert V.information_identity_max_error(bad_base) > 0.1


def test_T5_unobserved_columns_are_skipped_not_counted_as_satisfying_the_identity():
    t = pd.DataFrame({"shannon_H": [0.0, np.nan], "rel_entropy": [math.log2(20), np.nan],
                      "observed": [True, False]})
    assert V.information_identity_max_error(t) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="no observed"):
        V.information_identity_max_error(t.assign(observed=False))


# ── T6: ortholog sanity ─────────────────────────────────────────────────────────

def test_T6_PduA_and_PduJ_are_75_to_85_percent_identical_in_the_msa(records, cfg):
    """A band, not a point: it guards alignment integrity, not a specific value."""
    ident = V.pairwise_identity_in_msa(records, cfg.protein.uniprot, PDUJ)
    assert ident.n_compared > 80, ident  # most of a 94-residue protein is aligned between them
    assert 0.75 <= ident.identity <= 0.85, ident


def test_T6_a_scrambled_alignment_falls_outside_the_band(records, cfg):
    """The band can fail: shift PduJ by one column and identity collapses."""
    row_j = [i for i, (h, _) in enumerate(records) if h.split()[0].split("|")[1:2] == [PDUJ]][0]
    h, s = records[row_j]
    shifted = list(records)
    shifted[row_j] = (h, "-" + s[:-1])
    ident = V.pairwise_identity_in_msa(shifted, cfg.protein.uniprot, PDUJ)
    assert not 0.75 <= ident.identity <= 0.85, ident


# ── T7: discrimination, pinned ──────────────────────────────────────────────────

def test_T7_the_legacy_pseudo_MSA_fails_T4_so_T4_discriminates(legacy_records, burial, cfg):
    """The pairwise pseudo-MSA (124 columns) does not show buried < exposed at p < 0.05. This documents
    the defect as a property of the artifact and proves T4 does not pass on whatever it is given."""
    t = conservation_table(legacy_records, cfg.protein.uniprot)
    res = V.spearman_burial_vs_mutability(burial, t)
    assert res.n == 89, res  # same n as T4: the comparison differs by alignment only
    assert res.rho < 0  # the sign is right on the legacy file too
    # The leg that fails is the tercile contrast. The Spearman leg alone does NOT discriminate: the
    # legacy rho is nominally significant, so T4 is a conjunction and T7 pins the Mann-Whitney leg.
    assert res.mw_p >= 0.05, res
    assert not V.recovers_burial_signal(res)


def test_T4_and_T7_differ_only_in_the_alignment(table, burial, legacy_records, cfg):
    good = V.spearman_burial_vs_mutability(burial, table)
    bad = V.spearman_burial_vs_mutability(burial, conservation_table(legacy_records, cfg.protein.uniprot))
    assert (good.n, good.n_total) == (bad.n, bad.n_total)
    assert V.recovers_burial_signal(good) and not V.recovers_burial_signal(bad)


# ── machinery: burial_from_pdb ───────────────────────────────────────────────────

def _atom(serial, name, res, chain, num, xyz, alt=" ", el=None, rec="ATOM"):
    el = el or name.strip()[0]
    return (f"{rec:<6}{serial:>5} {name:<4}{alt}{res:>3} {chain}{num:>4}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {el:>2}")


def _write(tmp_path, lines):
    p = tmp_path / "t.pdb"
    p.write_text("\n".join(lines) + "\nEND\n")
    return p


def test_burial_counts_every_heavy_atom_of_every_chain_strictly_inside_the_radius(tmp_path):
    lines = [
        _atom(1, "CA", "ALA", "A", 1, (0, 0, 0)),
        _atom(2, "CB", "ALA", "A", 1, (1, 0, 0)),             # representative; counts itself
        _atom(3, "CA", "GLY", "A", 2, (50, 0, 0)),            # glycine: CA is representative
        _atom(4, "C", "ALA", "B", 1, (1, 9.99, 0)),           # other chain, inside
        _atom(5, "C", "ALA", "C", 1, (1, 10.01, 0)),          # other chain, outside
        _atom(6, "C", "ALA", "B", 2, (1, 10.0, 0)),           # exactly on the radius: not counted
        _atom(7, "H", "ALA", "B", 3, (1, 1, 0), el="H"),      # hydrogen: not counted
        _atom(8, "O", "HOH", "B", 4, (1, 2, 0), rec="HETATM"),  # water: not counted
        _atom(9, "N", "ALA", "B", 5, (1, 3, 0), alt="B"),     # altloc B: not counted
        _atom(10, "N", "ALA", "B", 6, (1, 4, 0), alt="A"),    # altloc A: counted
    ]
    df = V.burial_from_pdb(_write(tmp_path, lines), chain="A", radius=10.0)
    got = dict(zip(df["residue_num"], df["neighbour_count"]))
    # atoms within 10 A of (1,0,0): CA(1), CB itself, B1 (9.99), B6 altloc A -> 4
    assert got[1] == 4
    assert got[2] == 1  # only its own CA; nothing within 10 A of (50,0,0)
    assert list(df.columns) == ["residue_num", "neighbour_count"]


def test_burial_reports_a_residue_with_no_cb_as_unresolved_not_as_a_guess(tmp_path):
    lines = [_atom(1, "CA", "ALA", "A", 1, (0, 0, 0)),  # non-glycine, no CB
             _atom(2, "CA", "GLY", "A", 2, (3, 0, 0))]
    df = V.burial_from_pdb(_write(tmp_path, lines), chain="A")
    assert list(df["residue_num"]) == [2]


def test_burial_rejects_a_chain_that_is_absent(tmp_path):
    with pytest.raises(ValueError, match="chain Z"):
        V.burial_from_pdb(_write(tmp_path, [_atom(1, "CA", "GLY", "A", 1, (0, 0, 0))]), chain="Z")


def test_pdb_residue_names_are_exposed_so_numbering_can_be_checked_against_the_reference(tmp_path):
    lines = [_atom(1, "CA", "GLY", "A", 5, (0, 0, 0)), _atom(2, "CA", "SER", "A", 6, (3, 0, 0))]
    assert V.pdb_chain_sequence(_write(tmp_path, lines), "A") == {5: "G", 6: "S"}


# ── machinery: spearman / verdict ─────────────────────────────────────────────────

def _toy_table(mut):
    return pd.DataFrame({"mutability": mut}, index=pd.Index(range(1, len(mut) + 1), name="residue_num"))


def _toy_burial(counts):
    return pd.DataFrame({"residue_num": range(1, len(counts) + 1), "neighbour_count": counts})


def test_spearman_recovers_a_planted_negative_relationship_and_its_n():
    mut = [0.9 - 0.02 * i for i in range(30)]
    b = list(range(30))  # more buried -> less mutable, perfectly
    res = V.spearman_burial_vs_mutability(_toy_burial(b), _toy_table(mut), n_total=30)
    assert res.rho == pytest.approx(-1.0) and res.p < 1e-6
    assert (res.n, res.n_total) == (30, 30)
    assert res.buried_mean < res.exposed_mean and res.mw_p < 0.05
    assert V.recovers_burial_signal(res)


def test_spearman_refuses_the_wrong_sign():
    mut = [0.1 + 0.02 * i for i in range(30)]  # buried positions MORE mutable
    res = V.spearman_burial_vs_mutability(_toy_burial(list(range(30))), _toy_table(mut), n_total=30)
    assert res.rho == pytest.approx(1.0)
    assert not V.recovers_burial_signal(res)


def test_spearman_drops_nan_mutability_and_reports_the_smaller_n():
    mut = [0.9 - 0.02 * i for i in range(30)]
    mut[3] = float("nan")  # "no data", not a measured zero
    res = V.spearman_burial_vs_mutability(_toy_burial(list(range(30))), _toy_table(mut), n_total=30)
    assert (res.n, res.n_total) == (29, 30)


def test_a_measured_zero_mutability_is_kept_while_nan_is_dropped():
    mut = [0.0] * 5 + [0.9 - 0.02 * i for i in range(25)]
    res = V.spearman_burial_vs_mutability(_toy_burial(list(range(30))), _toy_table(mut), n_total=30)
    assert res.n == 30


def test_burial_rows_outside_the_table_are_not_counted():
    res = V.spearman_burial_vs_mutability(_toy_burial(list(range(40))), _toy_table([0.5 - 0.01 * i for i in range(30)]),
                                          n_total=30)
    assert res.n == 30


@pytest.mark.parametrize("field,value", [("rho", 0.1), ("p", 0.2), ("mw_p", 0.2)])
def test_each_leg_of_the_verdict_is_necessary(field, value):
    base = dict(rho=-0.3, p=0.01, n=89, n_total=94, buried_mean=0.1, exposed_mean=0.3, n_buried=30,
                n_exposed=30, mw_p=0.01)
    assert V.recovers_burial_signal(V.BurialResult(**base))
    assert not V.recovers_burial_signal(V.BurialResult(**{**base, field: value}))


def test_the_verdict_does_not_pass_on_a_wrong_ordering_of_tercile_means():
    base = dict(rho=-0.3, p=0.01, n=89, n_total=94, buried_mean=0.4, exposed_mean=0.3, n_buried=30,
                n_exposed=30, mw_p=0.01)
    assert not V.recovers_burial_signal(V.BurialResult(**base))


def test_the_verdict_is_not_passed_by_permuted_burial(table, burial):
    """T4 would be vacuous if shuffled burial passed as often as real burial."""
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(200):
        shuffled = burial.assign(neighbour_count=rng.permutation(burial["neighbour_count"].to_numpy()))
        hits += V.recovers_burial_signal(V.spearman_burial_vs_mutability(shuffled, table))
    assert hits <= 20, f"{hits}/200 shuffled burial vectors 'recover' the signal"


# ── machinery: modal residue, subset, identity ───────────────────────────────────

def _recs(rows):
    return [(f"sp|{acc}|X {desc}", seq) for acc, desc, seq in rows]


def test_modal_residue_counts_standard_residues_only_and_reports_ties():
    recs = _recs([("REF", "PduA", "AAS"), ("B", "PduA", "A-S"), ("C", "PduA", "AGX"), ("D", "PduA", "A-S")])
    m = V.modal_residue_at(recs, "REF", 3)
    assert (m.aa, m.n, m.n_gap_or_nonstandard, m.tied) == ("S", 3, 1, False)
    tie = V.modal_residue_at(_recs([("REF", "PduA", "AAS"), ("B", "PduA", "AAG")]), "REF", 3)
    assert tie.tied


def test_modal_residue_uses_the_references_residue_numbering_through_gaps():
    # reference has an internal gap column: residue 3 sits at alignment column 3, not 2
    recs = _recs([("REF", "PduA", "AA-S"), ("B", "PduA", "AGGG"), ("C", "PduA", "AGGG"), ("D", "PduA", "AGGG")])
    m = V.modal_residue_at(recs, "REF", 3)
    assert (m.aa, m.n, m.column) == ("G", 4, 3)  # column is the 0-based alignment column, not residue - 1


def test_modal_residue_with_no_records_raises_rather_than_returning_nothing():
    with pytest.raises(ValueError, match="no records"):
        V.modal_residue_at([], "REF", 1)


def test_modal_residue_uses_find_reference_row_not_a_substring():
    recs = _recs([("XREFX", "PduA", "AS"), ("REF2", "PduA", "AG")])
    with pytest.raises(ReferenceNotFound):
        V.modal_residue_at(recs, "REF", 2)


def test_select_by_gene_is_an_exact_symbol_match():
    recs = [
        ("sp|A1|X desc OS=o OX=1 GN=pduA PE=1 SV=1", "A"),
        ("tr|A2|X desc OS=o OX=1 GN=pduAB PE=1 SV=1", "A"),
        ("tr|A3|X desc OS=o OX=1 GN=pduA_1 PE=3 SV=1", "A"),
        ("tr|A4|X desc OS=o OX=1 GN=PDUA PE=3 SV=1", "A"),
        ("tr|A5|X desc OS=o OX=1 PE=3 SV=1", "A"),
        ("tr|A6|X desc GN=pduA", "A"),
        ("tr|A7|X desc (gene GN=pduA) OS=o", "A"),
    ]
    assert [h.split("|")[1] for h, _ in V.select_by_gene(recs, "pduA")] == ["A1", "A6"]


def test_select_by_description_matches_the_name_not_a_substring_or_the_accession():
    recs = [
        ("sp|A1|PDUA_X Bacterial microcompartment shell protein PduA OS=X OX=1", "A"),
        ("sp|A2|PDUJ_X Bacterial microcompartment shell protein PduJ OS=X OX=1", "A"),
        ("tr|A3|Q Ethanolamine utilization protein similar to PduA/PduJ OS=X OX=1", "A"),
        ("tr|A4|PduAlike_X Something else OS=X OX=1", "A"),          # the accession field is not the description
        ("tr|A5|Q Propanediol utilization protein PduAB OS=X OX=1", "A"),  # a longer name is not PduA
        ("tr|A6|Q Hypothetical OS=PduA-host OX=1", "A"),               # organism text is not the description
    ]
    got = [h.split("|")[1] for h, _ in V.select_by_description(recs, "PduA")]
    assert got == ["A1", "A3"]


def test_pairwise_identity_is_over_columns_where_both_are_residues():
    recs = _recs([("A", "x", "AC-DEF"), ("B", "x", "ACGD-Y")])
    r = V.pairwise_identity_in_msa(recs, "A", "B")
    # shared residue columns: 0,1,3 (A-A, C-C, D-D) and 5 (F vs Y) -> 3 / 4
    assert (r.n_match, r.n_compared) == (3, 4)
    assert r.identity == pytest.approx(0.75)


def test_pairwise_identity_with_no_overlap_raises_instead_of_dividing_by_zero():
    with pytest.raises(ValueError, match="no columns"):
        V.pairwise_identity_in_msa(_recs([("A", "x", "A-"), ("B", "x", "-B")]), "A", "B")


def test_pairwise_identity_uses_find_reference_row_not_a_substring():
    recs = _recs([("XAX", "x", "AC"), ("A", "x", "GG"), ("B", "x", "AC")])  # decoy contains "A" first
    r = V.pairwise_identity_in_msa(recs, "A", "B")
    assert (r.n_match, r.n_compared) == (0, 2)


def test_pairwise_identity_finds_both_rows_strictly():
    with pytest.raises(ReferenceNotFound):
        V.pairwise_identity_in_msa(_recs([("A", "x", "AC"), ("B", "x", "AC")]), "A", "Z")


# ── the script ──────────────────────────────────────────────────────────────────

def _run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=ROOT)


def test_script_is_path_free():
    assert not re.search(r"/(Users|home|private|tmp|var)/", SCRIPT.read_text())
    assert not re.search(r"/(Users|home|private|tmp|var)/", (ROOT / "src" / "bmcpore" / "validation.py").read_text())


def test_script_on_the_canonical_alignment_prints_seven_PASS_and_reports_pore_without_asserting():
    r = _run()
    assert r.returncode == 0, r.stdout + r.stderr
    rows = re.findall(r"^(T\d)\s+(PASS|FAIL)", r.stdout, re.M)
    assert rows == [(f"T{i}", "PASS") for i in range(1, 8)], r.stdout
    assert "[reported, not asserted]" in r.stdout
    assert "n=89 of 94" in r.stdout


def test_script_on_the_legacy_alignment_fails_T4_and_exits_nonzero():
    r = _run("--alignment", str(LEGACY))
    assert r.returncode == 1, r.stdout + r.stderr
    assert re.search(r"^T4\s+FAIL", r.stdout, re.M), r.stdout
    assert re.search(r"^T1\s+PASS", r.stdout, re.M)
    assert re.search(r"^T7\s+PASS", r.stdout, re.M)  # the legacy file failing T4 is what T7 requires


def test_script_help():
    r = _run("--help")
    assert r.returncode == 0 and "usage" in r.stdout.lower()


def test_wrong_sign_gives_a_large_one_sided_mannwhitney_p():
    mut = [0.1 + 0.02 * i for i in range(30)]  # buried positions MORE mutable
    res = V.spearman_burial_vs_mutability(_toy_burial(list(range(30))), _toy_table(mut), n_total=30)
    assert res.mw_p > 0.9  # the test is one-sided (buried < exposed); a two-sided p would be tiny


def test_script_T6_fails_for_a_paralog_outside_the_band():
    r = _run("--paralog", "P0DUM6")  # C. freundii PduA: a near-identical ortholog, not 75-85%
    assert re.search(r"^T6\s+FAIL", r.stdout, re.M), r.stdout
    assert r.returncode == 1


def test_run_checks_T3_fails_on_a_tie_that_S_would_win_by_sort_order():
    ref = "P0A1C7 PduA GN=pduA"
    ref_seq = "A" * 39 + "S"
    recs = [(ref, ref_seq), ("tr|B|X d GN=pduA", "A" * 39 + "T")]  # S ties T, and S sorts first
    checks = V.run_checks(recs, _toy_burial([1, 2, 3]), recs, "P0A1C7", "B", 40)
    t3 = next(c for c in checks if c.id == "T3")
    assert not t3.passed and "modal" in t3.detail


def test_every_pore_line_is_labelled_and_none_is_judged():
    r = _run()
    lines = [ln for ln in r.stdout.splitlines() if "residue K37" in ln or "residue S40" in ln]
    assert len(lines) == 2 and all(ln.startswith("[reported, not asserted]") for ln in lines)
    assert not re.search(r"(PASS|FAIL).*(K37|S40)\s*:?\s*mutab", r.stdout)


# ── parameters at non-default values (a default is what a broken implementation returns for free) ──

def test_radius_changes_the_neighbour_count(tmp_path):
    lines = [_atom(1, "CB", "ALA", "A", 1, (1, 0, 0)),
             _atom(2, "C", "ALA", "B", 1, (1, 9.99, 0)),
             _atom(3, "C", "ALA", "B", 2, (1, 11.0, 0))]
    p = _write(tmp_path, lines)
    count = lambda r: int(V.burial_from_pdb(p, "A", radius=r)["neighbour_count"].iloc[0])  # noqa: E731
    assert (count(5.0), count(10.0), count(12.0)) == (1, 2, 3)


def test_chain_selects_the_representative_atom_from_that_chain_only(tmp_path):
    # chain B is listed FIRST and carries its own CB; both chains number residue 1
    lines = [_atom(1, "CB", "ALA", "B", 1, (100, 0, 0)), _atom(2, "C", "ALA", "B", 2, (100, 1, 0)),
             _atom(3, "C", "ALA", "B", 3, (100, 2, 0)),
             _atom(4, "CB", "ALA", "A", 1, (0, 0, 0))]
    p = _write(tmp_path, lines)
    assert dict(V.burial_from_pdb(p, "A").values) == {1: 1}  # a chain-blind lookup would find B's CB first
    assert dict(V.burial_from_pdb(p, "B").values) == {1: 3}  # and a non-first chain must be selectable


def test_alpha_flips_the_verdict_in_both_directions():
    base = dict(rho=-0.3, n=89, n_total=94, buried_mean=0.1, exposed_mean=0.3, n_buried=30, n_exposed=30)
    res = V.BurialResult(**base, p=0.03, mw_p=0.03)
    assert V.recovers_burial_signal(res) and not V.recovers_burial_signal(res, alpha=0.01)
    res = V.BurialResult(**base, p=0.07, mw_p=0.07)
    assert not V.recovers_burial_signal(res) and V.recovers_burial_signal(res, alpha=0.1)


# ── the --make-burial numbering guard ──

_ONE_TO_THREE = {v: k for k, v in V._THREE_TO_ONE.items()}


def _make(tmp_path, residues):
    """Run --make-burial on a toy chain A of ``residues`` = [(number, one-letter)]; return (proc, out)."""
    lines = [_atom(i + 1, "CB", _ONE_TO_THREE[aa], "A", num, (3.0 * i, 0, 0)) for i, (num, aa) in enumerate(residues)]
    pdb = _write(tmp_path, lines)
    out = tmp_path / "burial.csv"
    return _run("--make-burial", str(pdb), "--out", str(out)), out


def test_make_burial_writes_when_the_numbering_matches_the_reference(tmp_path, records, cfg):
    ref = V.reference_sequence(records, cfg.protein.uniprot)
    r, out = _make(tmp_path, [(4, ref[3]), (5, ref[4])])
    assert r.returncode == 0, r.stderr
    assert out.exists() and "numbering checked" in r.stdout


def test_make_burial_refuses_a_mismatch_in_range_and_writes_nothing(tmp_path, records, cfg):
    ref = V.reference_sequence(records, cfg.protein.uniprot)
    wrong = "A" if ref[3] != "A" else "G"
    r, out = _make(tmp_path, [(4, wrong)])
    assert r.returncode == 1 and "refusing to write" in r.stderr and "disagrees" in r.stderr
    assert "Traceback" not in r.stderr and not out.exists()


def test_make_burial_refuses_out_of_range_numbering_instead_of_crashing(tmp_path):
    r, out = _make(tmp_path, [(200, "G"), (201, "G")])
    assert r.returncode == 1 and "refusing to write" in r.stderr, r.stderr
    assert "IndexError" not in r.stderr and "Traceback" not in r.stderr and not out.exists()
    assert "residue 200: structure G, but the reference has only residues 1-94" in r.stderr
    assert "None" not in r.stderr
    r, out = _make(tmp_path, [(0, "G")])  # below range as well
    assert r.returncode == 1 and "refusing to write" in r.stderr and not out.exists()
    assert "Traceback" not in r.stderr and "IndexError" not in r.stderr


def test_run_checks_T3_survives_a_failure_in_the_reported_only_description_scope():
    recs = [("P0A1C7 ref GN=pduA", "A" * 39 + "S"), ("tr|B|X d GN=pduA", "A" * 39 + "S")]
    # no description names PduA here, so the reported figure is unavailable; T3 itself must still pass
    checks = V.run_checks(recs, _toy_burial([1, 2, 3]), recs, "P0A1C7", "B", 40)
    t3 = next(c for c in checks if c.id == "T3")
    assert t3.passed and "unavailable" in t3.detail


def test_make_burial_checks_numbering_against_the_alignment_it_is_given(tmp_path):
    aln = tmp_path / "toy.fasta"
    aln.write_text(">P0A1C7 toy reference\nGGGGG\n")  # residue 4 is G here, not the real reference's residue
    pdb = _write(tmp_path, [_atom(1, "CA", "GLY", "A", 4, (0, 0, 0))])
    out = tmp_path / "b.csv"
    r = _run("--make-burial", str(pdb), "--out", str(out), "--alignment", str(aln))
    assert r.returncode == 0 and out.exists(), r.stderr
    out.unlink()
    r = _run("--make-burial", str(pdb), "--out", str(out))  # default alignment: residue 4 is not G
    assert r.returncode == 1 and not out.exists()
