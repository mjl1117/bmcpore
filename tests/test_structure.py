"""Fetching, cleaning and chain-checking an assembly, and reverting crystallised mutations.

No structure is committed: ``.gitignore`` excludes ``*.pdb``, ``*.pdb1`` and ``*.cif`` on purpose.
Every assembly here is generated at run time into ``tmp_path`` by ``write_assembly``, in both
layouts RCSB uses and with the clutter a real file carries (waters, a ligand, alternate conformers),
so the cleaning is exercised on the cases that make a crystal structure differ from a tidy fixture.
The fetch is tested against a faked ``requests.get``; the tests that really reach RCSB are marked
``network`` and are deselected by default.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

import bmcpore.structure as structure
from bmcpore.config import BackMutationCfg
from bmcpore.rosetta.protocol import ScoreProtocol, VariantScore
from bmcpore.structure import (
    ChainMismatch,
    StructureFetchError,
    apply_back_mutations,
    assembly_chains,
    chain_residues,
    clean_assembly,
    fetch_pdb,
    verify_chain_content,
    verify_chains,
)

from .guards import ignored, tracked

SEQ = "KSAVLGEIQD" * 5  # fifty residues, numbered 1..50: covers the pore positions 37 and 40 and anchors 38 and 42
CHAINS = ["A", "B", "C", "D", "E", "F"]
_THREE = {"K": "LYS", "S": "SER", "A": "ALA", "V": "VAL", "L": "LEU", "G": "GLY", "E": "GLU",
          "I": "ILE", "Q": "GLN", "D": "ASP"}


def _atom(record, serial, name, alt, resname, chain, number, x, y, z, icode=" "):
    return (f"{record:<6}{serial:5d} {name:<4}{alt}{resname:>3} {chain}{number:4d}{icode}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 10.00          {name.strip()[0]:>2}")


def _chain_lines(chain, offset, *, altloc, waters, ligand, serial, n_residues=len(SEQ)):
    """The lines of one chain; returns ``(lines, next_serial)``."""
    lines = []
    for number, aa in enumerate(SEQ[:n_residues], start=1):
        for k, name in enumerate((" N  ", " CA ", " C  ")):
            serial += 1
            lines.append(_atom("ATOM", serial, name, " ", _THREE[aa], chain, number,
                               offset + number * 3.8, k * 1.4, 0.0))
        if altloc and number == 3:
            # Residue 3 has a second conformer for CA; B must go, A (the first seen) must stay.
            serial += 1
            lines.append(_atom("ATOM", serial, " CA ", "A", _THREE[aa], chain, number, offset + 11.4, 1.5, 0.1))
            serial += 1
            lines.append(_atom("ATOM", serial, " CA ", "B", _THREE[aa], chain, number, offset + 11.4, 2.5, 0.2))
    if waters:
        for w in range(waters):
            serial += 1
            lines.append(_atom("HETATM", serial, " O  ", " ", "HOH", chain, 100 + w, offset, 9.0 + w, 0.0))
    if ligand:
        serial += 1
        lines.append(_atom("HETATM", serial, " C1 ", " ", "PGO", chain, 200, offset, 20.0, 0.0))
    return lines, serial


def write_assembly(path: Path, chains, *, layout="chains", altloc=True, waters=2, ligand=True, last_chain_residues=len(SEQ),
                   all_chains_residues=None) -> Path:
    """Write a made-up assembly of ``chains`` to ``path`` and return it.

    ``layout="chains"`` is one model holding chains ``A``, ``B``, ...; ``layout="models"`` is what
    RCSB's ``.pdb1`` really looks like: one model per chain copy, every model's chain called ``A``.
    ``last_chain_residues`` truncates the final chain, to make an assembly whose copies are not whole;
    ``all_chains_residues`` gives every chain that many residues.
    """
    out = ["HEADER    GENERATED FOR TESTS", "REMARK   this file is generated at run time and never committed"]
    serial = 0
    if layout == "models":
        for m, _ in enumerate(chains):
            out.append(f"MODEL     {m + 1:>4}")
            n = all_chains_residues or (last_chain_residues if m == len(chains) - 1 else len(SEQ))
            lines, serial = _chain_lines("A", 30.0 * m, altloc=altloc, waters=waters, ligand=ligand, serial=serial, n_residues=n)
            out += lines + ["TER", "ENDMDL"]
    else:
        for m, ch in enumerate(chains):
            n = all_chains_residues or (last_chain_residues if m == len(chains) - 1 else len(SEQ))
            lines, serial = _chain_lines(ch, 30.0 * m, altloc=altloc, waters=waters, ligand=ligand, serial=serial, n_residues=n)
            out += lines + ["TER"]
    out.append("END")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def _records(path: Path, record: str):
    return [ln for ln in path.read_text().splitlines() if ln.startswith(record)]


# --------------------------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------------------------

def test_waters_and_ligands_are_dropped_and_counted_by_name(tmp_path):
    raw = write_assembly(tmp_path / "raw.pdb1", "ABC", waters=2, ligand=True)
    report = clean_assembly(raw, tmp_path / "clean.pdb")
    assert _records(tmp_path / "clean.pdb", "HETATM") == []
    assert report.dropped_het_residues == {"HOH": 6, "PGO": 3}


def test_the_first_alternate_conformer_is_kept_and_the_label_is_blanked(tmp_path):
    raw = write_assembly(tmp_path / "raw.pdb1", "AB", altloc=True)
    report = clean_assembly(raw, tmp_path / "clean.pdb")
    lines = _records(tmp_path / "clean.pdb", "ATOM")
    assert all(ln[16] == " " for ln in lines)
    # chain A residue 3: exactly one CA from the first conformer (y = 1.5) beside the plain CA record
    cas = [ln for ln in lines if ln[21] == "A" and ln[22:26].strip() == "3" and ln[12:16] == " CA "]
    assert [float(ln[38:46]) for ln in cas] == [1.4, 1.5]
    assert report.n_alt_conformer_atoms_dropped == 2  # one B atom per chain


def test_six_models_of_chain_a_become_six_chains(tmp_path):
    """RCSB's .pdb1 writes a hexamer as six models that are each chain A; the assembly is six chains."""
    raw = write_assembly(tmp_path / "raw.pdb1", CHAINS, layout="models")
    report = clean_assembly(raw, tmp_path / "clean.pdb")
    assert report.n_models == 6
    assert report.chains == CHAINS
    assert assembly_chains(tmp_path / "clean.pdb") == CHAINS
    assert report.n_residues == 6 * len(SEQ)  # nothing collapsed onto the first model
    per_chain = {c: {ln[22:27] for ln in _records(tmp_path / "clean.pdb", "ATOM") if ln[21] == c} for c in CHAINS}
    assert all(len(v) == len(SEQ) for v in per_chain.values())


def test_the_author_chain_identifiers_are_recorded_not_discarded_by_relabelling(tmp_path):
    """Relabelling is lossy, and the identifiers it drops are the provenance the README sells.

    Three cases, because the loss is not the same in each. A deposited file whose models carry
    distinct identifiers loses all of them, and that is the one this is for. RCSB's real 3NGK
    assembly writes every model as chain `A` (measured on the downloaded file), so there six copies
    of `A` is the honest record rather than the `F, E, D, C, B, A` it might be assumed to be. A
    single-model file is relabelled not at all, and the key repeats `chains` rather than being
    dropped, so a consumer need not know which kind of file produced it.
    """
    authors = ["F", "E", "D", "C", "B", "A"]
    lines, serial = ["HEADER    GENERATED FOR TESTS"], 0
    for m, author in enumerate(authors):
        lines.append(f"MODEL     {m + 1:>4}")
        body, serial = _chain_lines(author, 30.0 * m, altloc=False, waters=0, ligand=False, serial=serial)
        lines += body + ["TER", "ENDMDL"]
    raw = tmp_path / "distinct.pdb1"
    raw.write_text("\n".join(lines + ["END"]) + "\n", encoding="utf-8")

    report = clean_assembly(raw, tmp_path / "distinct_clean.pdb")
    assert report.chains == CHAINS                      # relabelled, as before
    assert report.author_chain_ids == authors           # and what they were called is kept
    assert report.author_chain_ids != report.chains, "the fixture no longer exercises a relabelling"

    # the real assembly's shape: every model is chain A, so the record is six copies of A
    same = clean_assembly(write_assembly(tmp_path / "same.pdb1", CHAINS, layout="models"),
                          tmp_path / "same_clean.pdb")
    assert same.chains == CHAINS and same.author_chain_ids == ["A"] * 6

    # single model: nothing is relabelled, and the key is present rather than omitted
    single = clean_assembly(write_assembly(tmp_path / "one.pdb1", "XYZ", layout="chains"),
                            tmp_path / "one_clean.pdb")
    assert single.author_chain_ids == single.chains == ["X", "Y", "Z"]


def test_a_single_model_keeps_the_chain_names_it_has(tmp_path):
    raw = write_assembly(tmp_path / "raw.pdb1", "XYZ", layout="chains")
    assert clean_assembly(raw, tmp_path / "clean.pdb").chains == ["X", "Y", "Z"]


def test_a_model_holding_several_chains_is_refused_not_relabelled(tmp_path):
    raw = tmp_path / "raw.pdb1"
    a = write_assembly(tmp_path / "a.pdb1", "AB", layout="chains").read_text().replace("END\n", "")
    raw.write_text("MODEL        1\n" + a + "ENDMDL\nMODEL        2\n" + a + "ENDMDL\nEND\n")
    with pytest.raises(ValueError, match="exactly one protein chain"):
        clean_assembly(raw, tmp_path / "clean.pdb")
    assert not (tmp_path / "clean.pdb").exists()


def test_a_hetero_record_carrying_a_standard_residue_name_is_still_dropped(tmp_path):
    """A free amino acid bound as a ligand is HETATM LYS, and is not part of any chain."""
    raw = write_assembly(tmp_path / "raw.pdb1", "AB", waters=0, ligand=False)
    stray = _atom("HETATM", 9000, " CA ", " ", "LYS", "A", 300, 0, 0, 0)
    raw.write_text(raw.read_text().replace("END\n", "") + stray + "\nEND\n")
    report = clean_assembly(raw, tmp_path / "clean.pdb")
    assert _records(tmp_path / "clean.pdb", "HETATM") == []
    assert all(ln[22:26].strip() != "300" for ln in _records(tmp_path / "clean.pdb", "ATOM"))
    assert report.dropped_het_residues == {"LYS": 1} and report.n_residues == 2 * len(SEQ)


def test_a_file_with_no_protein_is_refused(tmp_path):
    raw = tmp_path / "raw.pdb1"
    raw.write_text(_atom("HETATM", 1, " O  ", " ", "HOH", "A", 1, 0, 0, 0) + "\nEND\n")
    with pytest.raises(ValueError, match="no standard protein residues"):
        clean_assembly(raw, tmp_path / "clean.pdb")


# --------------------------------------------------------------------------------------------
# Chains
# --------------------------------------------------------------------------------------------

def test_chains_come_back_in_order_of_first_appearance(tmp_path):
    assert assembly_chains(write_assembly(tmp_path / "a.pdb", ["C", "A", "B"])) == ["C", "A", "B"]


def test_a_chain_holding_only_a_ligand_is_not_a_protein_chain(tmp_path):
    p = write_assembly(tmp_path / "a.pdb", "AB")
    p.write_text(p.read_text().replace("END\n", "") + _atom("HETATM", 9999, " C1 ", " ", "PGO", "L", 1, 0, 0, 0) + "\nEND\n")
    assert assembly_chains(p) == ["A", "B"]


def test_a_raw_multi_model_assembly_is_refused_rather_than_read_as_one_chain(tmp_path):
    raw = write_assembly(tmp_path / "raw.pdb1", CHAINS, layout="models")
    with pytest.raises(ValueError, match="MODEL"):
        assembly_chains(raw)


def test_matching_chains_pass():
    verify_chains(CHAINS, CHAINS, 6)  # does not raise


def test_chains_the_structure_lacks_are_named_with_both_sets():
    with pytest.raises(ChainMismatch, match=r"D, E, F") as e:
        verify_chains(["A", "B", "C"], CHAINS, 6)
    assert "Structure chains: A, B, C" in str(e.value)
    assert "equivalent_chains: A, B, C, D, E, F" in str(e.value)


def test_chains_the_config_leaves_out_are_refused_not_silently_dropped():
    """A twelve-chain file against a six-chain config would otherwise scan half the object."""
    with pytest.raises(ChainMismatch, match=r"chain\(s\) G, H that equivalent_chains does not list"):
        verify_chains(CHAINS + ["G", "H"], CHAINS, 6)


def test_a_config_listing_fewer_chains_than_n_chains_says_so():
    with pytest.raises(ChainMismatch, match=r"equivalent_chains lists 2 chain\(s\) but n_chains is 6"):
        verify_chains(CHAINS, ["A", "B"], 6)


def test_a_configured_chain_listed_twice_is_caught_by_the_count_alone():
    """The one case only the configured-count clause sees: the sets agree and the structure's own
    count equals n_chains, so every other clause is silent. The config loader refuses duplicates
    too; this keeps ``verify_chains`` safe when called on its own."""
    with pytest.raises(ChainMismatch, match=r"equivalent_chains lists 3 chain\(s\) but n_chains is 2"):
        verify_chains(["A", "B"], ["A", "A", "B"], 2)


def test_n_chains_disagreeing_with_the_structure_alone_is_refused():
    with pytest.raises(ChainMismatch, match="the structure has 6 chain"):
        verify_chains(CHAINS, CHAINS, 3)


# --------------------------------------------------------------------------------------------
# Chain content: identity is not enough
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("layout", ["models", "chains"])
def test_a_truncated_last_chain_passes_identity_and_is_refused_on_content(tmp_path, layout):
    raw = write_assembly(tmp_path / "raw.pdb1", CHAINS, layout=layout, last_chain_residues=4)
    report = clean_assembly(raw, tmp_path / "clean.pdb")
    residues = chain_residues(tmp_path / "clean.pdb")
    verify_chains(list(residues), CHAINS, 6)  # the six chains are all there: identity is satisfied
    assert report.n_residues == 5 * len(SEQ) + 4
    with pytest.raises(ChainMismatch, match=rf"A: {len(SEQ)}.*F: 4"):
        verify_chain_content(residues, CHAINS, [])


def test_a_configured_position_missing_from_one_chain_is_named(tmp_path):
    raw = write_assembly(tmp_path / "raw.pdb1", CHAINS, layout="chains", last_chain_residues=39)
    clean_assembly(raw, tmp_path / "clean.pdb")
    residues = chain_residues(tmp_path / "clean.pdb")
    residues = {c: (v if c == "F" else v[:39]) for c, v in residues.items()}  # equal counts, 40 absent everywhere
    with pytest.raises(ChainMismatch, match=r"position 40 is not exactly one residue .* in chain\(s\) A, B, C, D, E, F"):
        verify_chain_content(residues, CHAINS, [37, 40])


def test_a_position_present_in_every_whole_chain_passes(tmp_path):
    raw = write_assembly(tmp_path / "raw.pdb1", CHAINS, layout="models")
    clean_assembly(raw, tmp_path / "clean.pdb")
    verify_chain_content(chain_residues(tmp_path / "clean.pdb"), CHAINS, [37, 38, 40, 42])  # does not raise


def test_a_position_carrying_an_insertion_code_does_not_count_as_present():
    residues = {c: [(n, "", "ALA") for n in range(1, 41) if n != 40] + [(40, "A", "ALA")] for c in CHAINS}
    with pytest.raises(ChainMismatch, match="position 40"):
        verify_chain_content(residues, CHAINS, [40])


# --------------------------------------------------------------------------------------------
# Fetching, against a faked requests.get
# --------------------------------------------------------------------------------------------

def _fake_get(monkeypatch, *, status=200, text="ATOM      1  N   LYS A   1\n", raises=None):
    calls = []

    def get(url, **kw):
        calls.append((url, kw))
        if raises:
            raise raises
        resp = SimpleNamespace(status_code=status, text=text)

        def raise_for_status():
            if status >= 400:
                raise requests.HTTPError(f"{status}")
        resp.raise_for_status = raise_for_status
        return resp

    monkeypatch.setattr(structure.requests, "get", get)
    return calls


def test_the_assembly_file_is_fetched_and_written_under_the_upper_cased_id(monkeypatch, tmp_path):
    calls = _fake_get(monkeypatch)
    path = fetch_pdb("3ngk", tmp_path / "rcsb")
    assert path == tmp_path / "rcsb" / "3NGK.pdb1"
    assert path.read_text().startswith("ATOM")
    assert calls[0][0] == "https://files.rcsb.org/download/3NGK.pdb1"  # the assembly, not the asymmetric unit


def test_an_id_rcsb_does_not_know_is_refused_naming_it_and_leaves_nothing(monkeypatch, tmp_path):
    _fake_get(monkeypatch, status=404)
    with pytest.raises(ValueError, match="XXXX"):
        fetch_pdb("XXXX", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_transport_failure_is_a_fetch_error_not_a_missing_entry(monkeypatch, tmp_path):
    _fake_get(monkeypatch, raises=requests.ConnectionError("no route"))
    with pytest.raises(StructureFetchError, match="3NGK"):
        fetch_pdb("3NGK", tmp_path)


def test_a_server_error_is_a_fetch_error(monkeypatch, tmp_path):
    _fake_get(monkeypatch, status=503)
    with pytest.raises(StructureFetchError, match="503"):
        fetch_pdb("3NGK", tmp_path)


def test_a_reply_with_no_atoms_is_refused_not_written(monkeypatch, tmp_path):
    _fake_get(monkeypatch, text="<html>maintenance</html>")
    with pytest.raises(ValueError, match="no ATOM records"):
        fetch_pdb("3NGK", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_failure_while_writing_leaves_neither_the_file_nor_its_temporary(monkeypatch, tmp_path):
    _fake_get(monkeypatch)

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(structure.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        fetch_pdb("3NGK", tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad", ["", "3NG", "3NGKX", "../x1", "3NG/"])
def test_a_malformed_id_is_refused_before_any_request(monkeypatch, tmp_path, bad):
    calls = _fake_get(monkeypatch)
    with pytest.raises(ValueError, match="invalid PDB id"):
        fetch_pdb(bad, tmp_path)
    assert calls == []


@pytest.mark.network
def test_fetching_an_unknown_pdb_id_fails_naming_it(tmp_path):
    with pytest.raises(ValueError, match="XXXX"):
        fetch_pdb("XXXX", tmp_path)


@pytest.mark.network
def test_the_real_3ngk_assembly_cleans_to_six_chains_of_pdua(tmp_path):
    """Needs the internet. 3NGK's assembly file is six models of one chain; the hexamer is six chains."""
    raw = fetch_pdb("3NGK", tmp_path)
    report = clean_assembly(raw, tmp_path / "clean.pdb")
    assert report.chains == CHAINS
    assert report.n_residues == 6 * 89
    assert assembly_chains(tmp_path / "clean.pdb") == CHAINS
    verify_chain_content(chain_residues(tmp_path / "clean.pdb"), CHAINS, [37, 38, 40, 42])


@pytest.mark.network
def test_the_real_5d6v_assembly_cleans_to_six_whole_chains_with_alanine_at_25(tmp_path):
    """Needs the internet. The pduj regime assumes 5D6V's assembly is six models of one chain and that
    position 25 is the crystallised alanine (it is the K25A mutant)."""
    raw = fetch_pdb("5D6V", tmp_path)
    report = clean_assembly(raw, tmp_path / "clean.pdb")
    assert report.n_models == 6 and report.chains == CHAINS
    residues = chain_residues(tmp_path / "clean.pdb")
    verify_chains(list(residues), CHAINS, 6)
    verify_chain_content(residues, CHAINS, [36, 39, 25])
    assert {n: name for n, i, name in residues["A"]}[25] == "ALA"


# --------------------------------------------------------------------------------------------
# Back-mutations, against a stand-in pose (no PyRosetta needed)
# --------------------------------------------------------------------------------------------

PROTOCOL = ScoreProtocol(score_function="ref2015", repack_radius=10.0, n_trials=2,
                         backbone_minimization=False, clash_fa_rep_fraction=0.5, seed=2026)


class _Pose:
    """Chain letter, author number, one-letter name and polymer flag: all a back-mutation reads."""

    def __init__(self, chains, residues):
        self._res = [(ch, n, aa) for ch in chains for n, aa in residues.items()]
        self.assigned = []

    def total_residue(self):
        return len(self._res)

    def pdb_info(self):
        return self

    def chain(self, i):
        return self._res[i - 1][0]

    def number(self, i):
        return self._res[i - 1][1]

    def icode(self, i):
        return " "

    def residue(self, i):
        aa = self._res[i - 1][2]
        return SimpleNamespace(is_protein=lambda: True, name1=lambda: aa)

    def assign(self, other):
        self.assigned.append(other)


def _recorder(calls, *, adopt=True):
    def score_variant(pose, residue_num, target_aa, chains, protocol, on_best=None):
        calls.append(SimpleNamespace(pose=pose, residue_num=residue_num, target_aa=target_aa,
                                     chains=list(chains), protocol=protocol))
        if adopt:
            on_best(f"mutant-{residue_num}{target_aa}")
        return VariantScore(total=-1.0, fa_rep=0.0, trials=(-1.0,))
    return score_variant


def test_back_mutations_go_through_the_same_mutation_primitive(monkeypatch):
    calls = []
    monkeypatch.setattr(structure, "score_variant", _recorder(calls))
    pose = _Pose(CHAINS, {25: "A", 26: "G"})
    apply_back_mutations(pose, [BackMutationCfg(25, "A", "K")], CHAINS, PROTOCOL)
    assert [c.target_aa for c in calls] == ["K"]
    assert [c.residue_num for c in calls] == [25]
    assert calls[0].chains == CHAINS and calls[0].protocol is PROTOCOL


def test_the_mutated_structure_the_primitive_produced_is_adopted_into_the_callers_pose(monkeypatch):
    monkeypatch.setattr(structure, "score_variant", _recorder([]))
    pose = _Pose(CHAINS, {25: "A", 30: "S"})
    apply_back_mutations(pose, [BackMutationCfg(25, "A", "K"), BackMutationCfg(30, "S", "T")], CHAINS, PROTOCOL)
    assert pose.assigned == ["mutant-25K", "mutant-30T"]  # in order, each one the primitive's best trial


def test_a_back_mutation_whose_from_aa_does_not_match_the_structure_raises(monkeypatch):
    """5D6V is the K25A crystal, so position 25 holds A and the revert is A -> K.

    A structure that already holds K there is not the one the config describes, and must be refused.
    """
    calls = []
    monkeypatch.setattr(structure, "score_variant", _recorder(calls))
    pose = _Pose(CHAINS, {25: "K"})
    with pytest.raises(ValueError, match="expected A at 25"):
        apply_back_mutations(pose, [BackMutationCfg(25, "A", "K")], CHAINS, PROTOCOL)  # already K
    assert calls == []


def test_a_mismatch_in_one_chain_names_that_chain(monkeypatch):
    monkeypatch.setattr(structure, "score_variant", _recorder([]))
    pose = _Pose(CHAINS, {25: "A"})
    pose._res[3] = ("D", 25, "K")
    with pytest.raises(ValueError, match=r"K in chain D") as e:
        apply_back_mutations(pose, [BackMutationCfg(25, "A", "K")], CHAINS, PROTOCOL)
    assert "chain A" not in str(e.value)


def test_nothing_is_mutated_when_a_later_reversion_does_not_match(monkeypatch):
    """The whole batch is checked before the first mutation, so a refusal leaves no half-reverted pose."""
    calls = []
    monkeypatch.setattr(structure, "score_variant", _recorder(calls))
    pose = _Pose(CHAINS, {25: "A", 30: "S"})
    with pytest.raises(ValueError, match="expected W at 30"):
        apply_back_mutations(pose, [BackMutationCfg(25, "A", "K"), BackMutationCfg(30, "W", "T")], CHAINS, PROTOCOL)
    assert calls == [] and pose.assigned == []


def test_a_position_listed_twice_is_refused(monkeypatch):
    calls = []
    monkeypatch.setattr(structure, "score_variant", _recorder(calls))
    pose = _Pose(CHAINS, {25: "A"})
    with pytest.raises(ValueError, match="more than once"):
        apply_back_mutations(pose, [BackMutationCfg(25, "A", "K"), BackMutationCfg(25, "K", "A")], CHAINS, PROTOCOL)
    assert calls == []


# "" and "AC" are substrings of the 20-letter string and once passed the guard.
@pytest.mark.parametrize("m", [
    BackMutationCfg(25, "A", "X"), BackMutationCfg(25, "B", "K"),
    BackMutationCfg(25, "A", ""), BackMutationCfg(25, "A", "AC"),
    BackMutationCfg(25, "", "K"), BackMutationCfg(25, "AC", "K"),
])
def test_a_non_canonical_amino_acid_is_refused_before_anything_changes(monkeypatch, m):
    calls = []
    monkeypatch.setattr(structure, "score_variant", _recorder(calls))
    with pytest.raises(ValueError, match="canonical"):
        apply_back_mutations(_Pose(CHAINS, {25: "A"}), [m], CHAINS, PROTOCOL)
    assert calls == []


def test_a_position_absent_from_the_structure_is_refused_naming_it(monkeypatch):
    from bmcpore.rosetta.variants import PositionNotFound

    monkeypatch.setattr(structure, "score_variant", _recorder([]))
    with pytest.raises(PositionNotFound, match="residue 25"):
        apply_back_mutations(_Pose(CHAINS, {26: "A"}), [BackMutationCfg(25, "A", "K")], CHAINS, PROTOCOL)


def test_a_reversion_that_produced_no_score_does_not_pretend_to_have_mutated(monkeypatch):
    monkeypatch.setattr(structure, "score_variant", _recorder([], adopt=False))
    pose = _Pose(CHAINS, {25: "A"})
    with pytest.raises(RuntimeError, match="no trial produced a score"):
        apply_back_mutations(pose, [BackMutationCfg(25, "A", "K")], CHAINS, PROTOCOL)
    assert pose.assigned == []


def test_no_back_mutations_means_no_scoring(monkeypatch):
    calls = []
    monkeypatch.setattr(structure, "score_variant", _recorder(calls))
    apply_back_mutations(_Pose(CHAINS, {25: "A"}), [], CHAINS, PROTOCOL)
    assert calls == []


# --------------------------------------------------------------------------------------------
# One rule for "this position resolves to exactly one residue", in two representations
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("code,blank", [(None, True), ("", True), (" ", True), ("A", False), (" A ", False)])
def test_what_counts_as_a_blank_insertion_code(code, blank):
    from bmcpore.numbering import is_blank_icode

    assert is_blank_icode(code) is blank


def _spec_file(path, spec):
    """A single-model file from ``spec``: a list of (number, icode) shared by every chain."""
    lines = []
    serial = 0
    for ch in CHAINS:
        for number, icode in spec:
            for name in (" N  ", " CA ", " C  "):
                serial += 1
                lines.append(_atom("ATOM", serial, name, " ", "ALA", ch, number, number * 3.8, 0.0, 0.0, icode=icode or " "))
        lines.append("TER")
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


class _SpecPose(_Pose):
    """The stand-in pose for the same spec, with the insertion codes the file carries."""

    def __init__(self, spec):
        self._res = [(ch, n, "A") for ch in CHAINS for n, _ in spec]
        self._icodes = [(i or " ") for _ in CHAINS for _, i in spec]
        self.assigned = []

    def icode(self, i):
        return self._icodes[i - 1]


_BASE = [(n, "") for n in range(1, 46)]
_AGREEMENT = {
    "plain": (_BASE, True),
    "insertion code replaces the plain residue": ([(40, "A") if x == (40, "") else x for x in _BASE], False),
    "plain and inserted both present": (_BASE[:40] + [(40, "A")] + _BASE[40:], True),
    "the plain number twice": (_BASE + [(40, "")], False),
}


@pytest.mark.parametrize("name", list(_AGREEMENT))
def test_the_file_check_and_the_pose_lookup_agree_on_when_a_position_resolves(tmp_path, name):
    """Two code paths decide this, so a change to one that diverges from the other fails here.

    The same structure, as a file read by ``verify_chain_content`` and as a pose read by
    ``find_equivalent_residues``, including a residue that carries an insertion code.
    """
    from bmcpore.rosetta.variants import PositionNotFound, find_equivalent_residues

    spec, resolves = _AGREEMENT[name]
    cleaned = tmp_path / "clean.pdb"
    clean_assembly(_spec_file(tmp_path / "raw.pdb", spec), cleaned)
    residues = chain_residues(cleaned)
    try:
        verify_chain_content(residues, CHAINS, [40])
        by_file = True
    except ChainMismatch:
        by_file = False
    try:
        find_equivalent_residues(_SpecPose(spec), 40, CHAINS)
        by_pose = True
    except PositionNotFound:
        by_pose = False
    assert by_file == by_pose == resolves


# --------------------------------------------------------------------------------------------
# What may never be committed
# --------------------------------------------------------------------------------------------
# "No structure is committed" is the module docstring's first claim and one of the repository's
# headline constraints, and until this section existed nothing checked it -- the README said these
# tests asserted it while only the ligand suite had an equivalent. The two halves are separate
# claims: that the ignore rules would catch a structure written anywhere, and that none is tracked
# today. A repository can satisfy either one alone.


# Each path is a place a structure really lands: a stage output, the cached RCSB assembly, a
# mmCIF, the repository root, and a directory no rule names. The root and stray cases are the ones
# an `out/`-only ignore rule would miss.
@pytest.mark.parametrize("path", ["out/pdua/prepared.pdb", "out/pdua/rcsb/3NGK.pdb1",
                                  "out/pdua/rcsb/3NGK.cif", "3NGK.pdb", "stray/anywhere.pdb",
                                  "inputs/pdua/5D6V.pdb1", "stray/anywhere.mmcif",
                                  "out/pdua/rcsb/3NGK.ent"])
def test_a_structure_written_anywhere_is_gitignored(path):
    assert ignored(path), f"{path} would be committable"


def test_the_ignore_rule_does_not_also_swallow_this_repositorys_own_sources():
    """The counterweight: a rule broad enough to ignore every structure could ignore the source
    tree with it, and then the test above would pass on a repository that commits nothing at all.

    This is why `guards.ignored` passes `--no-index`. Without it `git check-ignore` reports every file in
    the index as not-ignored whatever the rules say, so each path below -- all four tracked -- came
    back "not ignored" unconditionally and the assertion could not fail. A mutation run that
    prepended `*` to `.gitignore` is what exposed it.
    """
    for path in ("README.md", "src/bmcpore/structure.py", "tests/test_structure.py",
                 "inputs/pdua/aligned_muscle5.fasta"):
        assert not ignored(path), f"{path} is ignored"


_STRUCTURE_SUFFIXES = (".pdb", ".pdb1", ".cif", ".ent", ".mmcif")


def _structure_files(paths) -> list[str]:
    """Those of `paths` that name a structure, by extension and case-insensitively."""
    return sorted(p for p in paths if p.lower().endswith(_STRUCTURE_SUFFIXES))


def test_the_structure_filter_selects_structures_and_nothing_else():
    """A self-test of the predicate the check below rests on, in the spirit of
    `test_rosetta_session.py`'s self-test of its marker helper. `git add -f` on the real index and
    `git init` in a scratch directory were both refused by this environment's sandbox, so a filter
    that quietly matched nothing could not be caught by forcing a structure into the index -- it is
    caught here instead, on a constructed list.
    """
    assert _structure_files(["out/prepared.pdb", "rcsb/3NGK.PDB1", "x.cif", "m.ent", "m.mmcif"]) == [
        "m.ent", "m.mmcif", "out/prepared.pdb", "rcsb/3NGK.PDB1", "x.cif"]
    assert _structure_files(["README.md", "src/bmcpore/structure.py", "a.pdb.manifest.json",
                             "notes.pdf", "aligned.fasta"]) == []


def test_no_structure_file_is_tracked():
    """Tracked, not merely ignorable: a file added with `git add -f` before the rule existed stays
    tracked forever and no `check-ignore` test would ever notice it.
    """
    bad = _structure_files(tracked())
    assert bad == [], f"structure files are tracked: {bad}"


# --------------------------------------------------------------------------------------------
# Back-mutations on a real pose
# --------------------------------------------------------------------------------------------

from .test_rosetta_variants import CHAINS as RING_CHAINS  # noqa: E402
from .test_rosetta_variants import PROTOCOL as RING_PROTOCOL  # noqa: E402
from .test_rosetta_variants import pose  # noqa: E402,F401 - the module-scoped fixture, reused


@pytest.mark.rosetta
def test_a_back_mutation_changes_that_position_in_every_chain_and_nothing_else(pose):  # noqa: F811
    """The ring fixture has S at 40; revert S -> Q the way the stage reverts K25A in 5D6V."""
    before = pose.sequence()
    apply_back_mutations(pose, [BackMutationCfg(40, "S", "Q")], RING_CHAINS, RING_PROTOCOL)
    after = pose.sequence()
    assert len(after) == len(before)
    changed = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    n = len(before) // len(RING_CHAINS)
    assert changed == [c * n + 39 for c in range(len(RING_CHAINS))]  # residue 40 of each chain
    assert {after[i] for i in changed} == {"Q"}
