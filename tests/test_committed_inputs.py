"""The committed PduA input set (inputs/pdua/) must stay self-consistent and honestly documented."""
import hashlib
import re
from pathlib import Path

from bmcpore.align import find_reference_row
from bmcpore.config import load_config
from bmcpore.fasta import read_fasta
from bmcpore.stages import StageIO
from bmcpore.stages import s01_fetch_homologs as s01

from .conftest import CONFIGS, ROOT

INPUTS = ROOT / "inputs" / "pdua"
QUERY = "(uniref_cluster_50:{cluster_id}) NOT (accession:{exclude_accession})"


def test_homologs_is_exactly_the_aligned_file_with_gaps_removed():
    aligned, homologs = read_fasta(INPUTS / "aligned_legacy_pseudomsa.fasta"), read_fasta(INPUTS / "homologs.fasta")
    assert len(aligned) == len(homologs) == 1082
    for (ha, sa), (hh, sh) in zip(aligned, homologs):
        assert ha == hh and sh == sa.replace("-", "")
    assert not any("-" in s for _, s in homologs)


def test_legacy_file_is_rectangular_with_the_reference_first_at_94_residues():
    aligned = read_fasta(INPUTS / "aligned_legacy_pseudomsa.fasta")
    assert {len(s) for _, s in aligned} == {124}
    assert find_reference_row(aligned, "P0A1C7") == 0
    assert len(aligned[0][1].replace("-", "")) == 94


def test_committed_set_matches_the_notebooks_recorded_filter_and_dedup():
    homs = read_fasta(INPUTS / "homologs.fasta")[1:]
    assert len(homs) == 1081
    assert all(56 <= len(s) <= 150 for _, s in homs)  # int(0.6*94)..int(1.6*94)
    assert len({s.upper() for _, s in homs}) == 1081


def test_files_are_byte_identical_to_what_provenance_states():
    text = (INPUTS / "PROVENANCE.md").read_text()
    for name in ("aligned_legacy_pseudomsa.fasta", "homologs.fasta"):
        assert hashlib.sha256((INPUTS / name).read_bytes()).hexdigest() in text


def test_provenance_states_the_query_the_counts_and_the_fallback_origin():
    text = (INPUTS / "PROVENANCE.md").read_text()
    assert QUERY in text
    for needle in ("2,118", "1,081", "79", "34", "recluster", "pairwise", "fallback"):
        assert needle in text, needle


def test_stage_01_from_the_committed_file_reproduces_the_committed_set(tmp_path):
    cfg = load_config(CONFIGS / "pdua.yaml")
    res = s01.run(cfg, StageIO(tmp_path, from_file=INPUTS / "homologs.fasta"))
    assert res.meta["source"] == "committed_file" and res.meta["n_kept_homologs"] == 1081
    assert read_fasta(tmp_path / "homologs.fasta") == read_fasta(INPUTS / "homologs.fasta")


def test_provenance_composition_command_runs_and_reproduces_its_own_table():
    """The command in PROVENANCE.md is the evidence for the 'family, not orthologs' claim."""
    import subprocess
    import sys

    text = (INPUTS / "PROVENANCE.md").read_text()
    code = text.split("python - <<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    got = {}
    for line in r.stdout.splitlines():
        count, _pct, group = line.split(None, 2)
        got[group] = int(count)
    assert sum(got.values()) == 1081
    assert got["EutM"] == 366 and got["PduA"] == 101 and got["generic BMC domain"] == 292
    for count in got.values():
        assert f"| {count} |" in text, f"table in PROVENANCE.md lacks a row with {count} records"
    assert got["PduA"] / 1081 < 0.10  # the headline claim: PduA is about 9% of the set


def test_database_split_stated_in_provenance_matches_the_headers():
    heads = [h for h, _ in read_fasta(INPUTS / "homologs.fasta")]
    tr = sum(h.startswith("tr|") for h in heads)
    sp = sum(bool(re.search(r"(^|\s)sp\|", h)) for h in heads)  # the reference header embeds its sp| id after a space
    assert (tr, sp) == (1078, 4)
    assert "1,078 of the 1,082" in (INPUTS / "PROVENANCE.md").read_text()


# ── the three artifacts and their stated jobs ─────────────────────────────────

MUSCLE = INPUTS / "aligned_muscle5.fasta"
LEGACY = INPUTS / "aligned_legacy_pseudomsa.fasta"


def _score(path):
    from bmcpore.conservation import conservation_table

    t = conservation_table([(h.split()[0], s) for h, s in read_fasta(path)], "P0A1C7")
    m, pore = t["mutability"], [37, 40]
    return {
        "pore": m.loc[pore].mean(),
        "non_pore": m.drop(pore).mean(),
        "ratio": m.loc[pore].mean() / m.drop(pore).mean(),
        "s40_rank": int((m > m.loc[40]).sum()) + 1,
        "ref_aa_40": t.loc[40, "ref_aa"],
        "admitted_020": int((m >= 0.20).sum()),
        "n": len(t),
    }


def test_there_are_exactly_three_fasta_artifacts_with_unmistakable_names():
    assert sorted(p.name for p in INPUTS.glob("*.fasta")) == [
        "aligned_legacy_pseudomsa.fasta", "aligned_muscle5.fasta", "homologs.fasta"]


def test_muscle_alignment_is_an_alignment_of_exactly_the_committed_homologs():
    aligned, homologs = read_fasta(MUSCLE), dict(read_fasta(INPUTS / "homologs.fasta"))
    assert len(aligned) == 1082 and {len(s) for _, s in aligned} == {226}
    assert {h for h, _ in aligned} == set(homologs)
    assert all(s.replace("-", "") == homologs[h] for h, s in aligned)


def test_muscle_alignment_reference_is_reordered_to_row_162_and_found_there_unambiguously():
    aligned = read_fasta(MUSCLE)
    row = find_reference_row(aligned, "P0A1C7")
    assert row == 162
    assert len(aligned[row][1].replace("-", "")) == 94
    # conservation_table matches by substring and takes the first hit: that is only safe
    # while no other id contains the accession
    assert [i for i, (h, _) in enumerate(aligned) if "P0A1C7" in h.split()[0]] == [162]


def test_legacy_alignment_reproduces_the_measured_defect_92_of_94_admitted():
    s = _score(LEGACY)
    assert s["admitted_020"] == 92 and s["n"] == 94
    assert (round(s["pore"], 4), round(s["non_pore"], 4), round(s["ratio"], 3), s["s40_rank"]) == (
        0.6613, 0.528, 1.253, 38)


def test_muscle_alignment_gives_the_contrast_stated_in_provenance():
    s = _score(MUSCLE)
    assert s["ref_aa_40"] == "S" and s["admitted_020"] == 43
    assert (round(s["pore"], 4), round(s["non_pore"], 4), round(s["ratio"], 3), s["s40_rank"]) == (
        0.5158, 0.2271, 2.272, 18)
    text = (INPUTS / "PROVENANCE.md").read_text()
    for needle in ("0.6613", "0.5280", "1.253", "0.5158", "0.2271", "2.272", "38/94", "18/94", "43/94"):
        assert needle in text, needle


def test_provenance_documents_how_to_regenerate_the_muscle_alignment():
    text = (INPUTS / "PROVENANCE.md").read_text()
    assert "muscle 5.3.osxarm64 []" in text
    assert "muscle -align inputs/pdua/homologs.fasta -output inputs/pdua/aligned_muscle5.fasta" in text
    assert hashlib.sha256(MUSCLE.read_bytes()).hexdigest() in text


def test_provenance_states_the_original_table_used_the_fallback_and_ddg_is_unaffected():
    text = " ".join((INPUTS / "PROVENANCE.md").read_text().split())
    assert "originally computed conservation table" in text and "fallback aligner" in text
    assert "found during packaging" in text
    assert "Rosetta ddG values are alignment-independent" in text
    assert "aligned_muscle5.fasta" in text and "canonical" in text


# ── the shipped configs must be able to regenerate the committed alignment ────

def test_shipped_configs_dispatch_align_not_super5_for_the_committed_set():
    """1,082 sequences above super5_above silently picks the approximate -super5 (215 columns)."""
    n = len(read_fasta(INPUTS / "homologs.fasta"))
    for name in ("pdua.yaml", "pduj.yaml"):
        cfg = load_config(CONFIGS / name)
        assert cfg.alignment.super5_above >= n, f"{name}: super5_above={cfg.alignment.super5_above} < {n}"


import pytest  # noqa: E402
import shutil  # noqa: E402


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("muscle") is None, reason="muscle not on PATH")
def test_stage_02_with_the_shipped_config_reproduces_the_committed_alignment_byte_for_byte(tmp_path):
    """End to end: stage 01 from the committed set, stage 02 with configs/pdua.yaml, real MUSCLE.

    Byte-identity holds only for MUSCLE 5.3.osxarm64; a mismatch on another build or platform is an
    aligner difference, not a corrupt committed file (see PROVENANCE.md; the conservation figures
    are the portable check).
    """
    from bmcpore.stages import s02_align

    cfg = load_config(CONFIGS / "pdua.yaml")
    io = StageIO(tmp_path, from_file=INPUTS / "homologs.fasta")
    s01.run(cfg, io)
    res = s02_align.run(cfg, io)
    assert res.meta["fallback_used"] is False and res.meta["mode"] == "align"
    assert res.meta["alignment_length"] == 226 and res.meta["reference_row"] == 162
    assert (tmp_path / "aligned.fasta").read_bytes() == MUSCLE.read_bytes()


def test_provenance_says_byte_identity_is_build_and_platform_specific():
    text = " ".join((INPUTS / "PROVENANCE.md").read_text().split())
    assert "Byte-identity is expected only for the recorded MUSCLE build" in text
    assert "not evidence that the committed file is wrong" in text
    assert "platform-independent check is the scientific one" in text
