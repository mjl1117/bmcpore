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
    aligned, homologs = read_fasta(INPUTS / "aligned.fasta"), read_fasta(INPUTS / "homologs.fasta")
    assert len(aligned) == len(homologs) == 1082
    for (ha, sa), (hh, sh) in zip(aligned, homologs):
        assert ha == hh and sh == sa.replace("-", "")
    assert not any("-" in s for _, s in homologs)


def test_aligned_file_is_rectangular_with_the_reference_first_at_94_residues():
    aligned = read_fasta(INPUTS / "aligned.fasta")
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
    for name in ("aligned.fasta", "homologs.fasta"):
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
