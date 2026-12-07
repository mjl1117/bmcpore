"""Alignment dispatch and reference-row lookup.

The pairwise fallback must be refused unless explicitly opted in, and must
stamp ``fallback_used`` when it runs: in the original notebook it ran
silently and compressed the mutability distribution until a ``>= 0.20`` filter
admitted 92 of 94 positions.

Most tests drive ``align()`` through a fake ``subprocess.run`` so they are
offline and need no aligner binary; the ``real_*`` tests run the installed
tools and skip (visibly) when a tool is not on PATH.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

from bmcpore import align as align_mod
from bmcpore.align import (
    AlignerUnavailable,
    AlignmentError,
    ReferenceNotFound,
    _clustalo_cmd,
    _muscle_cmd,
    align,
    aligner_version,
    detect_aligner,
    find_reference_row,
)
from bmcpore.fasta import read_fasta, write_fasta

REF_SEQ = "MQQEALGMVETKGLTAAIEAADAMVKSANV"
RECORDS = [
    ("sp|P0A1C7|PDUA_SALTY Shell protein", REF_SEQ),
    ("tr|A0A111|A0A111_X homolog one", "MQQEALGMVETKGLTAAIEAADAMVKSANVMLV"),
    ("tr|A0A222|A0A222_X homolog two", "MNQEALGMVETRGLTAAIEAADAMVKSAN"),
    ("tr|A0A333|A0A333_X homolog three", "MQQDALGMVETKGLSAAIEAADAMVKSANV"),
]
V5 = "muscle 5.3.osxarm64 []\nBuilt Jul 31 2025 00:34:33\n"


# ── Review Focus 2: selecting the wrong row silently renumbers every residue ───

def test_reference_not_found_raises():
    with pytest.raises(ReferenceNotFound, match="P0A1C7"):
        find_reference_row([("other|A", "ACDE")], "P0A1C7")


def test_reference_match_is_not_a_loose_substring():
    recs = [("sp|XP0A1C7Z|DECOY", "AAAA"), ("sp|P0A1C7|PDUA", "ACDE")]
    assert find_reference_row(recs, "P0A1C7") == 1


def test_ambiguous_reference_match_raises():
    recs = [("a|P0A1C7|x", "AA"), ("b|P0A1C7|y", "CC")]
    with pytest.raises(ReferenceNotFound, match="ambiguous") as ei:
        find_reference_row(recs, "P0A1C7")
    assert "0" in str(ei.value) and "1" in str(ei.value)  # names the competing rows


def test_reference_reordered_to_row_162_is_found_there():
    """The measurement run: MUSCLE moved the reference to row 162 of the alignment."""
    recs = [(f"tr|A{i:05d}|HOM_{i}", "AC") for i in range(200)]
    recs[162] = ("sp|P0A1C7|PDUA_SALTY Shell protein", "AC")
    assert find_reference_row(recs, "P0A1C7") == 162


def test_bare_id_and_description_after_whitespace_both_match_the_id_field():
    assert find_reference_row([("x|Q|Y", "A"), ("P0A1C7", "A")], "P0A1C7") == 1
    assert find_reference_row([("x|Q|Y", "A"), ("sp|P0A1C7|PDUA_SALTY Shell OS=Z", "A")], "P0A1C7") == 1


def test_accession_mentioned_only_in_a_description_is_not_a_match():
    recs = [("sp|Q1|X homolog of |P0A1C7| PduA", "AA"), ("sp|P0A1C7|PDUA", "CC")]
    assert find_reference_row(recs, "P0A1C7") == 1


def test_reference_match_is_case_sensitive():
    with pytest.raises(ReferenceNotFound):
        find_reference_row([("sp|p0a1c7|pdua", "AA")], "P0A1C7")


def test_empty_alignment_raises_reference_not_found():
    with pytest.raises(ReferenceNotFound, match="P0A1C7"):
        find_reference_row([], "P0A1C7")


# ── command construction ──────────────────────────────────────────────────────

def test_clustalo_command_never_passes_threads():
    cmd = _clustalo_cmd(Path("i.fa"), Path("o.fa"))
    assert "threads" not in " ".join(cmd).lower()
    assert cmd == ["clustalo", "-i", "i.fa", "-o", "o.fa", "--outfmt=fasta", "--force"]


def test_muscle_command_uses_v5_syntax():
    cmd = _muscle_cmd(Path("i.fa"), Path("o.fa"), mode="align")
    assert "-align" in cmd and "-output" in cmd
    assert "-in" not in cmd and "-out" not in cmd
    assert cmd == ["muscle", "-align", "i.fa", "-output", "o.fa"]


def test_muscle_super5_command():
    assert _muscle_cmd(Path("i.fa"), Path("o.fa"), mode="super5") == [
        "muscle", "-super5", "i.fa", "-output", "o.fa"
    ]


def test_muscle_cmd_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode"):
        _muscle_cmd(Path("i.fa"), Path("o.fa"), mode="fast")


# ── a fake aligner process ────────────────────────────────────────────────────

class FakeTool:
    """Stands in for subprocess.run: answers version probes, 'aligns' by padding."""

    def __init__(self, version=V5, version_rc=0, rc=0, stderr="", transform=None, version_exc=None,
                 write=True):
        self.version, self.version_rc, self.rc, self.write = version, version_rc, rc, write
        self.stderr, self.transform, self.version_exc = stderr, transform, version_exc
        self.calls = []

    def __call__(self, cmd, **kw):
        assert isinstance(cmd, list), "subprocess must get an argument list, never a shell string"
        assert not kw.get("shell"), "shell=True is forbidden"
        self.calls.append(list(cmd))
        if cmd[1] in ("-version", "--version"):
            if self.version_exc:
                raise self.version_exc
            return subprocess.CompletedProcess(cmd, self.version_rc, self.version, "")
        if self.rc != 0:
            return subprocess.CompletedProcess(cmd, self.rc, "", self.stderr)
        if "-output" in cmd:
            inp, out = cmd[2], cmd[cmd.index("-output") + 1]
        else:
            inp, out = cmd[cmd.index("-i") + 1], cmd[cmd.index("-o") + 1]
        if not self.write:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        recs = read_fasta(inp)
        width = max(len(s) for _, s in recs)
        aligned = [(h, s + "-" * (width - len(s))) for h, s in recs]
        if self.transform:
            aligned = self.transform(aligned)
        write_fasta(out, aligned)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    @property
    def align_calls(self):
        return [c for c in self.calls if c[1] not in ("-version", "--version")]


@pytest.fixture
def tool(monkeypatch):
    """Install a FakeTool as subprocess.run with 'muscle' found on PATH."""
    t = FakeTool()
    monkeypatch.setattr(align_mod.subprocess, "run", t)
    monkeypatch.setattr(align_mod.shutil, "which", lambda n: f"/fake/bin/{n}")
    return t


# ── dispatch and the refused fallback ─────────────────────────────────────────

def test_detect_aligner_returns_first_available_in_preference_order(monkeypatch):
    monkeypatch.setattr(align_mod.shutil, "which", lambda n: "/x" if n in ("muscle", "clustalo") else None)
    assert detect_aligner(["muscle5", "muscle", "clustalo"]) == "muscle"
    assert detect_aligner(["clustalo"]) == "clustalo"
    assert detect_aligner(["muscle5"]) is None


def test_align_refuses_pairwise_fallback_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr(align_mod, "detect_aligner", lambda p: None)
    ran = []
    monkeypatch.setattr(align_mod.subprocess, "run", lambda *a, **k: ran.append(a))
    with pytest.raises(AlignerUnavailable, match="allow_pairwise_fallback"):
        align(RECORDS, aligner=None, workdir=tmp_path, allow_fallback=False)
    assert ran == []
    assert list(tmp_path.iterdir()) == []  # nothing was produced that could look like a result


def test_fallback_when_opted_in_sets_flag_on_metadata(monkeypatch, tmp_path):
    monkeypatch.setattr(align_mod, "detect_aligner", lambda p: None)
    recs, meta = align(RECORDS, aligner=None, workdir=tmp_path, allow_fallback=True)
    assert meta["fallback_used"] is True
    assert meta["aligner"] == "biopython-pairwise"
    assert meta["aligner_version"].startswith("biopython ")
    assert "fallback_reason" in meta


def test_fallback_output_is_reference_anchored_and_keeps_headers_and_order(monkeypatch, tmp_path):
    monkeypatch.setattr(align_mod, "detect_aligner", lambda p: None)
    recs, _ = align(RECORDS, aligner=None, workdir=tmp_path, allow_fallback=True)
    assert [h for h, _ in recs] == [h for h, _ in RECORDS]
    assert recs[0][1] == REF_SEQ
    assert {len(s) for _, s in recs} == {len(REF_SEQ)}
    # homolog two is one residue short at the C-terminus: it must be gapped there, not padded elsewhere
    assert recs[2][1].startswith("MNQEALGMVETRG") and recs[2][1].endswith("-")


def test_fallback_is_never_used_when_a_real_aligner_is_available(tool, tmp_path):
    _, meta = align(RECORDS, aligner=None, workdir=tmp_path, allow_fallback=True)
    assert meta["fallback_used"] is False
    assert meta["aligner"] == "muscle5"  # first preference found by the fake `which`


def test_named_aligner_missing_from_path_is_refused_not_substituted(monkeypatch, tmp_path):
    monkeypatch.setattr(align_mod.shutil, "which", lambda n: None)
    with pytest.raises(AlignerUnavailable, match="clustalo.*allow_pairwise_fallback"):
        align(RECORDS, aligner="clustalo", workdir=tmp_path, allow_fallback=False)


def test_named_aligner_missing_falls_back_only_when_opted_in_and_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(align_mod.shutil, "which", lambda n: None)
    _, meta = align(RECORDS, aligner="clustalo", workdir=tmp_path, allow_fallback=True)
    assert meta["fallback_used"] is True
    assert "clustalo" in meta["fallback_reason"]


def test_aligner_runtime_failure_is_an_error_never_a_silent_fallback(tool, tmp_path):
    tool.rc, tool.stderr = 1, "FATAL: boom"
    with pytest.raises(AlignmentError, match="boom"):
        align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=True)


def test_exit_zero_without_an_output_file_is_an_error_even_if_a_stale_one_exists(tool, tmp_path):
    (tmp_path / "aligner_output.fasta").write_text(">stale\nAAAA\n")
    tool.write = False
    with pytest.raises(AlignmentError, match="no output"):
        align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=False)


def test_unsupported_aligner_name_is_rejected(tool, tmp_path):
    with pytest.raises(ValueError, match="mafft"):
        align(RECORDS, aligner="mafft", workdir=tmp_path, allow_fallback=True)


def test_fewer_than_two_records_is_rejected(tool, tmp_path):
    with pytest.raises(ValueError, match="at least 2"):
        align(RECORDS[:1], aligner="muscle", workdir=tmp_path, allow_fallback=False)


# ── tool selection through align() ────────────────────────────────────────────

def test_muscle_below_threshold_uses_align_and_above_uses_super5(tool, tmp_path):
    _, meta = align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=False, super5_above=4)
    assert tool.align_calls[-1][1] == "-align" and meta["mode"] == "align"
    _, meta = align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=False, super5_above=3)
    assert tool.align_calls[-1][1] == "-super5" and meta["mode"] == "super5"


def test_default_super5_threshold_does_not_switch_a_1001_sequence_set_to_the_approximate_mode(tool, tmp_path):
    """The same trap as the config default: the old 1000 sent the 1,082-sequence set to -super5."""
    recs = [(f"tr|A{i:04d}|X_{i}", "ACDEFGHIKL") for i in range(1001)]
    _, meta = align(recs, aligner="muscle", workdir=tmp_path, allow_fallback=False)
    assert meta["mode"] == "align" and tool.align_calls[-1][1] == "-align"


def test_clustalo_through_align_never_receives_threads(tool, tmp_path):
    tool.version = "1.2.4\n"
    align(RECORDS, aligner="clustalo", workdir=tmp_path, allow_fallback=False)
    cmd = tool.align_calls[-1]
    assert cmd[0].endswith("clustalo")
    assert "threads" not in " ".join(cmd).lower()


def test_muscle_v3_is_refused_rather_than_run_with_v5_flags(tool, tmp_path):
    tool.version = "MUSCLE v3.8.1551 by Robert C. Edgar\n"
    with pytest.raises(AlignerUnavailable, match="MUSCLE 5"):
        align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=True)
    assert tool.align_calls == []


# ── metadata and version capture ──────────────────────────────────────────────

def test_metadata_records_aligner_version_mode_and_shape(tool, tmp_path):
    recs, meta = align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=False)
    assert meta["aligner"] == "muscle"
    assert meta["aligner_version"] == "muscle 5.3.osxarm64 []"  # first line only, not the build banner
    assert meta["fallback_used"] is False
    assert meta["n_sequences"] == 4
    assert meta["alignment_length"] == len(recs[0][1])
    assert "aligner_version_warning" not in meta


def test_version_flag_failure_records_unknown_with_a_warning_and_still_aligns(tool, tmp_path):
    tool.version_rc = 2
    recs, meta = align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=False)
    assert meta["aligner_version"] == "unknown"
    assert "version" in meta["aligner_version_warning"]
    assert len(recs) == 4


@pytest.mark.parametrize(
    "kwargs",
    [dict(version=""), dict(version_rc=1), dict(version_exc=OSError("gone")),
     dict(version_exc=subprocess.TimeoutExpired("muscle", 30))],
)
def test_aligner_version_is_unknown_for_every_probe_failure(monkeypatch, kwargs):
    monkeypatch.setattr(align_mod.subprocess, "run", FakeTool(**kwargs))
    assert aligner_version("muscle") == "unknown"


def test_aligner_version_reads_clustalo_and_biopython():
    # Replace subprocess for clustalo; biopython needs none
    assert aligner_version("biopython-pairwise").startswith("biopython ")


def test_aligner_version_for_clustalo(monkeypatch):
    monkeypatch.setattr(align_mod.subprocess, "run", FakeTool(version="1.2.4\n"))
    assert aligner_version("clustalo") == "1.2.4"


# ── output integrity: the aligner's answer is verified, not trusted ───────────

def test_aligner_dropping_a_record_is_detected(tool, tmp_path):
    tool.transform = lambda recs: recs[:-1]
    with pytest.raises(AlignmentError, match="3 records.*4"):
        align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=False)


def test_aligner_altering_residues_is_detected(tool, tmp_path):
    tool.transform = lambda recs: [(h, s.replace("M", "L", 1)) for h, s in recs]
    with pytest.raises(AlignmentError, match="residues"):
        align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=False)


def test_ragged_alignment_is_detected(tool, tmp_path):
    tool.transform = lambda recs: [recs[0], *[(h, s + "-") for h, s in recs[1:]]]
    with pytest.raises(AlignmentError, match="equal length"):
        align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=False)


def test_truncated_headers_in_output_are_restored_from_the_input(tool, tmp_path):
    tool.transform = lambda recs: [(h.split()[0], s) for h, s in recs]
    recs, _ = align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=False)
    assert [h for h, _ in recs] == [h for h, _ in RECORDS]


def test_duplicate_ids_in_input_are_rejected_before_running(tool, tmp_path):
    dup = [RECORDS[0], RECORDS[1], ("tr|A0A111|A0A111_X second copy", "ACDE")]
    with pytest.raises(ValueError, match="duplicate"):
        align(dup, aligner="muscle", workdir=tmp_path, allow_fallback=False)
    assert tool.align_calls == []


def test_reordered_output_keeps_every_header_with_its_own_sequence(tool, tmp_path):
    tool.transform = lambda recs: list(reversed(recs))
    recs, _ = align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=False)
    assert [h for h, _ in recs] == [h for h, _ in reversed(RECORDS)]
    by_header = dict(recs)
    assert by_header[RECORDS[0][0]].replace("-", "") == REF_SEQ
    assert find_reference_row(recs, "P0A1C7") == 3


# ── real tools (skip visibly when not installed) ──────────────────────────────

needs_muscle = pytest.mark.skipif(shutil.which("muscle") is None, reason="muscle not on PATH")
needs_clustalo = pytest.mark.skipif(shutil.which("clustalo") is None, reason="clustalo not on PATH")


@needs_muscle
def test_real_muscle5_aligns_and_preserves_every_sequence(tmp_path):
    recs, meta = align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=False)
    assert meta["fallback_used"] is False
    assert meta["aligner_version"].lower().startswith("muscle 5")
    assert {s.replace("-", "") for _, s in recs} == {s for _, s in RECORDS}
    assert len({len(s) for _, s in recs}) == 1


@needs_muscle
def test_real_muscle5_super5_mode(tmp_path):
    _, meta = align(RECORDS, aligner="muscle", workdir=tmp_path, allow_fallback=False, super5_above=1)
    assert meta["mode"] == "super5"


@needs_clustalo
def test_real_clustalo_runs_without_the_threads_flag_that_killed_it_before(tmp_path):
    recs, meta = align(RECORDS, aligner="clustalo", workdir=tmp_path, allow_fallback=False)
    assert meta["aligner_version"] == "1.2.4" or meta["aligner_version"][0].isdigit()
    assert {s.replace("-", "") for _, s in recs} == {s for _, s in RECORDS}
