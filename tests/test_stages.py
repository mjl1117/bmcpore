"""Stages 01-02 and the stage registry/interface.

Stage collaborators (network fetch, aligner) are replaced in the stage module's
namespace so these tests are offline; the network-marked test at the bottom runs
stage 01 against the real service.
"""
import dataclasses
import hashlib
import json
import logging
import shutil
from pathlib import Path

import pytest

from bmcpore import stages
from bmcpore.align import AlignerUnavailable, AlignmentError, ReferenceNotFound, find_reference_row
from bmcpore.config import AlignmentCfg, StageResult, load_config
from bmcpore.fasta import read_fasta, write_fasta
from bmcpore.io import is_current, write_manifest
from bmcpore.stages import STAGES, StageIO, manifest_path_for
from bmcpore.stages import s01_fetch_homologs as s01
from bmcpore.stages import s02_align as s02
from bmcpore.stages import s09_dock_ligands as s09
from bmcpore.uniprot import FetchError

from .conftest import CONFIGS

REF_HEADER = "sp|P0A1C7|PDUA_SALTY Shell protein"
REF_SEQ = "MQQEALGMVETKGLTAAIEAADAMVKSANV"  # 30 aa; the window is int(18.0)..int(48.0)
HOMOLOGS = [
    ("tr|A0A111|A0A111_X one", "MQQEALGMVETKGLTAAIEAADAMVKSANVMLV"),
    ("tr|A0A222|A0A222_X two", "MNQEALGMVETRGLTAAIEAADAMVKSAN"),
    ("tr|A0A333|A0A333_X too short", "MQQEAL"),
    ("tr|A0A444|A0A444_X dup of one", "MQQEALGMVETKGLTAAIEAADAMVKSANVMLV"),
]


def make_cfg(length=30, cluster="UniRef50_P0A1C7", aligner=None, fallback=False, super5=5000, min_sequences=100):
    base = load_config(CONFIGS / "pdua.yaml")
    return dataclasses.replace(
        base,
        conservation=dataclasses.replace(base.conservation, min_sequences=min_sequences),
        protein=dataclasses.replace(base.protein, length=length, uniref_cluster=cluster),
        alignment=AlignmentCfg(aligner, fallback, super5),
    )


# ── registry and the io argument ──────────────────────────────────────────────

def test_registry_lists_stages_in_order_and_each_is_callable():
    assert list(STAGES) == ["01_fetch_homologs", "02_align", "03_conservation", "04_select_targets", "05_coevolution",
                           "06_prepare_structure", "07_ligand_params", "08_ddg_scan",
                           "09_dock_ligands"]
    assert STAGES["01_fetch_homologs"] is s01.run
    assert STAGES["02_align"] is s02.run


def test_registry_keys_match_each_stage_modules_own_name():
    assert s01.STAGE == "01_fetch_homologs" and s02.STAGE == "02_align"
    assert list(STAGES) == sorted(STAGES), "STAGES must stay in pipeline order (append only)"


def test_stageio_for_regime_defaults_to_out_slash_regime():
    io = StageIO.for_regime(make_cfg())
    assert io.out_dir == Path("out") / "pdua"
    assert io.force is False and io.dry_run is False


def test_stageio_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        StageIO(out_dir=Path("x")).force = True


def test_manifest_path_for_matches_the_path_write_manifest_uses(tmp_path):
    out = tmp_path / "o.fasta"
    out.write_text("x")
    assert write_manifest(out, [], {}, {}) == manifest_path_for(out)


# ── stage 01 ──────────────────────────────────────────────────────────────────

class FakeFetch:
    def __init__(self, ref=(REF_HEADER, REF_SEQ), members=HOMOLOGS, exc=None):
        self.ref, self.members, self.exc = ref, list(members), exc
        self.ref_calls, self.member_calls = [], []

    def fetch_reference(self, accession):
        self.ref_calls.append(accession)
        if self.exc:
            raise self.exc
        return self.ref

    def fetch_cluster_members(self, cluster_id, exclude, max_seqs, info=None):
        self.member_calls.append((cluster_id, exclude, max_seqs))
        if info is not None:
            info.update(release="2026_04", n_raw_hits=len(self.members),
                        query=f"(uniref_cluster_50:{cluster_id}) NOT (accession:{exclude})")
        return list(self.members)


@pytest.fixture
def fetch(monkeypatch):
    f = FakeFetch()
    monkeypatch.setattr(s01, "fetch_reference", f.fetch_reference)
    monkeypatch.setattr(s01, "fetch_cluster_members", f.fetch_cluster_members)
    return f


def test_s01_writes_reference_first_then_filtered_deduped_homologs(fetch, tmp_path):
    res = s01.run(make_cfg(), StageIO(tmp_path))
    out = tmp_path / "homologs.fasta"
    assert isinstance(res, StageResult) and res.stage == "01_fetch_homologs"
    assert res.outputs == [out, tmp_path / "fetch_meta.json"] and res.skipped is False
    recs = read_fasta(out)
    assert recs[0] == (REF_HEADER, REF_SEQ)
    assert [h for h, _ in recs[1:]] == ["tr|A0A111|A0A111_X one", "tr|A0A222|A0A222_X two"]
    assert res.meta["n_fetched"] == 4 and res.meta["n_kept"] == 2
    assert manifest_path_for(out).exists()
    assert fetch.member_calls == [("UniRef50_P0A1C7", "P0A1C7", None)]


def test_s01_second_run_is_a_no_op_and_does_not_touch_the_network(fetch, tmp_path):
    s01.run(make_cfg(), StageIO(tmp_path))
    before = (tmp_path / "homologs.fasta").read_bytes()
    res = s01.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is True and res.outputs == [tmp_path / "homologs.fasta", tmp_path / "fetch_meta.json"]
    assert len(fetch.ref_calls) == 1 and len(fetch.member_calls) == 1
    assert (tmp_path / "homologs.fasta").read_bytes() == before


def test_s01_force_refetches_even_when_current(fetch, tmp_path):
    s01.run(make_cfg(), StageIO(tmp_path))
    res = s01.run(make_cfg(), StageIO(tmp_path, force=True))
    assert res.skipped is False and len(fetch.ref_calls) == 2


def test_s01_changed_cluster_in_config_refetches(fetch, tmp_path):
    s01.run(make_cfg(), StageIO(tmp_path))
    res = s01.run(make_cfg(cluster="UniRef90_P0A1C7"), StageIO(tmp_path))
    assert res.skipped is False and len(fetch.ref_calls) == 2


def test_s01_dry_run_fetches_and_writes_nothing(fetch, tmp_path):
    res = s01.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert fetch.ref_calls == [] and fetch.member_calls == []
    assert list(tmp_path.iterdir()) == []
    assert res.skipped is False and res.outputs == []
    assert res.meta["dry_run"] is True and res.meta["would_run"] is True
    assert res.meta["would_write"] == [str(tmp_path / "homologs.fasta"), str(tmp_path / "fetch_meta.json")]


def test_s01_dry_run_on_a_current_stage_reports_skipped(fetch, tmp_path):
    s01.run(make_cfg(), StageIO(tmp_path))
    res = s01.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.skipped is True and res.meta["would_run"] is False
    assert res.outputs == [tmp_path / "homologs.fasta", tmp_path / "fetch_meta.json"]


def test_s01_dry_run_with_force_says_it_would_run(fetch, tmp_path):
    s01.run(make_cfg(), StageIO(tmp_path))
    res = s01.run(make_cfg(), StageIO(tmp_path, force=True, dry_run=True))
    assert res.skipped is False and res.meta["would_run"] is True
    assert len(fetch.ref_calls) == 1


def test_s01_reference_length_mismatch_fails_and_writes_nothing(fetch, tmp_path):
    with pytest.raises(FetchError, match="94.*30"):
        s01.run(make_cfg(length=94), StageIO(tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_s01_fetch_failure_leaves_no_output(fetch, tmp_path):
    fetch.exc = FetchError("UniProt entry P0A1C7: HTTP 503")
    with pytest.raises(FetchError, match="503"):
        s01.run(make_cfg(), StageIO(tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_s01_failed_forced_refetch_keeps_the_previous_valid_output(fetch, tmp_path):
    s01.run(make_cfg(), StageIO(tmp_path))
    fetch.exc = FetchError("down")
    with pytest.raises(FetchError):
        s01.run(make_cfg(), StageIO(tmp_path, force=True))
    assert s01.run(make_cfg(), StageIO(tmp_path)).skipped is True


def test_s01_null_cluster_is_a_clear_error(fetch, tmp_path):
    with pytest.raises(ValueError, match="uniref_cluster"):
        s01.run(make_cfg(cluster=None), StageIO(tmp_path))


def test_s01_creates_the_output_directory(fetch, tmp_path):
    s01.run(make_cfg(), StageIO(tmp_path / "out" / "pdua"))
    assert (tmp_path / "out" / "pdua" / "homologs.fasta").exists()


def test_s01_crash_before_the_manifest_cannot_leave_a_stale_manifest_claiming_currency(
    fetch, tmp_path, monkeypatch
):
    s01.run(make_cfg(), StageIO(tmp_path))
    fetch.members = [("tr|A0A999|A0A999_X new", "MQQEALGMVETKGLTAAIEAADAMVKSANVMLVK")]

    def boom(*a, **k):
        raise RuntimeError("crash before manifest")

    monkeypatch.setattr(s01, "write_manifest", boom)
    with pytest.raises(RuntimeError):
        s01.run(make_cfg(), StageIO(tmp_path, force=True))
    out = tmp_path / "homologs.fasta"
    assert "A0A999" in out.read_text()  # new content really was written...
    params = {"uniprot": "P0A1C7", "uniref_cluster": "UniRef50_P0A1C7", "max_seqs": None,
              "reference_length": 30, "len_low": 0.6, "len_high": 1.6}
    assert is_current(out, [], params, {}) is False  # ...and the old manifest no longer vouches for it


# ── stage 01: fetch_meta.json and the explicit committed-file opt-in ──────────

def _meta01(tmp_path):
    return json.loads((tmp_path / "fetch_meta.json").read_text())


def test_s01_live_run_writes_fetch_meta_with_release_query_counts_and_source(fetch, tmp_path):
    res = s01.run(make_cfg(), StageIO(tmp_path))
    m = _meta01(tmp_path)
    assert m["source"] == "live"
    assert m["uniprot_release"] == "2026_04"
    assert m["query"] == "(uniref_cluster_50:UniRef50_P0A1C7) NOT (accession:P0A1C7)"
    assert m["n_raw_hits"] == 4 and m["n_kept_homologs"] == 2
    assert m["uniref_cluster"] == "UniRef50_P0A1C7" and m["reference"] == "P0A1C7"
    assert m["input_file"] is None
    assert res.meta["source"] == "live"


def test_s01_live_run_says_plainly_how_many_sequences_it_got(fetch, tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger=s01.__name__):
        s01.run(make_cfg(), StageIO(tmp_path))
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "live" in text and "4 raw hits" in text and "2 kept" in text


def test_s01_default_is_the_live_query_never_a_committed_file(fetch, tmp_path):
    s01.run(make_cfg(), StageIO(tmp_path))
    assert len(fetch.ref_calls) == 1 and len(fetch.member_calls) == 1


@pytest.fixture
def committed(tmp_path):
    """A committed-style input set plus its sibling PROVENANCE.md, outside the output dir."""
    d = tmp_path / "inputs" / "pdua"
    d.mkdir(parents=True)
    f = d / "homologs.fasta"
    # reference deliberately NOT first, to prove the stage puts it first
    write_fasta(f, [HOMOLOGS[0], (REF_HEADER, REF_SEQ), HOMOLOGS[1]])
    (d / "PROVENANCE.md").write_text("why this is committed\n")
    return f


def test_s01_from_file_uses_the_file_without_any_network(fetch, committed, tmp_path):
    out = tmp_path / "out"
    res = s01.run(make_cfg(), StageIO(out, from_file=committed))
    assert fetch.ref_calls == [] and fetch.member_calls == []
    recs = read_fasta(out / "homologs.fasta")
    assert recs[0] == (REF_HEADER, REF_SEQ)
    assert [h for h, _ in recs[1:]] == [HOMOLOGS[0][0], HOMOLOGS[1][0]]
    assert res.skipped is False and res.meta["source"] == "committed_file"


def test_s01_from_file_meta_never_presents_the_set_as_a_fresh_fetch(fetch, committed, tmp_path):
    out = tmp_path / "out"
    s01.run(make_cfg(), StageIO(out, from_file=committed))
    m = _meta01(out)
    assert m["source"] == "committed_file"
    assert m["input_file"] == str(committed)
    assert m["input_sha256"] == hashlib.sha256(committed.read_bytes()).hexdigest()
    assert m["provenance"] == str(committed.parent / "PROVENANCE.md")
    assert m["uniprot_release"] is None and m["query"] is None and m["n_raw_hits"] is None
    assert m["n_kept_homologs"] == 2
    assert "not a fresh fetch" in m["note"]


def test_s01_from_file_does_not_refilter_or_dedup_the_committed_set(fetch, tmp_path):
    f = tmp_path / "h.fasta"
    short = ("tr|S|S_X short", "MQQEAL")  # outside the length window on purpose
    write_fasta(f, [(REF_HEADER, REF_SEQ), short, ("tr|T|T_X same", REF_SEQ)])
    s01.run(make_cfg(), StageIO(tmp_path / "o", from_file=f))
    assert len(read_fasta(tmp_path / "o" / "homologs.fasta")) == 3


def test_s01_from_file_logs_that_it_is_committed_data(fetch, committed, tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger=s01.__name__):
        s01.run(make_cfg(), StageIO(tmp_path / "o", from_file=committed))
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "committed file" in text and "not a live fetch" in text


def test_s01_second_from_file_run_is_a_no_op(fetch, committed, tmp_path):
    io = StageIO(tmp_path / "o", from_file=committed)
    s01.run(make_cfg(), io)
    res = s01.run(make_cfg(), io)
    assert res.skipped is True and res.meta["source"] == "committed_file"


def test_s01_switching_between_live_and_file_always_reruns(fetch, committed, tmp_path):
    out = tmp_path / "o"
    s01.run(make_cfg(), StageIO(out))
    assert s01.run(make_cfg(), StageIO(out, from_file=committed)).skipped is False
    assert _meta01(out)["source"] == "committed_file"
    assert s01.run(make_cfg(), StageIO(out)).skipped is False
    assert _meta01(out)["source"] == "live"


def test_s01_changed_committed_file_content_reruns(fetch, committed, tmp_path):
    io = StageIO(tmp_path / "o", from_file=committed)
    s01.run(make_cfg(), io)
    write_fasta(committed, [(REF_HEADER, REF_SEQ), HOMOLOGS[1]])
    assert s01.run(make_cfg(), io).skipped is False


def test_s01_missing_or_foreign_fetch_meta_forces_a_rerun(fetch, tmp_path):
    s01.run(make_cfg(), StageIO(tmp_path))
    (tmp_path / "fetch_meta.json").unlink()
    assert s01.run(make_cfg(), StageIO(tmp_path)).skipped is False
    d = _meta01(tmp_path)
    d["source"] = "committed_file"
    (tmp_path / "fetch_meta.json").write_text(json.dumps(d))
    assert s01.run(make_cfg(), StageIO(tmp_path)).skipped is False
    assert _meta01(tmp_path)["source"] == "live"


def test_s01_from_file_missing_file_is_a_clear_error(fetch, tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.fasta"):
        s01.run(make_cfg(), StageIO(tmp_path / "o", from_file=tmp_path / "nope.fasta"))
    assert not (tmp_path / "o").exists()


def test_s01_from_file_without_the_reference_fails_and_writes_nothing(fetch, tmp_path):
    f = tmp_path / "h.fasta"
    write_fasta(f, [HOMOLOGS[0], HOMOLOGS[1]])
    with pytest.raises(ReferenceNotFound):
        s01.run(make_cfg(), StageIO(tmp_path / "o", from_file=f))
    assert not (tmp_path / "o").exists()


def test_s01_from_file_reference_of_wrong_length_fails(fetch, committed, tmp_path):
    with pytest.raises(FetchError, match="94.*30"):
        s01.run(make_cfg(length=94), StageIO(tmp_path / "o", from_file=committed))
    assert not (tmp_path / "o").exists()


def test_s01_from_file_dry_run_reads_and_writes_nothing(fetch, committed, tmp_path):
    res = s01.run(make_cfg(), StageIO(tmp_path / "o", from_file=committed, dry_run=True))
    assert not (tmp_path / "o").exists()
    assert res.meta["would_run"] is True and res.meta["source"] == "committed_file"


def test_stageio_for_regime_carries_scope():
    assert StageIO.for_regime(make_cfg(), scope="all").scope == "all"
    assert StageIO.for_regime(make_cfg()).scope == "selected"


def test_the_stageio_default_scope_is_the_one_the_cli_defaults_to():
    """`StageIO.scope` spells `"selected"` as a literal while `cli.py` uses `SCOPES[0]`, because
    `common.py` cannot import stage 08 -- stage 08 imports `common`. The literal is therefore
    deliberate, and this is the pin that makes reordering `SCOPES` fail here rather than silently
    give the CLI and the dataclass two different defaults.
    """
    from bmcpore.stages.s08_ddg_scan import SCOPES
    assert dataclasses.fields(StageIO)
    default = next(f.default for f in dataclasses.fields(StageIO) if f.name == "scope")
    assert default == SCOPES[0] == "selected"


@pytest.mark.parametrize("io_scope, passed, table", [
    ("all", None, "ddg_scan_all.csv"),
    ("selected", None, "ddg_scan_selected.csv"),
    ("all", "selected", "ddg_scan_selected.csv"),   # an explicit argument still wins over io
])
def test_a_scoped_stage_takes_its_scope_from_io_unless_one_is_passed(io_scope, passed, table, tmp_path):
    """Observed through stage 09's own refusal, which names the stage-08 table it would need: the
    file name is scope-templated, so the name in the report is the scope the stage actually used.
    The third case is the one that would pass vacuously if `io` simply overrode the argument."""
    io = StageIO(out_dir=tmp_path, dry_run=True, scope=io_scope)
    args = (load_config(CONFIGS / "pdua.yaml"), io) if passed is None else (
        load_config(CONFIGS / "pdua.yaml"), io, passed)
    res = s09.run(*args)
    assert res.meta["would_run"] is False
    assert table in res.meta["blocked_by"]


def test_stageio_for_regime_carries_from_file():
    io = StageIO.for_regime(make_cfg(), from_file=Path("inputs/pdua/homologs.fasta"))
    assert io.from_file == Path("inputs/pdua/homologs.fasta")
    assert StageIO.for_regime(make_cfg()).from_file is None


# ── stage 02 ──────────────────────────────────────────────────────────────────

class FakeAlign:
    """Replaces s02.align: pads rows, puts the reference LAST, reports a chosen version."""

    def __init__(self):
        self.calls = 0
        self.version = "muscle 5.3.osxarm64 []"
        self.fallback = False
        self.transform = None

    def __call__(self, records, aligner, workdir, allow_fallback, super5_above=5000):
        self.calls += 1
        width = max(len(s) for _, s in records)
        rows = [(h, s + "-" * (width - len(s))) for h, s in records]
        rows = rows[1:] + rows[:1]
        if self.transform:
            rows = self.transform(rows)
        meta = {"aligner": "biopython-pairwise" if self.fallback else "muscle",
                "aligner_version": self.version, "fallback_used": self.fallback,
                "mode": "align", "n_sequences": len(rows), "alignment_length": width}
        if self.version == "unknown":
            meta["aligner_version_warning"] = "could not read the version of muscle"
        if self.fallback:
            meta["fallback_reason"] = "no aligner on PATH"
        return rows, meta


@pytest.fixture
def aln(monkeypatch):
    f = FakeAlign()
    monkeypatch.setattr(s02, "align", f)
    monkeypatch.setattr(s02, "detect_aligner", lambda prefs: "muscle")
    monkeypatch.setattr(s02, "aligner_version", lambda name: f.version)
    return f


@pytest.fixture
def homologs(tmp_path):
    write_fasta(tmp_path / "homologs.fasta", [(REF_HEADER, REF_SEQ), *HOMOLOGS[:2]])
    return tmp_path / "homologs.fasta"


def test_s02_writes_alignment_meta_and_manifest_and_finds_the_moved_reference(aln, homologs, tmp_path):
    res = s02.run(make_cfg(), StageIO(tmp_path))
    out, meta_path = tmp_path / "aligned.fasta", tmp_path / "align_meta.json"
    assert res.stage == "02_align" and res.skipped is False and res.outputs == [out, meta_path]
    meta = json.loads(meta_path.read_text())
    assert meta["fallback_used"] is False
    assert meta["aligner"] == "muscle" and meta["aligner_version"] == "muscle 5.3.osxarm64 []"
    assert meta["reference"] == "P0A1C7"
    assert meta["reference_row"] == 2 == find_reference_row(read_fasta(out), "P0A1C7")
    assert manifest_path_for(out).exists()
    assert res.meta["fallback_used"] is False


def test_s02_second_run_is_a_no_op(aln, homologs, tmp_path):
    s02.run(make_cfg(), StageIO(tmp_path))
    res = s02.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is True and aln.calls == 1
    assert res.outputs == [tmp_path / "aligned.fasta", tmp_path / "align_meta.json"]
    assert res.meta["fallback_used"] is False  # carried even when the stage no-ops


def test_s02_rerun_when_homologs_content_changes(aln, homologs, tmp_path):
    s02.run(make_cfg(), StageIO(tmp_path))
    write_fasta(homologs, [(REF_HEADER, REF_SEQ), HOMOLOGS[0]])
    assert s02.run(make_cfg(), StageIO(tmp_path)).skipped is False and aln.calls == 2


def test_s02_rerun_when_aligner_version_changes(aln, homologs, tmp_path):
    s02.run(make_cfg(), StageIO(tmp_path))
    aln.version = "muscle 5.4.osxarm64 []"
    assert s02.run(make_cfg(), StageIO(tmp_path)).skipped is False and aln.calls == 2


def test_s02_rerun_when_fallback_permission_changes(aln, homologs, tmp_path):
    s02.run(make_cfg(), StageIO(tmp_path))
    assert s02.run(make_cfg(fallback=True), StageIO(tmp_path)).skipped is False


def test_s02_unknown_aligner_version_is_never_treated_as_current(aln, homologs, tmp_path):
    """'unknown' == 'unknown' would make every later run look fresh whatever binary is installed."""
    aln.version = "unknown"
    first = s02.run(make_cfg(), StageIO(tmp_path))
    assert first.meta["aligner_version"] == "unknown"
    assert "aligner_version_warning" in first.meta
    tools = json.loads(manifest_path_for(tmp_path / "aligned.fasta").read_text())["tools"]
    assert tools["aligner_version"] == "unknown"
    # the manifest on its own WOULD call this current: only the stage's guard forces the rerun
    params = {"aligner": None, "allow_pairwise_fallback": False, "super5_above": 5000, "reference": "P0A1C7"}
    assert is_current(tmp_path / "aligned.fasta", [homologs], params, tools,
                      outputs=[tmp_path / "aligned.fasta", tmp_path / "align_meta.json"]) is True
    second = s02.run(make_cfg(), StageIO(tmp_path))
    assert second.skipped is False and aln.calls == 2
    assert "version" in second.meta["rerun_reason"]


def test_s02_known_version_after_unknown_reruns_and_then_settles(aln, homologs, tmp_path):
    aln.version = "unknown"
    s02.run(make_cfg(), StageIO(tmp_path))
    aln.version = "muscle 5.3.osxarm64 []"
    assert s02.run(make_cfg(), StageIO(tmp_path)).skipped is False
    assert s02.run(make_cfg(), StageIO(tmp_path)).skipped is True


def test_s02_missing_sidecar_meta_forces_a_rerun(aln, homologs, tmp_path):
    s02.run(make_cfg(), StageIO(tmp_path))
    (tmp_path / "align_meta.json").unlink()
    assert s02.run(make_cfg(), StageIO(tmp_path)).skipped is False
    assert (tmp_path / "align_meta.json").exists()


def test_s02_sidecar_without_fallback_used_forces_a_rerun(aln, homologs, tmp_path):
    s02.run(make_cfg(), StageIO(tmp_path))
    p = tmp_path / "align_meta.json"
    d = json.loads(p.read_text())
    del d["fallback_used"]
    p.write_text(json.dumps(d))
    assert s02.run(make_cfg(), StageIO(tmp_path)).skipped is False
    assert json.loads(p.read_text())["fallback_used"] is False


def test_s02_force_reruns(aln, homologs, tmp_path):
    s02.run(make_cfg(), StageIO(tmp_path))
    assert s02.run(make_cfg(), StageIO(tmp_path, force=True)).skipped is False and aln.calls == 2


def test_s02_dry_run_runs_nothing_and_writes_nothing(aln, homologs, tmp_path):
    res = s02.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert aln.calls == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["homologs.fasta"]
    assert res.meta["dry_run"] is True and res.meta["would_run"] is True and res.outputs == []


# ── stage 02 dry run: a question, not an attempt (no patching of the aligner functions) ──

@pytest.fixture
def run_spy(monkeypatch):
    """Spy at the real seam: every subprocess.run issued through bmcpore.align."""
    import subprocess as sp

    calls, real = [], sp.run

    def spy(cmd, *a, **k):
        calls.append(list(cmd))
        return real(cmd, *a, **k)

    monkeypatch.setattr("bmcpore.align.subprocess.run", spy)
    return calls


@pytest.fixture
def path_with_fake_muscle(tmp_path, monkeypatch):
    """PATH holds only a fake `muscle` that records being executed, so any launch is visible."""
    bindir, marker = tmp_path / "bin", tmp_path / "muscle_was_executed"
    bindir.mkdir()
    exe = bindir / "muscle"
    exe.write_text(f"#!/bin/sh\n: > {marker}\necho 'muscle 5.3.fake []'\n")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    return marker


@pytest.fixture
def empty_path(tmp_path, monkeypatch):
    d = tmp_path / "emptybin"
    d.mkdir()
    monkeypatch.setenv("PATH", str(d))


def test_s02_dry_run_starts_no_subprocess_not_even_a_version_probe(
    homologs, tmp_path, run_spy, path_with_fake_muscle
):
    res = s02.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert run_spy == [], f"dry run launched {run_spy}"
    assert not path_with_fake_muscle.exists()
    assert res.meta["dry_run"] is True and res.meta["would_run"] is True and res.outputs == []
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != "bin") == ["homologs.fasta"]


def test_s02_dry_run_with_no_aligner_returns_a_blocked_plan_instead_of_raising(
    homologs, tmp_path, run_spy, empty_path
):
    res = s02.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.skipped is False and res.outputs == []
    assert res.meta["would_run"] is False
    assert "allow_pairwise_fallback" in res.meta["blocked_by"]
    assert run_spy == []


def test_s02_dry_run_with_no_aligner_but_fallback_allowed_plans_the_fallback(
    homologs, tmp_path, run_spy, empty_path
):
    res = s02.run(make_cfg(fallback=True), StageIO(tmp_path, dry_run=True))
    assert res.meta["would_run"] is True and "blocked_by" not in res.meta
    assert res.meta["fallback_would_be_used"] is True
    assert run_spy == []


def test_s02_dry_run_on_current_output_says_nothing_to_do_even_with_no_aligner_installed(
    aln, homologs, tmp_path, monkeypatch, run_spy
):
    s02.run(make_cfg(), StageIO(tmp_path))  # produce a current output with the patched aligner
    monkeypatch.undo()                        # now remove every patch: the machine has no aligner
    empty = tmp_path / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setattr("bmcpore.align.subprocess.run", lambda cmd, *a, **k: run_spy.append(cmd))
    res = s02.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.skipped is True and res.meta["would_run"] is False
    assert res.outputs == [tmp_path / "aligned.fasta", tmp_path / "align_meta.json"]
    assert "not checked" in res.meta["tool_check"]
    assert run_spy == []


def test_s02_dry_run_never_treats_a_recorded_unknown_version_as_current(
    aln, homologs, tmp_path, monkeypatch, run_spy
):
    aln.version = "unknown"
    s02.run(make_cfg(), StageIO(tmp_path))
    monkeypatch.undo()
    empty = tmp_path / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    res = s02.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.skipped is False and "version" in res.meta["rerun_reason"]
    assert "blocked_by" in res.meta  # and, with no aligner, it is reported rather than raised


def test_s02_dry_run_on_current_stage_reports_skipped(aln, homologs, tmp_path):
    s02.run(make_cfg(), StageIO(tmp_path))
    res = s02.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.skipped is True and res.meta["would_run"] is False and aln.calls == 1


def test_s02_dry_run_without_input_says_so_instead_of_crashing(aln, tmp_path):
    res = s02.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.meta["would_run"] is False and "01_fetch_homologs" in res.meta["blocked_by"]


def test_s02_missing_input_names_stage_01(aln, tmp_path):
    with pytest.raises(FileNotFoundError, match="01_fetch_homologs"):
        s02.run(make_cfg(), StageIO(tmp_path))


def test_s02_no_aligner_and_fallback_not_allowed_raises_and_writes_nothing(homologs, tmp_path, monkeypatch):
    monkeypatch.setattr(s02, "detect_aligner", lambda prefs: None)
    with pytest.raises(AlignerUnavailable, match="allow_pairwise_fallback"):
        s02.run(make_cfg(), StageIO(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["homologs.fasta"]


def test_s02_fallback_opt_in_stamps_the_flag_into_every_artifact(homologs, tmp_path, monkeypatch):
    """Real fallback, no fake: opt in, and the flag must reach meta, sidecar and manifest."""
    monkeypatch.setattr(s02, "detect_aligner", lambda prefs: None)
    monkeypatch.setattr("bmcpore.align.detect_aligner", lambda prefs: None)
    res = s02.run(make_cfg(fallback=True), StageIO(tmp_path))
    assert res.meta["fallback_used"] is True
    side = s02.load_align_meta(tmp_path / "align_meta.json")
    assert side["fallback_used"] is True and side["aligner"] == "biopython-pairwise"
    tools = json.loads(manifest_path_for(tmp_path / "aligned.fasta").read_text())["tools"]
    assert tools["aligner"] == "biopython-pairwise"
    again = s02.run(make_cfg(fallback=True), StageIO(tmp_path))
    assert again.skipped is True and again.meta["fallback_used"] is True


def test_s02_reference_missing_from_alignment_fails_before_writing(aln, homologs, tmp_path):
    aln.transform = lambda rows: [(h.replace("|P0A1C7|", "|Q00000|"), s) for h, s in rows]
    with pytest.raises(ReferenceNotFound):
        s02.run(make_cfg(), StageIO(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["homologs.fasta"]


def test_s02_reference_with_wrong_length_fails_before_writing(aln, homologs, tmp_path):
    with pytest.raises(AlignmentError, match="94.*30"):
        s02.run(make_cfg(length=94), StageIO(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["homologs.fasta"]


def test_s02_unreadable_aligner_version_does_not_abort_the_stage(aln, homologs, tmp_path):
    aln.version = "unknown"
    res = s02.run(make_cfg(), StageIO(tmp_path))
    assert (tmp_path / "aligned.fasta").exists() and res.skipped is False


def test_s02_crash_before_the_manifest_cannot_leave_a_stale_manifest(aln, homologs, tmp_path, monkeypatch):
    s02.run(make_cfg(), StageIO(tmp_path))
    real = s02.write_manifest

    def boom(*a, **k):
        raise RuntimeError("crash before manifest")

    monkeypatch.setattr(s02, "write_manifest", boom)
    with pytest.raises(RuntimeError):
        s02.run(make_cfg(), StageIO(tmp_path, force=True))
    monkeypatch.setattr(s02, "write_manifest", real)
    assert s02.run(make_cfg(), StageIO(tmp_path)).skipped is False


def test_s02_aligner_crash_with_fallback_allowed_still_fails_and_writes_nothing(homologs, tmp_path, monkeypatch):
    """Opting in covers a MISSING aligner only; a crashing one must not degrade silently."""
    monkeypatch.setattr(s02, "detect_aligner", lambda prefs: "muscle")
    monkeypatch.setattr(s02, "aligner_version", lambda name: "muscle 5.3.osxarm64 []")
    monkeypatch.setattr("bmcpore.align.detect_aligner", lambda prefs: "muscle")
    monkeypatch.setattr("bmcpore.align.aligner_version", lambda name: "muscle 5.3.osxarm64 []")

    def crash(cmd, **kw):
        import subprocess
        return subprocess.CompletedProcess(cmd, 1, "", "FATAL: boom")

    monkeypatch.setattr("bmcpore.align.subprocess.run", crash)
    with pytest.raises(AlignmentError, match="boom"):
        s02.run(make_cfg(fallback=True), StageIO(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["homologs.fasta"]


def test_s02_fallback_flag_survives_the_skip_path_and_cannot_be_read_as_false(homologs, tmp_path, monkeypatch):
    monkeypatch.setattr(s02, "detect_aligner", lambda prefs: None)
    monkeypatch.setattr("bmcpore.align.detect_aligner", lambda prefs: None)
    s02.run(make_cfg(fallback=True), StageIO(tmp_path))
    skipped = s02.run(make_cfg(fallback=True), StageIO(tmp_path))
    assert skipped.skipped is True and skipped.meta["fallback_used"] is True
    assert s02.load_align_meta(tmp_path / "align_meta.json")["fallback_used"] is True


def test_load_align_meta_rejects_missing_or_non_bool_fallback_flag(tmp_path):
    p = tmp_path / "align_meta.json"
    p.write_text(json.dumps({"aligner": "muscle"}))
    with pytest.raises(ValueError, match="fallback_used"):
        s02.load_align_meta(p)
    p.write_text(json.dumps({"aligner": "muscle", "fallback_used": "false"}))
    with pytest.raises(ValueError, match="fallback_used"):
        s02.load_align_meta(p)
    p.write_text(json.dumps({"aligner": "muscle", "fallback_used": False}))
    assert s02.load_align_meta(p)["fallback_used"] is False


# ── end to end with the real aligner (skips visibly when absent) ──────────────

@pytest.mark.skipif(shutil.which("muscle") is None, reason="muscle not on PATH")
def test_real_muscle_through_stage_02(homologs, tmp_path):
    res = s02.run(make_cfg(), StageIO(tmp_path))
    assert res.meta["fallback_used"] is False and res.meta["aligner_version"].lower().startswith("muscle 5")
    aligned = read_fasta(tmp_path / "aligned.fasta")
    row = find_reference_row(aligned, "P0A1C7")
    assert aligned[row][1].replace("-", "") == REF_SEQ
    assert s02.run(make_cfg(), StageIO(tmp_path)).skipped is True


# ── network ───────────────────────────────────────────────────────────────────

@pytest.mark.network
def test_real_stage_01_fetches_pdua_and_its_cluster(tmp_path):
    cfg = load_config(CONFIGS / "pdua.yaml")
    res = s01.run(cfg, StageIO(tmp_path))
    recs = read_fasta(tmp_path / "homologs.fasta")
    assert "P0A1C7" in recs[0][0].split()[0].split("|") and len(recs[0][1]) == 94
    assert len(recs) > 10 and res.meta["n_kept"] == len(recs) - 1
    assert all("|P0A1C7|" not in h for h, _ in recs[1:])
    m = json.loads((tmp_path / "fetch_meta.json").read_text())
    assert m["source"] == "live" and m["uniprot_release"]  # a real release string, e.g. 2026_04
    assert m["query"] == "(uniref_cluster_50:UniRef50_P0A1C7) NOT (accession:P0A1C7)"
    assert m["n_raw_hits"] >= m["n_kept_homologs"] > 0
    assert s01.run(cfg, StageIO(tmp_path)).skipped is True


# ── stage 01: a gutted homolog set is flagged loudly, never refused ──────────

def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_s01_warns_loudly_when_the_set_is_below_min_sequences_but_still_writes(fetch, tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger=s01.__name__):
        res = s01.run(make_cfg(min_sequences=100), StageIO(tmp_path))
    assert res.skipped is False and (tmp_path / "homologs.fasta").exists()
    msgs = _warnings(caplog)
    assert len(msgs) == 1 and "3 sequences" in msgs[0] and "min_sequences" in msgs[0] and "100" in msgs[0]
    assert res.meta["below_min_sequences"] is True and res.meta["min_sequences"] == 100
    assert _meta01(tmp_path)["below_min_sequences"] is True


def test_s01_does_not_warn_when_the_set_meets_min_sequences(fetch, tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger=s01.__name__):
        res = s01.run(make_cfg(min_sequences=3), StageIO(tmp_path))  # reference + 2 homologs == 3
    assert _warnings(caplog) == [] and res.meta["below_min_sequences"] is False


def test_s01_committed_file_below_min_sequences_also_warns(fetch, committed, tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger=s01.__name__):
        res = s01.run(make_cfg(min_sequences=100), StageIO(tmp_path / "out", from_file=committed))
    assert len(_warnings(caplog)) == 1 and res.meta["below_min_sequences"] is True


def test_s01_no_op_rewarns_when_min_sequences_was_raised_and_never_refetches(fetch, tmp_path, caplog):
    s01.run(make_cfg(min_sequences=3), StageIO(tmp_path))  # 3 sequences, enough for 3
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=s01.__name__):
        res = s01.run(make_cfg(min_sequences=100), StageIO(tmp_path))
    assert res.skipped is True and len(fetch.member_calls) == 1  # a threshold tweak must not re-fetch
    assert len(_warnings(caplog)) == 1 and "100" in _warnings(caplog)[0]
    assert res.meta["min_sequences"] == 100 and res.meta["below_min_sequences"] is True


def test_s01_no_op_is_quiet_when_the_set_is_deep_enough(fetch, tmp_path, caplog):
    s01.run(make_cfg(min_sequences=3), StageIO(tmp_path))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=s01.__name__):
        res = s01.run(make_cfg(min_sequences=3), StageIO(tmp_path))
    assert res.skipped is True and _warnings(caplog) == []
    assert res.meta["below_min_sequences"] is False
