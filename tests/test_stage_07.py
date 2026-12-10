"""Stage 07: ligand params, with PubChem and Rosetta's script both replaced.

Rosetta's ``molfile_to_params.py`` is not available on the reference machine and is never vendored, so no
test here (or anywhere) produces a real params file. The stand-in runner writes a body that looks like params
(``ATOM`` lines) so the tests can show that the index never carries it.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from types import SimpleNamespace

import pytest

from bmcpore import ligands
from bmcpore.config import LigandCfg, load_config
from bmcpore.rosetta.session import RosettaUnavailable
from bmcpore.stages import STAGES, StageIO, manifest_path_for
from bmcpore.stages import s07_ligand_params as s07

from .conftest import CONFIGS
from .test_ligands import make_sdf

NAMES = ["12PD", "PRA", "PRP"]
CIDS = [259994, 527, 104745]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def cfg():
    return load_config(CONFIGS / "pdua.yaml")


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Fake PubChem and a fake Rosetta script. ``world.fetched``/``world.generated`` log the calls;
    ``world.fail_on`` names a ligand whose generation raises."""
    placeholder = tmp_path / "rosetta" / "molfile_to_params.py"
    placeholder.parent.mkdir()
    placeholder.write_text("# placeholder, never executed\n")
    w = SimpleNamespace(fetched=[], generated=[], fail_on=None, script=placeholder, revision=1, internal_name=None)

    def fetch(cid, dest):
        w.fetched.append(cid)
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"CID{cid}.sdf"
        # The revision is in the bytes, so a refetch that replaced the cached SDF is visible in a snapshot.
        path.write_text(make_sdf(cid).replace("$$$$", f"> <REV>\n{w.revision}\n\n$$$$"))
        return path

    def run(script, molfile, name, workdir):
        w.generated.append(name)
        if name == w.fail_on:
            raise RuntimeError(f"{name}: simulated failure")
        (workdir / f"{name}.params").write_text(f"NAME {w.internal_name or name}\nATOM A1 X 0.1\nATOM A2 X 0.1\nATOM A3 X 0.1\nrev {w.revision}\n")
        (workdir / f"{name}_0001.pdb").write_text("conformer\n")

    monkeypatch.setattr(s07, "fetch_pubchem_sdf", fetch)
    monkeypatch.setattr(s07, "find_molfile_to_params", lambda: placeholder)
    monkeypatch.setattr(ligands, "find_molfile_to_params", lambda: placeholder)
    monkeypatch.setattr(ligands, "_run_molfile_to_params", run)
    return w


def run(cfg, tmp_path, **kw):
    return s07.run(cfg, StageIO(out_dir=tmp_path / "out", **kw))


def test_the_stage_is_registered_after_stage_06_with_its_documented_names():
    assert list(STAGES)[6] == s07.STAGE == "07_ligand_params"
    assert STAGES[s07.STAGE] is s07.run and s07.OUTPUT == "ligands/params_index.json"


def test_it_writes_the_params_an_index_and_a_manifest_last(cfg, world, tmp_path):
    res = run(cfg, tmp_path)
    out = tmp_path / "out" / "ligands"
    assert not res.skipped and world.fetched == CIDS and world.generated == NAMES
    assert [p.name for p in res.outputs] == ["params_index.json", *(f"{n}.params" for n in NAMES)]
    assert all(p.exists() for p in res.outputs)
    assert manifest_path_for(out / "params_index.json").exists()
    assert sorted(p.name for p in out.iterdir() if p.is_file()) == sorted(
        ["params_index.json", "params_index.json.manifest.json", *(f"{n}.params" for n in NAMES),
         *(f"{n}_0001.pdb" for n in NAMES)])
    assert not [p for p in out.iterdir() if p.name.startswith(".")]  # staging removed


def test_the_index_records_cid_and_hashes_and_no_params_body(cfg, world, tmp_path):
    res = run(cfg, tmp_path)
    out = tmp_path / "out" / "ligands"
    index = json.loads((out / "params_index.json").read_text())
    assert list(index) == NAMES and [index[n]["cid"] for n in NAMES] == CIDS
    for n, cid in zip(NAMES, CIDS):
        assert index[n]["params_sha256"] == sha(out / f"{n}.params")
        assert index[n]["sdf_sha256"] == sha(out / "sdf" / f"CID{cid}.sdf")
        assert index[n]["n_atoms"] == 3  # the stand-in SDF has three atoms
        assert index[n]["molfile_to_params_sha256"] == sha(world.script)
    assert "ATOM" not in json.dumps(index) and "NAME " not in json.dumps(index)
    assert res.meta["ligands"] == index                      # sidecar and meta agree


def test_a_second_run_is_a_no_op(cfg, world, tmp_path):
    first = run(cfg, tmp_path)
    world.fetched.clear(), world.generated.clear()
    second = run(cfg, tmp_path)
    assert second.skipped and world.fetched == [] and world.generated == []
    assert second.outputs == first.outputs and second.meta["ligands"] == first.meta["ligands"]


def test_force_regenerates_and_refetches(cfg, world, tmp_path):
    run(cfg, tmp_path)
    world.fetched.clear(), world.generated.clear()
    res = run(cfg, tmp_path, force=True)
    assert not res.skipped and world.fetched == CIDS and world.generated == NAMES
    assert res.meta["rerun_reason"] == "forced"


def test_a_cached_sdf_is_not_refetched_when_the_params_are_rebuilt(cfg, world, tmp_path):
    run(cfg, tmp_path)
    (tmp_path / "out" / "ligands" / "PRA.params").write_text("tampered")
    world.fetched.clear(), world.generated.clear()
    res = run(cfg, tmp_path)
    assert not res.skipped and world.fetched == [] and world.generated == NAMES
    assert (tmp_path / "out" / "ligands" / "PRA.params").read_text().startswith("NAME PRA")


def test_changing_a_cid_in_the_config_reruns(cfg, world, tmp_path):
    run(cfg, tmp_path)
    world.fetched.clear()
    other = dataclasses.replace(cfg, ligands=[LigandCfg("12PD", 111), *cfg.ligands[1:]])
    res = run(other, tmp_path)
    assert not res.skipped and world.fetched == [111]
    assert json.loads((tmp_path / "out" / "ligands" / "params_index.json").read_text())["12PD"]["cid"] == 111


def test_an_index_that_disagrees_with_a_params_file_is_rebuilt(cfg, world, tmp_path):
    """The manifest alone would vouch for these bytes; the index is checked against the files as well."""
    run(cfg, tmp_path)
    idx = tmp_path / "out" / "ligands" / "params_index.json"
    data = json.loads(idx.read_text())
    data["PRP"]["params_sha256"] = "0" * 64
    idx.write_text(json.dumps(data))
    from bmcpore.io import write_manifest
    out = tmp_path / "out" / "ligands"
    write_manifest(idx, [out / "sdf" / f"CID{c}.sdf" for c in CIDS], s07._params(cfg, sha(world.script)), {},
                   outputs=[idx, *(out / f"{n}.params" for n in NAMES)])
    assert run(cfg, tmp_path).skipped is False


def test_dry_run_writes_nothing_and_never_probes_for_the_script_or_the_network(cfg, monkeypatch, tmp_path):
    monkeypatch.delenv("ROSETTA", raising=False)  # no Rosetta at all, as on the reference machine

    def forbidden(*a, **k):
        raise AssertionError("a dry run must not reach PubChem or run Rosetta")
    monkeypatch.setattr(s07, "fetch_pubchem_sdf", forbidden)
    monkeypatch.setattr(ligands, "_run_molfile_to_params", forbidden)
    res = run(cfg, tmp_path, dry_run=True)
    assert res.skipped is False and res.outputs == [] and res.meta["would_run"] is True
    assert str(tmp_path / "out" / "ligands" / "params_index.json") in res.meta["would_write"]
    assert not (tmp_path / "out").exists()


def test_without_a_rosetta_release_the_stage_fails_with_the_session_message_before_the_network(cfg, monkeypatch, tmp_path):
    monkeypatch.delenv("ROSETTA", raising=False)
    fetched = []
    monkeypatch.setattr(s07, "fetch_pubchem_sdf", lambda cid, dest: fetched.append(cid))
    with pytest.raises(RosettaUnavailable) as ei:
        run(cfg, tmp_path)
    msg = str(ei.value)
    assert "ROSETTA" in msg and "rosettacommons.org" in msg and "source release" in msg
    assert fetched == [] and not (tmp_path / "out" / "ligands").exists()


def test_a_failure_on_the_last_ligand_on_a_fresh_run_leaves_no_output_at_all(cfg, world, tmp_path):
    world.fail_on = "PRP"
    with pytest.raises(RuntimeError, match="PRP: simulated"):
        run(cfg, tmp_path)
    out = tmp_path / "out" / "ligands"
    assert [p.name for p in out.iterdir() if p.is_file() or p.name.startswith(".")] == []
    assert not manifest_path_for(out / "params_index.json").exists()


def test_a_failed_forced_rerun_leaves_the_previous_outputs_and_manifest_untouched(cfg, world, tmp_path):
    run(cfg, tmp_path)
    out = tmp_path / "out" / "ligands"
    snapshot = lambda: {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}  # noqa: E731
    before = snapshot()
    assert any(k.startswith("sdf/") for k in before)
    world.fail_on, world.revision = "PRP", 2
    with pytest.raises(RuntimeError, match="PRP: simulated"):
        run(cfg, tmp_path, force=True)
    assert snapshot() == before                  # including the cached SDFs, which the forced run refetched
    assert not [p for p in out.iterdir() if p.name.startswith(".")]
    world.fail_on = None
    assert run(cfg, tmp_path).skipped          # the old manifest still vouches for the old, intact outputs


def test_a_cid_with_no_3d_record_stops_the_stage_naming_it(cfg, world, monkeypatch, tmp_path):
    """SIMULATED: the fetch is replaced by one that raises for the second CID (a stand-in, not a claim about PRA)."""
    def fetch(cid, dest):
        if cid == 527:
            raise ligands.NoThreeDimensionalRecord(f"CID {cid}: simulated, no 3D record")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"CID{cid}.sdf").write_text(make_sdf(cid))
        return dest / f"CID{cid}.sdf"
    monkeypatch.setattr(s07, "fetch_pubchem_sdf", fetch)
    with pytest.raises(ligands.NoThreeDimensionalRecord, match="527"):
        run(cfg, tmp_path)
    assert not (tmp_path / "out" / "ligands" / "params_index.json").exists()
    assert not list((tmp_path / "out" / "ligands").glob("*.params"))


def test_duplicate_ligand_names_are_refused(cfg, world, tmp_path):
    dup = dataclasses.replace(cfg, ligands=[LigandCfg("12PD", 1), LigandCfg("12PD", 2)])
    with pytest.raises(ValueError, match="unique"):
        run(dup, tmp_path)
    assert world.fetched == []


def test_a_crash_while_moving_params_into_place_leaves_no_manifest_vouching_for_the_mix(cfg, world, monkeypatch, tmp_path):
    run(cfg, tmp_path)
    idx = tmp_path / "out" / "ligands" / "params_index.json"
    assert manifest_path_for(idx).exists()
    real = s07.os.replace

    def flaky(src, dst):
        if str(dst).endswith("ligands/PRA.params"):  # the final move, not the staging one
            raise OSError("disk full")
        return real(src, dst)
    monkeypatch.setattr(s07.os, "replace", flaky)
    with pytest.raises(OSError, match="disk full"):
        run(cfg, tmp_path, force=True)
    assert not manifest_path_for(idx).exists()      # 12PD.params is new, PRA.params is old: nothing may vouch for that


def test_a_different_molfile_to_params_script_reruns_the_stage(cfg, world, tmp_path):
    run(cfg, tmp_path)
    world.generated.clear()
    assert run(cfg, tmp_path).skipped
    world.script.write_text("# a different release of the script\n")
    res = run(cfg, tmp_path)
    assert not res.skipped and world.generated == NAMES
    assert res.meta["ligands"]["PRA"]["molfile_to_params_sha256"] == sha(world.script)


def test_a_dry_run_judges_the_script_by_the_recorded_hash_without_probing(cfg, world, monkeypatch, tmp_path):
    run(cfg, tmp_path)
    monkeypatch.setattr(s07, "find_molfile_to_params", lambda: (_ for _ in ()).throw(AssertionError("probed")))
    res = run(cfg, tmp_path, dry_run=True)
    assert res.skipped and res.meta["would_run"] is False


def test_params_whose_residue_name_was_truncated_stop_the_stage_and_write_nothing(cfg, world, tmp_path):
    world.internal_name = "12P"   # simulated: a script that cut the four-character name to three
    with pytest.raises(RuntimeError, match="'12P', but '12PD' was requested"):
        run(cfg, tmp_path)
    out = tmp_path / "out" / "ligands"
    assert not (out / "params_index.json").exists() and not list(out.glob("*.params"))
