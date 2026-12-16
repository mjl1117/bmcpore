"""PubChem fetching, SDF to molfile, and params generation: offline, against fakes.

Nothing here runs Rosetta. ``molfile_to_params.py`` is not available on the reference machine (PyRosetta
does not ship it and ``$ROSETTA`` is unset) and is never vendored, so ``_run_molfile_to_params`` is replaced
by a function that writes stand-in files, and the one test that runs the real subprocess seam does so
against a script written in the test itself. The two tests that really reach PubChem are marked ``network``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import requests

from bmcpore import ligands
from bmcpore.ligands import (
    LigandFetchError,
    NoThreeDimensionalRecord,
    fetch_pubchem_sdf,
    generate_params,
    molfile_atom_count,
    sdf_to_molfile,
)
from bmcpore.rosetta.session import RosettaUnavailable

from .guards import ignored, tracked


def _atom_row(x, y, z, el):
    return f"{x:10.4f}{y:10.4f}{z:10.4f} {el:<3} 0  0  0  0  0  0  0  0  0  0  0  0"


def make_sdf(cid=1, *, flat=False, hydrogens=True, records=1, end=True) -> str:
    """A small V2000 SDF record in PubChem's layout: three atoms (O, C, H) or, without hydrogens, two."""
    atoms = [(0.0, 0.0, 0.0 if flat else 0.1, "O"), (1.2, 0.0, 0.0 if flat else -0.3, "C")]
    if hydrogens:
        atoms.append((1.8, 0.9, 0.0 if flat else 0.5, "H"))
    bonds = ["  1  2  1  0  0  0  0"] + (["  2  3  1  0  0  0  0"] if hydrogens else [])
    one = "\n".join([str(cid), "  -OEChem-stand-in", "",
                     f"{len(atoms):3d}{len(bonds):3d}  0  0  0  0  0  0  0  0999 V2000",
                     *[_atom_row(*a) for a in atoms], *bonds,
                     *(["M  END"] if end else []),
                     "> <PUBCHEM_COMPOUND_CID>", str(cid), "", "$$$$", ""])
    return one * records


@pytest.fixture
def pubchem(monkeypatch):
    """Replace ``_http_get``; ``pubchem.reply = (status, body)``; ``pubchem.urls`` records each request."""
    class State:
        reply = (200, make_sdf())
        urls: list[str] = []
    state = State()
    state.urls = []

    def get(url):
        state.urls.append(url)
        return state.reply

    monkeypatch.setattr(ligands, "_http_get", get)
    return state


# ── fetching ──────────────────────────────────────────────────────────────────

def test_fetch_requests_the_3d_record_for_the_cid_and_writes_it_atomically(pubchem, tmp_path):
    path = fetch_pubchem_sdf(527, tmp_path / "sdf")
    assert pubchem.urls == ["https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/527/SDF?record_type=3d"]
    assert path == tmp_path / "sdf" / "CID527.sdf" and path.read_text() == make_sdf()
    assert [p.name for p in (tmp_path / "sdf").iterdir()] == ["CID527.sdf"]  # no .tmp left


def test_a_simulated_404_for_the_3d_request_raises_naming_the_cid(pubchem, tmp_path):
    """The 404 is SIMULATED: PubChem answers this way for a compound with no 3D conformer. The CID is
    arbitrary here (5234, sodium chloride, a real example of one, is fetched for real in the network
    test); the project's own ligands all have 3D records."""
    pubchem.reply = (404, "PUGREST.NotFound")
    with pytest.raises(NoThreeDimensionalRecord, match="5234"):
        fetch_pubchem_sdf(5234, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_simulated_flat_record_is_refused_not_converted(pubchem, tmp_path):
    """SIMULATED: the server answers 200 with a record whose atoms all have z = 0 (2D geometry)."""
    pubchem.reply = (200, make_sdf(flat=True))
    with pytest.raises(NoThreeDimensionalRecord, match="CID 5234.*2D"):
        fetch_pubchem_sdf(5234, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_another_http_status_is_a_fetch_error_not_a_missing_3d_record(pubchem, tmp_path):
    pubchem.reply = (503, "busy")
    with pytest.raises(LigandFetchError, match="503") as ei:
        fetch_pubchem_sdf(527, tmp_path)
    assert not isinstance(ei.value, NoThreeDimensionalRecord)


def test_a_transport_failure_is_a_fetch_error(monkeypatch, tmp_path):
    def boom(url, **kw):
        raise requests.ConnectionError("no route")
    monkeypatch.setattr(ligands.requests, "get", boom)
    with pytest.raises(LigandFetchError, match="no route"):
        fetch_pubchem_sdf(527, tmp_path)


def test_an_incomplete_record_is_refused_and_not_written(pubchem, tmp_path):
    pubchem.reply = (200, make_sdf(end=False))
    with pytest.raises(ValueError, match="M  END"):
        fetch_pubchem_sdf(527, tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("cid", [0, -3, True, "527", 5.0])
def test_an_invalid_cid_is_refused_before_any_request(pubchem, tmp_path, cid):
    with pytest.raises(ValueError, match="invalid PubChem CID"):
        fetch_pubchem_sdf(cid, tmp_path)
    assert pubchem.urls == []


# ── SDF to molfile ────────────────────────────────────────────────────────────

def test_sdf_to_molfile_keeps_the_connection_table_and_drops_the_data_items(tmp_path):
    sdf = tmp_path / "in.sdf"
    sdf.write_text(make_sdf(527))
    mol = sdf_to_molfile(sdf, tmp_path / "sub" / "out.mol")
    lines = mol.read_text().splitlines()
    assert lines[0] == "527" and lines[-1] == "M  END"
    assert "$$$$" not in lines and not any(ln.startswith("> <") for ln in lines)
    assert molfile_atom_count(mol) == 3  # O, C, H as written by make_sdf, counted by hand


@pytest.mark.parametrize("kw, exc, match", [
    ({"flat": True}, NoThreeDimensionalRecord, "z = 0"),
    ({"hydrogens": False}, ValueError, "no explicit hydrogens"),
    ({"records": 2}, ValueError, "exactly one record, found 2"),
    ({"end": False}, ValueError, "M  END"),
])
def test_sdf_to_molfile_refuses_an_unusable_record_and_writes_nothing(tmp_path, kw, exc, match):
    sdf = tmp_path / "in.sdf"
    sdf.write_text(make_sdf(**kw))
    with pytest.raises(exc, match=match):
        sdf_to_molfile(sdf, tmp_path / "out.mol")
    assert not (tmp_path / "out.mol").exists() and not (tmp_path / "out.mol.tmp").exists()


# ── params generation ─────────────────────────────────────────────────────────

@pytest.fixture
def script(monkeypatch, tmp_path):
    """Make ``find_molfile_to_params`` find a placeholder file, so the runner seam is reached."""
    path = tmp_path / "scripts" / "molfile_to_params.py"
    path.parent.mkdir()
    path.write_text("# placeholder; the runner is faked, so this is never executed\n")
    monkeypatch.setattr(ligands, "find_molfile_to_params", lambda: path)
    return path


def params_body(name, n_atoms=3, *, internal_name=None):
    """The parts of a params file the check reads: a NAME line and one ATOM line per atom (three here, as in make_sdf)."""
    return f"NAME {internal_name or name}\n" + "".join(f"ATOM A{i} X 0.0\n" for i in range(n_atoms)) + "ATOM_ALIAS A0 ALIAS\n"


def fake_runner(monkeypatch, writes=("{name}.params", "{name}_0001.pdb"), calls=None, **body):
    def run(script, molfile, name, workdir):
        if calls is not None:
            calls.append((script, molfile, name, workdir))
        for w in writes:
            (workdir / w.format(name=name)).write_text(params_body(name, **body))
    monkeypatch.setattr(ligands, "_run_molfile_to_params", run)


def molfile(tmp_path):
    sdf = tmp_path / "ligand.sdf"
    sdf.write_text(make_sdf(259994))
    return sdf_to_molfile(sdf, tmp_path / "ligand.mol")


def test_generate_params_moves_the_results_into_out_dir_and_leaves_no_temp(script, monkeypatch, tmp_path):
    calls = []
    fake_runner(monkeypatch, calls=calls)
    out = tmp_path / "out"
    p = generate_params(molfile(tmp_path), "12PD", out)
    assert p == out / "12PD.params" and p.read_text() == params_body("12PD")
    assert sorted(x.name for x in out.iterdir()) == ["12PD.params", "12PD_0001.pdb"]
    (called_script, called_mol, name, workdir), = calls
    assert (called_script, name) == (script, "12PD")
    assert workdir.parent == out and workdir.name.startswith(".12PD.")  # generated away from out/, then moved


def test_a_failed_generation_leaves_nothing_behind(script, monkeypatch, tmp_path):
    def failing(script, molfile, name, workdir):
        (workdir / f"{name}.params").write_text("half written")  # the script got partway, then died
        raise RuntimeError("boom")
    monkeypatch.setattr(ligands, "_run_molfile_to_params", failing)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="boom"):
        generate_params(molfile(tmp_path), "12PD", out)
    assert list(out.iterdir()) == []


@pytest.mark.parametrize("body, match", [
    ({"internal_name": "12P"}, r"names its residue '12P', but '12PD' was requested"),
    ({"n_atoms": 2}, r"defines 2 atoms, but the molfile it came from has 3"),
    ({"n_atoms": 4}, r"defines 4 atoms, but the molfile it came from has 3"),
])
def test_params_that_are_not_the_requested_residue_are_refused_and_leave_nothing(script, monkeypatch, tmp_path, body, match):
    fake_runner(monkeypatch, **body)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match=match):
        generate_params(molfile(tmp_path), "12PD", out)
    assert list(out.iterdir()) == []


def test_params_with_no_name_line_are_refused(script, monkeypatch, tmp_path):
    def run(script, molfile, name, workdir):
        (workdir / f"{name}.params").write_text("ATOM A0 X 0.0\nATOM A1 X 0.0\nATOM A2 X 0.0\n")
    monkeypatch.setattr(ligands, "_run_molfile_to_params", run)
    with pytest.raises(RuntimeError, match="names its residue None"):
        generate_params(molfile(tmp_path), "12PD", tmp_path / "out")


def test_a_relative_molfile_path_reaches_the_script_as_an_absolute_one(script, monkeypatch, tmp_path):
    """The script runs with cwd = a temp dir, so a relative path would no longer point at the molfile."""
    calls = []
    fake_runner(monkeypatch, calls=calls)
    molfile(tmp_path)
    monkeypatch.chdir(tmp_path)
    generate_params(Path("ligand.mol"), "12PD", tmp_path / "out")
    assert calls[0][1].is_absolute() and calls[0][1] == (tmp_path / "ligand.mol").resolve()


def test_a_script_that_succeeds_without_writing_params_is_an_error_and_leaves_nothing(script, monkeypatch, tmp_path):
    fake_runner(monkeypatch, writes=("12PD_0001.pdb",))
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match=r"wrote no 12PD\.params.*12PD_0001\.pdb"):
        generate_params(molfile(tmp_path), "12PD", out)
    assert list(out.iterdir()) == []


def test_an_empty_params_file_is_refused(script, monkeypatch, tmp_path):
    def run(script, molfile, name, workdir):
        (workdir / f"{name}.params").write_text("")
    monkeypatch.setattr(ligands, "_run_molfile_to_params", run)
    with pytest.raises(RuntimeError, match="wrote no"):
        generate_params(molfile(tmp_path), "12PD", tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []


def test_without_a_rosetta_release_generation_fails_with_the_session_message_and_runs_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv("ROSETTA", raising=False)
    calls = []
    fake_runner(monkeypatch, calls=calls)
    out = tmp_path / "out"
    with pytest.raises(RosettaUnavailable) as ei:
        generate_params(molfile(tmp_path), "12PD", out)
    msg = str(ei.value)
    assert "ROSETTA" in msg and "rosettacommons.org" in msg and "molfile_to_params.py" in msg
    assert calls == [] and not out.exists()


@pytest.mark.parametrize("name", ["", "../x", "12 D", "PROPA", "a/b"])
def test_a_ligand_name_that_is_not_a_short_identifier_is_refused(script, monkeypatch, tmp_path, name):
    calls = []
    fake_runner(monkeypatch, calls=calls)
    with pytest.raises(ValueError, match="invalid ligand name"):
        generate_params(molfile(tmp_path), name, tmp_path / "out")
    assert calls == []


def test_the_real_subprocess_seam_passes_the_name_and_molfile_and_runs_in_the_workdir(tmp_path):
    """Runs the real ``_run_molfile_to_params`` against a script WRITTEN HERE, a stand-in that records its
    argv and cwd. It is not Rosetta's script and says nothing about what that script accepts."""
    stand_in = tmp_path / "stand_in.py"
    record = tmp_path / "argv.txt"  # an absolute path inside tmp_path: nothing is written relative to the cwd
    stand_in.write_text("import os, sys\n"
                        f"open({str(record)!r}, 'w').write('\\n'.join(sys.argv[1:]) + '\\n' + os.getcwd())\n")
    work = tmp_path / "work"
    work.mkdir()
    mol = tmp_path / "x.mol"
    ligands._run_molfile_to_params(stand_in, mol, "PRA", work)
    args = record.read_text().split("\n")
    assert args[:3] == ["-n", "PRA", "--clobber"] and args[3] == str(mol)
    assert Path(args[4]).resolve() == work.resolve()


def test_a_nonzero_exit_from_the_script_is_a_runtime_error_carrying_its_stderr(tmp_path):
    stand_in = tmp_path / "bad.py"
    stand_in.write_text("import sys\nprint('unrecognised atom type', file=sys.stderr)\nsys.exit(3)\n")
    with pytest.raises(RuntimeError, match=r"exited 3.*unrecognised atom type"):
        ligands._run_molfile_to_params(stand_in, tmp_path / "x.mol", "PRA", tmp_path)


def test_a_script_that_outlives_its_timeout_is_a_runtime_error(monkeypatch, tmp_path):
    stand_in = tmp_path / "slow.py"
    stand_in.write_text("import time\ntime.sleep(10)\n")
    monkeypatch.setattr(ligands, "_RUN_TIMEOUT", 0.5)
    with pytest.raises(RuntimeError, match="did not finish within 0.5 s"):
        ligands._run_molfile_to_params(stand_in, tmp_path / "x.mol", "PRA", tmp_path)


# ── what may never be committed ───────────────────────────────────────────────
# The two halves are separate claims, as in `test_structure.py`: that the ignore rules would catch
# a generated ligand file written anywhere, and that none is tracked today. Both are asked through
# `tests/guards.py`, which asks `git check-ignore` with `--no-index` -- these three tests used a
# local helper without it, which made the negation test below an answer about the index rather than
# about the rules, and it could not have failed for a tracked path.


@pytest.mark.parametrize("path", ["out/pdua/ligands/12PD.params", "out/pdua/ligands/12PD_0001.pdb",
                                  "out/pdua/ligands/sdf/CID259994.sdf", "stray/CID259994.sdf", "12PD.params"])
def test_generated_ligand_files_are_gitignored(path):
    assert ignored(path), f"{path} would be committable"


def test_an_example_sdf_is_still_allowed_back_in():
    """The `!examples/*.sdf` negation: the worked example ships its own input."""
    assert not ignored("examples/worked.sdf")


def test_the_ligand_ignore_rules_do_not_also_swallow_this_repositorys_own_sources():
    """The counterweight the parametrized test above needs.

    A `.gitignore` broad enough to cover every generated ligand file could cover the source tree
    with it, and then every assertion above would pass on a repository that commits nothing at all.
    """
    for path in ("examples/worked_example.py", "src/bmcpore/ligands.py", "tests/test_ligands.py"):
        assert not ignored(path), f"{path} is ignored"


def test_no_rosetta_script_or_params_file_is_tracked():
    bad = [t for t in tracked() if t.endswith(".params") or Path(t).name == "molfile_to_params.py"]
    assert bad == []


# ── real PubChem ──────────────────────────────────────────────────────────────

@pytest.mark.network
def test_the_real_record_for_12pd_is_three_dimensional_with_hydrogens(tmp_path):
    """Needs the internet. CID 259994 is 1,2-propanediol (C3H8O2): 13 atoms, 8 of them hydrogen."""
    sdf = fetch_pubchem_sdf(259994, tmp_path)
    mol = sdf_to_molfile(sdf, tmp_path / "12PD.mol")
    assert molfile_atom_count(mol) == 13


@pytest.mark.network
def test_a_real_compound_without_a_3d_record_raises_naming_its_cid(tmp_path):
    """Needs the internet. CID 5234 is sodium chloride; PubChem does not generate 3D conformers for
    multi-component entries, so the ``record_type=3d`` request is a genuine 404."""
    with pytest.raises(NoThreeDimensionalRecord, match="5234"):
        fetch_pubchem_sdf(5234, tmp_path)
