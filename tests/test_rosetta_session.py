"""Install discovery and one-time init. None of this needs PyRosetta or a Rosetta tree: the
install is faked, so the result does not depend on what this machine happens to have."""
import dataclasses
import importlib
import sys
from types import SimpleNamespace

import pytest

import bmcpore.rosetta.session as session
from bmcpore.rosetta.protocol import ScoreProtocol

from .conftest import ROOT
from .guards import PACKAGE_PATH_MARKERS, offending_markers

# A file here may contain only the markers listed for it. config.py spells "/Users/" because it
# REJECTS config values containing it; it is a marker being matched, not a path being used.
_PERMITTED_MARKERS: dict[str, frozenset[str]] = {
    "src/bmcpore/config.py": frozenset({"/Users/"}),
}

# The marker list is imported rather than spelled again. It was spelled here, and that alone made
# this file contain every marker a real developer path would -- so its own exemption in
# `test_repo_docs.py` covered all four and the whole-file sweep could not see a real path added to
# it. Verified by injection in the final review. Now the only markers this file holds are the three
# its self-test below writes into a constructed file.

_ORIGINAL_ERROR = session.RosettaUnavailable  # captured before any test reloads the module

PROTOCOL = ScoreProtocol("ref2015", 8.0, 5, False, 0.5, 4242)


# Always read the exception class off ``session``: the first test reloads the module, which
# rebinds the class, so a name imported at the top would no longer match what is raised.
def _raise_import_error():
    raise session.RosettaUnavailable("PyRosetta is not importable. https://www.rosettacommons.org")


@pytest.fixture
def fake_pyrosetta(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(session, "_import_pyrosetta", lambda: SimpleNamespace(init=calls.append))
    monkeypatch.setattr(session, "_initialized", None)
    return calls


@pytest.fixture
def restore_session_module():
    # reload() rebinds RosettaUnavailable and resets _initialized in place; put the original names
    # back so no later test, or `from ... import RosettaUnavailable`, sees a different class.
    saved = dict(vars(session))
    yield
    vars(session).update(saved)


def test_importing_the_module_does_not_require_pyrosetta(monkeypatch, restore_session_module):
    monkeypatch.setitem(sys.modules, "pyrosetta", None)  # makes `import pyrosetta` raise
    importlib.reload(session)  # must not raise
    with pytest.raises(session.RosettaUnavailable, match="rosettacommons.org"):
        session._import_pyrosetta()


def test_the_reload_test_leaves_the_exception_class_as_it_found_it():
    # Runs straight after the reload test: a leaked reload would have rebound the class.
    assert session.RosettaUnavailable is _ORIGINAL_ERROR


def test_a_missing_install_raises_an_error_naming_what_to_do(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrosetta", None)
    with pytest.raises(session.RosettaUnavailable, match="rosettacommons.org") as e:
        session.rosetta_database()
    assert "licen" in str(e.value)


def test_the_database_path_is_derived_from_the_installed_package(tmp_path, monkeypatch):
    fake = tmp_path / "pyrosetta" / "__init__.py"
    fake.parent.mkdir()
    fake.touch()
    (tmp_path / "pyrosetta" / "database").mkdir()
    monkeypatch.setattr(session, "_pyrosetta_file", lambda: fake)
    assert session.rosetta_database() == tmp_path / "pyrosetta" / "database"


def test_a_package_without_a_database_is_refused(tmp_path, monkeypatch):
    fake = tmp_path / "pyrosetta" / "__init__.py"
    fake.parent.mkdir()
    fake.touch()
    monkeypatch.setattr(session, "_pyrosetta_file", lambda: fake)
    with pytest.raises(session.RosettaUnavailable, match="rosettacommons.org"):
        session.rosetta_database()


def test_molfile_to_params_is_found_under_the_rosetta_environment_variable(tmp_path, monkeypatch):
    script = tmp_path / "main/source/scripts/python/public/molfile_to_params.py"
    script.parent.mkdir(parents=True)
    script.touch()
    monkeypatch.setenv("ROSETTA", str(tmp_path))
    monkeypatch.setattr(session, "_pyrosetta_file", _raise_import_error)
    assert session.find_molfile_to_params() == script


def test_a_missing_molfile_to_params_says_it_cannot_be_shipped(tmp_path, monkeypatch):
    # Search is stubbed to nothing, so this holds on a machine that does have a Rosetta tree.
    monkeypatch.setattr(session, "_molfile_candidates", lambda: [tmp_path / "nowhere" / "m.py"])
    with pytest.raises(session.RosettaUnavailable, match="rosettacommons.org") as e:
        session.find_molfile_to_params()
    assert "cannot be shipped" in str(e.value)
    assert str(tmp_path / "nowhere" / "m.py") in str(e.value)


def test_the_failure_says_pyrosetta_does_not_ship_the_script_and_names_rosetta(monkeypatch):
    # The message is the whole feature on a PyRosetta-only install, so pin what it must tell them.
    monkeypatch.delenv("ROSETTA", raising=False)
    with pytest.raises(session.RosettaUnavailable) as e:
        session.find_molfile_to_params()
    msg = str(e.value)
    assert "ROSETTA" in msg and "PyRosetta does not ship" in msg
    assert "source release" in msg and "rosettacommons.org" in msg


def _fake_install(tmp_path):
    """A PyRosetta-shaped package with a copy of the script at every shape once searched."""
    site = tmp_path / "site"
    pkg = site / "pyrosetta"
    (pkg / "scripts").mkdir(parents=True)
    (site / "scripts").mkdir()
    init = pkg / "__init__.py"
    init.touch()
    strays = [pkg / "molfile_to_params.py", pkg / "scripts" / "molfile_to_params.py",
              site / "molfile_to_params.py", site / "scripts" / "molfile_to_params.py"]
    for f in strays:
        f.touch()
    return init, strays


def test_the_only_candidate_is_the_rosetta_tree_script(tmp_path, monkeypatch):
    # PyRosetta is stubbed, so this holds whether or not it is importable on this machine.
    init, _ = _fake_install(tmp_path)
    monkeypatch.setattr(session, "_pyrosetta_file", lambda: init)
    monkeypatch.setenv("ROSETTA", str(tmp_path / "ros"))
    assert session._molfile_candidates() == [
        tmp_path / "ros/main/source/scripts/python/public/molfile_to_params.py"
    ]
    monkeypatch.delenv("ROSETTA")
    assert session._molfile_candidates() == []


@pytest.mark.parametrize("rosetta_set", [False, True])
def test_a_copy_inside_or_beside_the_pyrosetta_package_is_not_consulted(
        tmp_path, monkeypatch, rosetta_set):
    # PyRosetta ships no such script; a stray copy in the package or beside it must not be picked
    # up, whether or not ROSETTA is set. When it is set here it points at a path that does NOT
    # EXIST, so the candidate it contributes is simply absent -- the same outcome as a Rosetta tree
    # that is present but has no molfile_to_params.py, and the same thing is being asserted either
    # way: with the real candidate gone, the strays must not stand in for it.
    init, strays = _fake_install(tmp_path)
    assert all(f.is_file() for f in strays)
    monkeypatch.setattr(session, "_pyrosetta_file", lambda: init)
    if rosetta_set:
        monkeypatch.setenv("ROSETTA", str(tmp_path / "empty_tree"))
    else:
        monkeypatch.delenv("ROSETTA", raising=False)
    with pytest.raises(session.RosettaUnavailable):
        session.find_molfile_to_params()


def test_init_calls_pyrosetta_once_with_the_protocols_seed(fake_pyrosetta):
    session.init_session(PROTOCOL)
    session.init_session(dataclasses.replace(PROTOCOL))  # an equal, distinct object
    assert len(fake_pyrosetta) == 1
    flags = fake_pyrosetta[0]
    assert "-mute all" in flags and "-ex1" in flags and "-ex2" in flags
    assert "-constant_seed" in flags  # without it -jran is ignored and the seed means nothing
    assert flags.split("-jran")[1].strip() == "4242"


def test_init_with_a_different_protocol_is_refused_not_ignored(fake_pyrosetta):
    session.init_session(PROTOCOL)
    with pytest.raises(ValueError, match="different protocol") as e:
        session.init_session(dataclasses.replace(PROTOCOL, seed=7))
    assert not isinstance(e.value, session.RosettaUnavailable)
    assert len(fake_pyrosetta) == 1


def test_no_module_in_the_package_hardcodes_an_environment_path():
    files = sorted((ROOT / "src" / "bmcpore").rglob("*.py"))
    assert files, "discovery found no modules; the check below would pass vacuously"
    assert ROOT / "src" / "bmcpore" / "rosetta" / "session.py" in files
    assert ROOT / "src" / "bmcpore" / "config.py" in files
    rels = [f.relative_to(ROOT).as_posix() for f in files]
    offenders = offending_markers(rels, _PERMITTED_MARKERS, PACKAGE_PATH_MARKERS)
    assert offenders == {}, f"hardcoded environment paths: {offenders}"


def test_a_permitted_marker_does_not_exempt_the_other_markers(tmp_path):
    """The exemption is per marker: a permitted file is still reported for any other one.

    Kept here as well as in `tests/test_guards.py` because this file passes the *package* marker
    list, which is the narrower of the two, and a helper that ignored the list it was given would
    pass the shared self-test and still sweep `src/` for the wrong set.
    """
    (tmp_path / "mod.py").write_text('A = "/Users/"\nB = "miniforge3"\nC = "/opt/homebrew"\n')
    permitted = {"mod.py": frozenset({"/Users/"})}
    def sweep(perm):
        return offending_markers(["mod.py"], perm, PACKAGE_PATH_MARKERS, root=tmp_path)

    assert sweep(permitted) == {"mod.py": ["miniforge3", "/opt/homebrew"]}
    assert sweep({"mod.py": frozenset(PACKAGE_PATH_MARKERS)}) == {}
    assert sweep({}) == {"mod.py": ["miniforge3", "/Users/", "/opt/homebrew"]}
