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

# Modules exempt from the hardcoded-path check. Empty on purpose: widen it only with a reason.
_PATH_ALLOWLIST: frozenset[str] = frozenset()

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


def test_importing_the_module_does_not_require_pyrosetta(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrosetta", None)  # makes `import pyrosetta` raise
    importlib.reload(session)  # must not raise
    with pytest.raises(session.RosettaUnavailable, match="rosettacommons.org"):
        session._import_pyrosetta()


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


def test_init_calls_pyrosetta_once_with_the_protocols_seed(fake_pyrosetta):
    session.init_session(PROTOCOL)
    session.init_session(dataclasses.replace(PROTOCOL))  # an equal, distinct object
    assert len(fake_pyrosetta) == 1
    flags = fake_pyrosetta[0]
    assert "-mute all" in flags and "-ex1" in flags and "-ex2" in flags
    assert flags.split("-jran")[1].strip() == "4242"


def test_init_with_a_different_protocol_is_refused_not_ignored(fake_pyrosetta):
    session.init_session(PROTOCOL)
    with pytest.raises(session.RosettaUnavailable, match="different protocol"):
        session.init_session(dataclasses.replace(PROTOCOL, seed=7))
    assert len(fake_pyrosetta) == 1


def test_no_module_in_the_package_hardcodes_an_environment_path():
    files = sorted((ROOT / "src" / "bmcpore").rglob("*.py"))
    assert files, "discovery found no modules; the check below would pass vacuously"
    assert ROOT / "src" / "bmcpore" / "rosetta" / "session.py" in files
    offenders = {}
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        if rel in _PATH_ALLOWLIST:
            continue
        text = p.read_text(encoding="utf-8")
        hits = [s for s in ("miniforge3", "/Users/", "/home/", "/opt/homebrew") if s in text]
        if hits:
            offenders[rel] = hits
    assert offenders == {}, f"hardcoded environment paths: {offenders}"
