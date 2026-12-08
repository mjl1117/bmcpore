"""docs/testing.md states how many tests the default run deselects and why; keep it true."""
import re

from .conftest import ROOT

DOC = (ROOT / "docs" / "testing.md").read_text(encoding="utf-8")


def _count(marker):
    n = 0
    for path in (ROOT / "tests").glob("test_*.py"):
        n += len(re.findall(rf"^@pytest\.mark\.{marker}\b", path.read_text(encoding="utf-8"), flags=re.M))
    return n


def test_the_deselected_counts_in_the_doc_match_the_markers_in_the_tests():
    network, slow = _count("network"), _count("slow")
    assert (network, slow) == (6, 1)
    assert "Seven tests are deselected" in DOC
    assert f"| `network` | {network} |" in DOC and f"| `slow` | {slow} |" in DOC


def test_the_doc_gives_the_commands_to_run_the_deselected_tests():
    assert "pytest -m slow" in DOC and "pytest -m network" in DOC
    assert "-m 'not network and not slow'" in (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def test_the_doc_names_both_environments_and_what_each_lacks():
    for needle in ("membrane-image", "pyrosetta_env", "Biopython", "pytest", "muscle", "clustalo", "PYTHONPATH"):
        assert needle in DOC
