"""docs/testing.md states what the default run deselects and how to run it; keep it true.

The counts are read from what pytest COLLECTS (``--collect-only -m ...``), not from the source
text, so an indented, class-level, ``pytestmark``-set or parametrized marker is counted too.
"""
import re
import subprocess
import sys
from collections import Counter

import pytest

from .conftest import ROOT

DOC = (ROOT / "docs" / "testing.md").read_text(encoding="utf-8")
TESTS_README = (ROOT / "tests" / "README.md").read_text(encoding="utf-8")


def _collected(marker: str) -> list[str]:
    """Node ids pytest collects for ``-m marker`` (the later -m overrides pyproject's default)."""
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-m", marker, "-p", "no:cacheprovider"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return [ln for ln in r.stdout.splitlines() if "::" in ln]


@pytest.fixture(scope="module")
def collected():
    return {m: _collected(m) for m in ("network", "slow", "rosetta")}


def _per_file(ids):
    return Counter(i.split("::")[0].split("/")[-1] for i in ids)


def test_the_deselected_counts_in_the_doc_match_what_pytest_collects(collected):
    network, slow, rosetta = (len(collected[m]) for m in ("network", "slow", "rosetta"))
    assert (network, slow, rosetta) == (11, 1, 53)
    assert "Sixty-five tests are deselected" in DOC and network + slow + rosetta == 65
    assert f"| `network` | {network} |" in DOC and f"| `slow` | {slow} |" in DOC
    assert f"| `rosetta` | {rosetta} |" in DOC
    assert f"`N passed, {network + slow + rosetta} deselected`" in DOC


def test_the_counts_in_the_tests_readme_match_what_pytest_collects(collected):
    """`tests/README.md` carried "Thirty-one tests are deselected: eleven ... one ... nineteen"
    while the real figures were 11, 1 and 52 -- wrong by a factor of two for the whole of the
    previous plan, because `docs/testing.md` was pinned here and that file was not. Same mechanism,
    now applied to both.
    """
    network, slow, rosetta = (len(collected[m]) for m in ("network", "slow", "rosetta"))
    assert f"{network + slow + rosetta} tests are deselected" in TESTS_README
    for count, marker in ((network, "network"), (slow, "slow"), (rosetta, "rosetta")):
        assert f"{count} marked `{marker}`" in TESTS_README, (count, marker)


def test_the_per_file_split_in_the_doc_matches_collection(collected):
    per = _per_file(collected["network"])
    assert per == {"test_uniprot.py": 5, "test_stages.py": 1, "test_structure.py": 3,
                   "test_ligands.py": 2}
    assert "five in `tests/test_uniprot.py` and one in `tests/test_stages.py`" in DOC
    assert "three in `tests/test_structure.py` that fetch from RCSB" in DOC
    assert "two in `tests/test_ligands.py` that fetch from PubChem" in DOC
    assert list(_per_file(collected["slow"])) == ["test_committed_inputs.py"]
    assert "`tests/test_committed_inputs.py`" in DOC
    assert _per_file(collected["rosetta"]) == {"test_rosetta_variants.py": 17, "test_rosetta_docking.py": 32,
                                               "test_structure.py": 1, "test_stage_06.py": 1,
                                               "test_stage_08.py": 1,
                                               "test_stage_09.py": 1}
    assert "Seventeen in `tests/test_rosetta_variants.py`" in DOC
    assert "Thirty-two in `tests/test_rosetta_docking.py`" in DOC
    assert "one in `tests/test_structure.py` and one in `tests/test_stage_06.py`" in DOC
    assert "one in `tests/test_stage_08.py`" in DOC
    assert "one in `tests/test_stage_09.py`" in DOC


def test_the_default_run_really_deselects_exactly_the_marked_tests(collected):
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-p", "no:cacheprovider"],
                       capture_output=True, text=True, cwd=ROOT)
    m = re.search(r"(\d+)/(\d+) tests collected \((\d+) deselected\)", r.stdout)
    assert m, r.stdout[-300:]
    deselected = int(m.group(3))
    assert deselected == len(set(sum(collected.values(), [])))


def test_the_doc_gives_the_commands_and_the_markers_match_pyproject():
    toml = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "-m 'not network and not slow and not rosetta'" in toml
    declared = set(re.findall(r'^\s+"(\w+):', toml.split("markers = [", 1)[1].split("]", 1)[0], flags=re.M))
    assert declared == {"network", "slow", "rosetta"}
    for marker in declared:
        assert f"pytest -m {marker}" in DOC


def test_the_doc_does_not_hardcode_a_pass_count_as_current():
    """An absolute count goes stale on the next added test; only a dated snapshot may carry one."""
    for m in re.finditer(r"\b\d{3,} passed", DOC):
        line = DOC[max(0, m.start() - 120): m.end() + 40]
        assert re.search(r"snapshot|commit `[0-9a-f]{7}`", line), f"undated pass count: {m.group(0)}"
