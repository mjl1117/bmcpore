"""The helpers in `tests/guards.py`, tested on constructed directories.

Every assertion here runs against a repository made in `tmp_path`, never against this one: a
self-test that read the real tree would be measuring the thing the callers measure, and the point
of these is that the helper answers correctly on a tree whose answer is known in advance.

The first test is the one that matters. `git check-ignore` without `--no-index` reports every
*indexed* path as not-ignored whatever `.gitignore` says, so an assertion that a path is not
ignored passes for any tracked path and tests nothing. That was live in `tests/test_ligands.py`
until the final review found it, and sound there only by the accident that the path it asked about
was untracked. It is demonstrated below rather than described.
"""
import subprocess

import pytest

from .guards import (
    MACHINE_PATH_MARKERS,
    PACKAGE_PATH_MARKERS,
    ignored,
    offending_markers,
    tracked,
)


@pytest.fixture
def repo(tmp_path):
    """A git repository ignoring `*.pdb`, with `kept/keep.pdb` negated back in."""
    r = subprocess.run(["git", "init", "-q"], cwd=tmp_path, capture_output=True, text=True)
    if r.returncode != 0:  # pragma: no cover - a machine without git cannot run these at all
        pytest.skip(f"git init unavailable here: {r.stderr}")
    (tmp_path / ".gitignore").write_text("*.pdb\n!kept/*.pdb\n", encoding="utf-8")
    (tmp_path / "kept").mkdir()
    return tmp_path


def test_the_ignore_answer_comes_from_the_rules_even_for_a_tracked_path(repo):
    """The `--no-index` claim in `ignored`'s docstring, demonstrated both ways round.

    `forced.pdb` is added to the index against the ignore rule, exactly as a `git add -f` before
    the rule existed would leave it. The rules still cover it, and `ignored` says so; the same
    question asked *with* the index says the opposite. Without this, `assert not ignored(p)` would
    be a sentence that cannot fail.
    """
    forced = repo / "forced.pdb"
    forced.write_text("ATOM\n", encoding="utf-8")
    add = subprocess.run(["git", "add", "-f", "forced.pdb"], cwd=repo, capture_output=True, text=True)
    assert add.returncode == 0, add.stderr

    assert ignored("forced.pdb", root=repo) is True
    with_index = subprocess.run(["git", "check-ignore", "-q", "forced.pdb"], cwd=repo)
    assert with_index.returncode == 1, "the index-aware question no longer disagrees; retire this test"


def test_a_negated_pattern_is_reported_as_not_gitignored(repo):
    """The other direction: the helper must not simply answer True for everything."""
    assert ignored("stray/x.pdb", root=repo) is True
    assert ignored("kept/keep.pdb", root=repo) is False
    assert ignored(".gitignore", root=repo) is False


def test_the_tracked_helper_refuses_an_answer_it_cannot_have_checked(repo):
    """Its non-vacuity assertions are the reason it exists, so they are asserted, not assumed."""
    with pytest.raises(AssertionError, match="pass vacuously"):
        tracked(root=repo)
    (repo / "unrelated.txt").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "unrelated.txt"], cwd=repo, check=True, capture_output=True)
    with pytest.raises(AssertionError, match="did not list the package"):
        tracked(root=repo)


def test_a_permitted_marker_does_not_exempt_the_other_markers(tmp_path):
    """The exemption is per marker, not per file.

    One copy of this, replacing the two that `test_repo_docs.py` and `test_rosetta_session.py`
    each carried over their own spelling of the helper.
    """
    (tmp_path / "mod.py").write_text('A = "/Users/"\nB = "miniforge3"\nC = "/opt/homebrew"\n')
    both = {"mod.py": frozenset({"/Users/"})}
    assert offending_markers(["mod.py"], both, MACHINE_PATH_MARKERS, root=tmp_path) == {
        "mod.py": ["/opt/homebrew", "miniforge3"]}
    assert offending_markers(["mod.py"], {}, MACHINE_PATH_MARKERS, root=tmp_path) == {
        "mod.py": ["/Users/", "/opt/homebrew", "miniforge3"]}
    assert offending_markers(["mod.py"], {"mod.py": frozenset(MACHINE_PATH_MARKERS)},
                             MACHINE_PATH_MARKERS, root=tmp_path) == {}
    # and a file with no marker at all needs no entry
    (tmp_path / "clean.py").write_text("x = 1\n")
    assert offending_markers(["clean.py"], {}, MACHINE_PATH_MARKERS, root=tmp_path) == {}


def test_the_marker_list_the_caller_passes_is_the_list_that_is_applied(tmp_path):
    """Two callers use two lists; a helper that ignored its argument would collapse them.

    `/private/tmp/` is in the machine-path list and deliberately not in the package list, so a file
    carrying only that marker is an offender for one check and clean for the other.
    """
    (tmp_path / "doc.md").write_text("PYTHONPATH=/private/tmp/scratch/pytestpath\n")
    assert "/private/tmp/" in MACHINE_PATH_MARKERS and "/private/tmp/" not in PACKAGE_PATH_MARKERS
    assert offending_markers(["doc.md"], {}, MACHINE_PATH_MARKERS, root=tmp_path) == {
        "doc.md": ["/private/tmp/"]}
    assert offending_markers(["doc.md"], {}, PACKAGE_PATH_MARKERS, root=tmp_path) == {}
