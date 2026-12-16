"""How this repository enforces its own rules, in one place.

Three claims are made by more than one test module: that `.gitignore` really keeps a class of file
out, that no such file is tracked today, and that no committed file carries a path from a
developer's machine. Each used to be answered by a private copy of the same helper, and the copies
drifted: `test_structure.py` asked `git check-ignore` with `--no-index` and `test_ligands.py`
without it, which made half the ignore assertions in this repository answers about the index rather
than about the rules. `test_repo_docs.py` and `test_rosetta_session.py` kept two spellings of the
marker list, with a comment apologising for it.

So the helpers live here, once, and the modules that make the claims import them. The marker lists
live here too, which means this file necessarily contains every marker and is the one file whose
path-sweep exemption is total -- a cost worth paying once, in the file whose job is to hold them,
rather than in each file that happens to spell a few. Every self-test of these helpers therefore
runs on a constructed directory (`root=tmp_path`), never on the repository.

Nothing here is a test. `tests/test_guards.py` tests these functions; the modules that use them
assert the repository's claims.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from .conftest import ROOT


def git(*args: str, root: Path = ROOT) -> subprocess.CompletedProcess:
    """`git *args` in `root`, captured. Callers check `returncode` themselves."""
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def ignored(path: str, root: Path = ROOT) -> bool:
    """Whether `.gitignore`'s rules cover `path`, asked of the rules and not of the index.

    `--no-index` is load-bearing: without it `git check-ignore` answers "not ignored" for anything
    already tracked, regardless of the rules, which would silently disarm any assertion made about
    a tracked path. An assertion that a path is *not* ignored is the dangerous direction -- it
    passes for every tracked path however the rules are written -- and that is the shape
    `test_ligands.py` carried until the final review found it.
    """
    r = git("check-ignore", "--no-index", "-q", path, root=root)
    assert r.returncode in (0, 1), f"git check-ignore failed on {path}: {r.stderr}"
    return r.returncode == 0


def tracked(root: Path = ROOT) -> list[str]:
    """Every path git tracks, with the non-vacuity check every caller needs.

    Tracked, not merely ignorable: a file added with `git add -f` before the rule existed stays
    tracked forever and no `check-ignore` test would ever notice it. The two assertions below are
    the counterweight -- an empty result (the wrong working directory, a git that failed) would
    satisfy any "no file of this class is tracked" assertion with no work done.
    """
    r = git("ls-files", root=root)
    assert r.returncode == 0, r.stderr
    paths = r.stdout.splitlines()
    assert paths, "git ls-files returned nothing; any check over it would pass vacuously"
    assert "src/bmcpore/structure.py" in paths, "git ls-files did not list the package"
    return paths


# Paths that exist only on a developer's machine: a committed command or constant carrying one of
# these is not runnable by anybody else. The last two are the scratch directories an agent-run
# session leaves behind, which is where the one that shipped was found.
MACHINE_PATH_MARKERS = ("/Users/", "/home/", "/opt/homebrew", "/usr/local/Cellar",
                        "miniforge3", "miniconda", "anaconda3", "/private/tmp/",
                        "/private/var/folders/")

# The subset the package-wide check over `src/` uses: the four a real environment path on a Mac or
# a Linux box would contain. A narrower list on purpose -- that check is about an install location
# baked into a module, not about a test command in a document.
PACKAGE_PATH_MARKERS = ("miniforge3", "/Users/", "/home/", "/opt/homebrew")


def offending_markers(
    rels, permitted: dict[str, frozenset[str]], markers, root: Path = ROOT
) -> dict[str, list[str]]:
    """Map each of `rels` to the markers it contains that it is not permitted to contain.

    The exemption is per file AND per marker. A whole-file blanket was the first version of this
    and it was wrong: injecting a fresh real path into an exempt file was then reported in none of
    them while the comment claimed otherwise. Each entry of `permitted` lists exactly the markers
    that file legitimately contains, so any *other* marker appearing in it still fails.

    `rels` are repository-relative POSIX paths, resolved against `root`.
    """
    offenders: dict[str, list[str]] = {}
    for rel in rels:
        allowed = permitted.get(rel, frozenset())
        text = (root / rel).read_text(encoding="utf-8")
        hits = [m for m in markers if m in text and m not in allowed]
        if hits:
            offenders[rel] = hits
    return offenders
