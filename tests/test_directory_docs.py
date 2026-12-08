"""Every tracked directory documents itself, and that documentation names what is actually there.

Reads the git index plus untracked files that are not gitignored, instead of walking the
filesystem. Gitignored scratch therefore cannot fail the suite, while a new file that is neither
ignored nor documented fails immediately, before it is committed.

These tests are written against a discovery step that could silently find nothing, which would
make them pass with no work done. Each one therefore asserts that discovery found the known
directories first, and the per-file check refuses a directory whose expected set is empty.
"""
import re
import subprocess
from collections import defaultdict

from .conftest import ROOT

# Discovery must find at least these. A bug that returned an empty or truncated layout would
# otherwise satisfy every assertion below.
_KNOWN = {"configs", "docs", "inputs/pdua", "scripts", "src", "src/bmcpore", "src/bmcpore/io",
          "src/bmcpore/stages", "tests", "tests/fixtures"}


def _tracked() -> list[str]:
    """Repository-relative paths of tracked files and untracked files that are not gitignored."""
    r = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return sorted({p for p in r.stdout.split("\0") if p})


def _layout() -> dict[str, tuple[set[str], set[str]]]:
    """Map each tracked directory to (files directly in it, immediate subdirectory names).

    The repository root is excluded: the top-level README is an introduction, not an index.
    """
    files: dict[str, set[str]] = defaultdict(set)
    subdirs: dict[str, set[str]] = defaultdict(set)
    for path in _tracked():
        parts = path.split("/")
        for depth in range(1, len(parts)):
            d = "/".join(parts[:depth])
            if depth == len(parts) - 1:
                files[d].add(parts[-1])
            else:
                subdirs[d].add(parts[depth])
    return {d: (files[d], subdirs[d]) for d in set(files) | set(subdirs)}


def test_discovery_finds_the_known_directories():
    found = set(_layout())
    assert _KNOWN <= found, f"not discovered: {sorted(_KNOWN - found)}"


def test_every_tracked_directory_has_a_readme():
    layout = _layout()
    assert _KNOWN <= set(layout)
    missing = sorted(d for d in layout if not (ROOT / d / "README.md").is_file())
    assert missing == [], f"directories with no README.md: {missing}"


def test_each_readme_names_every_file_in_its_directory():
    layout = _layout()
    assert _KNOWN <= set(layout)
    gaps: dict[str, list[str]] = {}
    for d, (files, subs) in layout.items():
        readme = ROOT / d / "README.md"
        if not readme.is_file():
            continue  # test_every_tracked_directory_has_a_readme reports this
        quoted = set(re.findall(r"`([^`]+)`", readme.read_text(encoding="utf-8")))
        expected = {f for f in files if f != "README.md"} | {s + "/" for s in subs}
        assert expected, f"{d}: expected set is empty, so this check would pass without doing anything"
        undocumented = sorted(expected - quoted)
        if undocumented:
            gaps[d] = undocumented
    assert gaps == {}, f"files present but not named in their directory's README: {gaps}"
