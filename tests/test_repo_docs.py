"""The repository's own prose is true of its code.

This plan shipped a stale documentation claim more than once -- a docstring promising a check that
had been removed, a config example the schema never accepted, a module docstring saying a feature
was impossible after it was implemented -- so the checks here are deliberately keyed on the code
rather than on the wording. Each one reads `STAGES`, `.gitignore` or the file tree and asks whether
the prose agrees; none asserts a sentence for its own sake, because a sentence that a later
correction rewords would then be pinned by a test that can no longer fail for the right reason.

`test_directory_docs.py` is the companion: it checks that every directory has a README naming the
files in it. This file checks that what those READMEs say is so.
"""
import re
import subprocess
import sys

from bmcpore.stages import STAGES
from bmcpore.stages.s08_ddg_scan import SCOPES

from .conftest import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")

# The top-level section that carries the licence obligation, located by what its heading is about
# rather than by its exact wording. Its own text is what the assertions below read: the phrases
# also occur in the absence table further down, so testing the whole file -- or everything above
# `## Install` -- would let the obligation itself be deleted from the headline paragraph while a
# later mention kept the test green. That is coverage that cannot fail, which is worse than none.
_LICENCE_HEADING = next(
    h for h in re.findall(r"^## .*$", README, re.M)
    if re.search(r"licen[cs]e", h, re.I) and "PyRosetta" in h
)


def _licence_section() -> str:
    body = README.split(_LICENCE_HEADING, 1)[1]
    # Stop at the next heading of ANY depth, not just the next `##`. The "what else is absent"
    # subsection sits inside this one and repeats "not redistributable" about Rosetta's own files,
    # so including it would let the headline paragraph drop the obligation with the test still
    # green -- which is the hole a mutation run found when the section ended at `## Install`.
    end = re.search(r"^#{2,} ", body, re.M)
    section = body[: end.start()] if end else body
    assert len(section) > 200, "the licence section is suspiciously short to carry the terms"
    assert "deliberately absent" not in section, "the section ran past its own subsections"
    return section

# Paths that exist only on a developer's machine. The same markers as the package-wide check in
# test_rosetta_session.py, plus the scratch directories an agent-run session leaves behind: a
# committed test command carrying one of these is not runnable by anybody else.
_MACHINE_PATHS = ("/Users/", "/home/", "/opt/homebrew", "/usr/local/Cellar",
                  "miniforge3", "miniconda", "anaconda3", "/private/tmp/", "/private/var/folders/")

# A marker may appear in a file that is *discussing* it rather than using it as a path. The
# exemption is per file AND per marker, the same shape as `_PERMITTED_MARKERS` in
# test_rosetta_session.py -- one idiom for this in the repository, not two. A whole-file blanket
# was the first version and it was wrong: injecting a fresh real path into any exempt file was
# reported in none of them, while the comment claimed otherwise. Each entry below lists exactly the
# markers that file legitimately contains today, so any *other* marker appearing in it still fails.
_PERMITTED_MARKERS: dict[str, frozenset[str]] = {
    # The guard itself: `/Users/` is the string `load_config` rejects config values for.
    "src/bmcpore/config.py": frozenset({"/Users/"}),
    # Exercises that guard, so it spells the rejected prefix.
    "tests/test_config.py": frozenset({"/Users/"}),
    # The package-wide marker check: its `_MARKERS` tuple and its self-test spell all four.
    "tests/test_rosetta_session.py": frozenset({"/Users/", "/home/", "/opt/homebrew", "miniforge3"}),
    # The plan specifying both checks, which quotes the markers they match on.
    "docs/plans/2026-12-08-rosetta-docking-stages.md": frozenset({"/Users/", "miniforge3"}),
    # This file defines `_MACHINE_PATHS`, so it necessarily contains every marker. Stated plainly
    # rather than dressed up: for this one file alone the exemption is total, and that is why the
    # per-marker self-test below exercises the helper on a constructed file instead.
    "tests/test_repo_docs.py": frozenset(_MACHINE_PATHS),
}


def _offending_markers(rels, permitted: dict[str, frozenset[str]]) -> dict[str, list[str]]:
    """Map each file to the markers it contains that it is not permitted to contain.

    Deliberately the same signature and semantics as `test_rosetta_session._offending_markers`,
    over repository-relative paths rather than `Path`s.
    """
    offenders: dict[str, list[str]] = {}
    for rel in rels:
        allowed = permitted.get(rel, frozenset())
        text = (ROOT / rel).read_text(encoding="utf-8")
        hits = [m for m in _MACHINE_PATHS if m in text and m not in allowed]
        if hits:
            offenders[rel] = hits
    return offenders

# Files whose prose describes the code as it is now. A plan and a design document are dated records
# of what was decided -- a plan step that says "stages 06 onward do not exist" was true when it was
# written and is part of the history -- so they are not checked for this; the README, the configs,
# the stage docstrings and the directory READMEs are.
_DATED_RECORDS = ("docs/plans/", "docs/design/", ".superpowers/")

# Files every sweep below must actually have looked at. None is exempt, so a sweep that reached
# only the exempt files cannot pass.
_MUST_BE_SWEPT = ("README.md", "configs/pdua.yaml", "configs/pduj.yaml", "docs/testing.md",
                  "src/bmcpore/stages/README.md", "tests/README.md")


def _in_the_index() -> set[str]:
    """Paths git actually tracks, so an untracked stray can be named as one."""
    r = subprocess.run(["git", "ls-files", "-z", "--cached"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return {p for p in r.stdout.split("\0") if p}


def _names_pattern(text: str, pattern: str) -> bool:
    """Whether `text` names the glob `pattern` as a whole token.

    A plain `in` test is not enough: `"*.pt" in text` is true of `*.pth` and of `*.ptx`, so the
    narrower extension could go unmentioned while the check passed on its longer neighbour.
    """
    return re.search(re.escape(pattern) + r"(?![A-Za-z0-9])", text) is not None


def test_the_whole_pattern_matcher_does_not_accept_a_longer_neighbour():
    """The self-test for the line above, which is the Low this round fixed."""
    assert _names_pattern("weights are *.pt files", "*.pt")
    assert not _names_pattern("weights are *.pth files", "*.pt")
    assert not _names_pattern("weights are *.ptx files", "*.pt")
    assert _names_pattern("`*.pt`, `*.pth`", "*.pth") and _names_pattern("`*.pt`, `*.pth`", "*.pt")
    assert _names_pattern("ignore *.pdb1 too", "*.pdb1")
    assert not _names_pattern("ignore *.pdb1 too", "*.pdb")


def _sweep_report(offenders: dict[str, list[str]], indexed: set[str]) -> str:
    """The failure message, which has to tell a contributor which situation they are in.

    A tracked file is a defect in the repository. An untracked one is scratch in the reader's own
    clone -- swept on purpose, because catching a structure or a machine path *before* it is
    committed is the useful moment, but it must not read as though the repository is broken.
    """
    committed = {r: m for r, m in offenders.items() if r in indexed}
    strays = {r: m for r, m in offenders.items() if r not in indexed}
    report = []
    if committed:
        report.append(f"tracked files carry a path from a developer's machine: {committed}. "
                      f"Replace it with a placeholder; nobody else can run it.")
    if strays:
        report.append(f"NOT TRACKED by git, so not part of this repository and not a repository "
                      f"defect -- these are untracked files in your own working tree: {strays}. "
                      f"Delete them, move them outside the repository, or add them to .gitignore. "
                      f"The sweep covers untracked files deliberately, so that a stray is caught "
                      f"before it is committed.")
    return "  ".join(report)


def _tracked(suffixes: tuple[str, ...]) -> list[str]:
    r = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    found = sorted(p for p in r.stdout.split("\0") if p.endswith(suffixes))
    # Discovery that returned nothing, or only the exempt files, would satisfy every check below
    # with no work done -- the same trap `test_directory_docs.py` guards at its own top.
    assert set(_MUST_BE_SWEPT) <= set(found), f"not discovered: {sorted(set(_MUST_BE_SWEPT) - set(found))}"
    return found


# ── the stage table ───────────────────────────────────────────────────────────

def test_the_readme_stage_table_lists_exactly_the_registered_stages():
    """Derived from `STAGES`, so registering a stage without documenting it fails here, and so does
    a table row for a stage that was never registered or has been removed."""
    documented = set(re.findall(r"^\| `(\d\d_\w+)`", README, re.M))
    assert documented, "no stage rows found in the README table; the pattern no longer matches it"
    assert documented == set(STAGES)


# A sentence claiming some stage is absent. Only the NEGATIVE forms belong here: an optional
# negation would make "stages 01-09 are implemented" -- a true statement -- match as an absence
# claim, which is how the first version of the "unimplemented" addition over-matched.
_ABSENCE = re.compile(
    r"[Ss]tages?\s+`?(?P<subject>\d\d[^.!?]{0,60}?)`?\s*"
    r"(?:do(?:es)? not exist|are not (?:in this repository|here|written)"
    r"|is not (?:in this repository|here|written)|do(?:es)? not yet exist"
    r"|are unwritten|is unwritten|are planned and unwritten"
    r"|are not yet implemented|is not yet implemented"
    r"|are unimplemented|is unimplemented)")


def _absence_claims(text: str) -> list[tuple[list[str], str]]:
    """Absence claims in `text` that are about a REGISTERED stage, as (stage numbers, quote).

    Only the numbers the claim is *about* count -- those between "Stage(s)" and the phrase -- so
    "Stages 10 and 11 do not exist" names 10 and 11 and not an 08 later in the same sentence.
    """
    found = []
    for match in _ABSENCE.finditer(text):
        named = set(re.findall(r"\b(\d\d)\b", match.group("subject")))
        live = sorted(n for n in named if any(s.startswith(n + "_") for s in STAGES))
        if live:
            found.append((live, match.group(0)[:110]))
    return found


def test_no_tracked_document_describes_a_registered_stage_as_unwritten():
    """The README said "Stages 07 onward do not exist" for four releases after they were written,
    and both configs said no stage read their `rosetta:` block while three stages did.

    The claim is checked against the registry, not against a phrase: a sentence saying stage 10 is
    unwritten is true today and must stay allowed, while the same sentence about stage 09 must
    fail. That is what makes this fire when a stage is registered rather than when prose changes.
    """
    offenders: dict[str, list[str]] = {}
    for rel in _tracked((".md", ".yaml", ".yml", ".py", ".toml")):
        if rel == "tests/test_repo_docs.py" or rel.startswith(_DATED_RECORDS):
            continue
        for live, quote in _absence_claims((ROOT / rel).read_text(encoding="utf-8")):
            offenders.setdefault(rel, []).append(f"{live}: {quote}")
    assert offenders == {}, f"registered stages described as absent: {offenders}"


def test_the_absence_phrase_set_catches_each_idiom_and_spares_the_positive_ones():
    """Exercises the pattern itself. The phrase list grew this round and one addition initially
    matched "stages 01-09 are implemented" -- a true sentence -- because the negation was optional.
    A pattern nobody probes is a pattern that silently stops matching, or starts over-matching.
    """
    live = next(s[:2] for s in STAGES)                 # a registered stage number, e.g. "01"
    for claim in (f"Stages {live} onward do not exist.",
                  f"Stage {live} is not in this repository yet.",
                  f"Stages {live} and 11 are unwritten.",
                  f"Stage {live} is not yet implemented.",
                  f"Stages {live}-11 are unimplemented."):
        assert _absence_claims(claim), f"not caught: {claim}"
    for fine in (f"Stages {live}-09 are implemented, registered and runnable.",
                 f"Stage {live} is in this repository.",
                 "Stages 10 and 11 do not exist.",
                 "Stages 10 and 11 are not yet implemented."):
        assert not _absence_claims(fine), f"false positive: {fine}"


def test_each_config_names_only_registered_stages_as_the_readers_of_its_rosetta_block():
    """The comment above `rosetta:` is the only place a reader learns which stages need a licence,
    so it must name at least one and may name no stage that does not exist. Naming none would make
    the comment say nothing, which is the state it was in when it claimed no stage read the block.
    """
    for rel in ("configs/pdua.yaml", "configs/pduj.yaml"):
        comment = (ROOT / rel).read_text(encoding="utf-8").split("\nrosetta:", 1)[0].rsplit("\n\n", 1)[-1]
        comment = "\n".join(ln for ln in comment.splitlines() if ln.startswith("#"))
        named = set(re.findall(r"\b(\d\d_\w+)\b", comment))
        assert named, f"{rel}: the comment above `rosetta:` names no stage that reads it"
        assert named <= set(STAGES), f"{rel}: names unregistered stages {sorted(named - set(STAGES))}"


def test_the_readme_documents_the_scope_flag_the_cli_accepts():
    """`--scope` is the only way to reach stage 08's `all` table from the command line; it was
    unreachable from the CLI entirely until it was wired, which no document said."""
    assert "--scope" in README
    for scope in SCOPES:
        assert re.search(rf"`?--scope`? +`?{scope}`?|`{scope}`", README), scope


# ── the licence, which is the project's top constraint ────────────────────────

def test_the_readme_states_that_a_pyrosetta_licence_is_the_users_own_to_obtain():
    """Getting this wrong is a licensing problem, not a tidiness problem. Asserted on the stable
    anchors -- the download URL, the licence URL and the commercial-licence contact -- rather than
    on a sentence, so rewording the prose cannot quietly remove the obligation.
    """
    section = _licence_section()
    for anchor in ("https://rosettacommons.org/download/",
                   "https://docs.rosettacommons.org/docs/latest/LICENSE",
                   "license@uw.edu", "not redistributable", "free for non-commercial"):
        assert anchor in section, f"the licence section no longer states: {anchor}"
    # and it must say who needs it: every stage whose tests are marked `rosetta` is named here, so
    # a reader is not left to guess which half of the pipeline the obligation applies to
    for stage in ("06", "07", "08", "09"):
        assert stage in section, f"the licence section does not say where stage {stage} stands"


def test_the_licence_section_comes_before_the_install_instructions():
    """A reader who follows the README in order must meet the obligation before being told to
    install anything. Separated from the test above because it is a different claim: that one says
    the terms are stated, this one says they are stated where they will be read."""
    assert README.index(_LICENCE_HEADING) < README.index("\n## Install")


def test_the_readme_accounts_for_every_class_of_file_the_gitignore_keeps_out():
    """`.gitignore` is the enforcement; the README is where a reader learns what is missing and how
    to get it. Driven off the ignore patterns, so adding a new never-committed class without
    documenting it fails here.
    """
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    patterns = ("*.pdb", "*.pdb1", "*.cif", "*.params", "*.pt", "*.pth", "*.ckpt")
    for pattern in patterns:
        assert _names_pattern(ignore, pattern), \
            f"{pattern} is no longer gitignored; the README section is stale"
    absence = README.split("What else is deliberately absent", 1)
    assert len(absence) == 2, "the README no longer says what is deliberately absent"
    section = absence[1].split("\n## ", 1)[0]
    # Whole patterns, not substrings: `"*.pt" in section` was satisfied by `*.pth`, so the README
    # could have accounted for the weights class without ever naming `*.pt` itself.
    for pattern in patterns:
        assert _names_pattern(section, pattern), \
            f"not accounted for in the absence section: {pattern}"
    for token in ("06_prepare_structure", "07_ligand_params", "out/", "pyrosetta.__file__"):
        assert token in section, f"not accounted for in the absence section: {token}"


def test_every_test_module_the_absence_section_names_really_guards_what_it_claims():
    """The section said `tests/test_structure.py` asserted no structure was tracked when that file
    only said so in prose -- a new false claim introduced by the very commit that was correcting
    false claims. The guard now exists; this keeps the citation honest, so the section cannot name
    a module that does not carry such a test.
    """
    section = README.split("What else is deliberately absent", 1)[1].split("\n## ", 1)[0]
    named = sorted(set(re.findall(r"`(tests/\w+\.py)`", section)))
    assert named, "the absence section cites no test module for a rule it says is tested"
    for rel in named:
        path = ROOT / rel
        assert path.is_file(), f"the absence section cites {rel}, which does not exist"
        body = path.read_text(encoding="utf-8")
        guards = re.findall(r"^def (test_\w*(?:tracked|gitignored)\w*)", body, re.M)
        assert guards, f"{rel} is cited as asserting what is not committed, but defines no such test"


# ── no path from a developer's machine in a committed file ────────────────────

def test_a_permitted_marker_does_not_exempt_the_other_markers(tmp_path, monkeypatch):
    """The exemption is per marker, not per file. Proven on a constructed file because the one real
    file whose exemption is total is this one, which defines the marker list.
    """
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    (tmp_path / "mod.py").write_text('A = "/Users/"\nB = "miniforge3"\nC = "/opt/homebrew"\n')
    assert _offending_markers(["mod.py"], {"mod.py": frozenset({"/Users/"})}) == {
        "mod.py": ["/opt/homebrew", "miniforge3"]}
    assert _offending_markers(["mod.py"], {}) == {"mod.py": ["/Users/", "/opt/homebrew", "miniforge3"]}
    assert _offending_markers(["mod.py"], {"mod.py": frozenset(_MACHINE_PATHS)}) == {}
    # and a file with no marker at all needs no entry
    (tmp_path / "clean.py").write_text("x = 1\n")
    assert _offending_markers(["clean.py"], {}) == {}


def test_the_sweep_names_an_untracked_stray_as_untracked_and_not_as_a_defect():
    """Item 5 of the review: the safety is kept, but a contributor whose own scratch file trips it
    must not read the failure as a defect in the repository. Tested on the message builder, because
    neither creating a stray in the working tree nor forcing one into the index was permitted by
    this environment's sandbox.
    """
    offenders = {"docs/testing.md": ["/private/tmp/"], "my_scratch.md": ["/opt/homebrew"]}
    msg = _sweep_report(offenders, indexed={"docs/testing.md"})
    tracked_part, stray_part = msg.split("NOT TRACKED", 1)
    # the tracked file is reported as a repository defect ...
    assert "docs/testing.md" in tracked_part and "placeholder" in tracked_part
    assert "docs/testing.md" not in stray_part
    # ... and the stray is reported as the reader's own, with what to do about it
    assert "my_scratch.md" in stray_part and "my_scratch.md" not in tracked_part
    assert "not a repository defect" in msg and ".gitignore" in stray_part
    # each situation alone produces only its own half
    assert "NOT TRACKED" not in _sweep_report({"docs/testing.md": ["x"]}, {"docs/testing.md"})
    assert "placeholder" not in _sweep_report({"stray.md": ["x"]}, set())


def test_every_permitted_marker_is_one_its_file_still_contains():
    """An exemption whose reason has gone is a blanket waiting to be leaned on. `7a7a6aa`
    placeholdered the last marker in the design document, leaving a whole design document exempt
    for a marker it no longer held; this fails the next time that happens.
    """
    stale = {}
    for rel, allowed in _PERMITTED_MARKERS.items():
        text = (ROOT / rel).read_text(encoding="utf-8")
        gone = sorted(m for m in allowed if m not in text)
        if gone:
            stale[rel] = gone
    assert stale == {}, f"exemptions for markers these files no longer contain: {stale}"


def test_no_tracked_file_carries_an_absolute_path_from_a_developer_machine():
    """A committed `PYTHONPATH=/private/tmp/claude-501/.../pytestpath` is a command nobody else can
    run. `test_rosetta_session.py` makes the same check over `src/` only; this one covers every
    tracked file, documents included, which is where the one that shipped was.

    Untracked-but-not-ignored files are swept too, deliberately: catching a stray before it is
    committed is the useful moment. The message distinguishes them, because on a contributor's
    clone a local scratch file failing the suite must not read as a defect in the repository.
    """
    swept = _tracked((".md", ".yaml", ".yml", ".py", ".toml", ".txt", ".cfg"))
    offenders = _offending_markers([r for r in swept if not r.startswith(".superpowers/")],
                                   _PERMITTED_MARKERS)
    assert offenders == {}, _sweep_report(offenders, _in_the_index())
