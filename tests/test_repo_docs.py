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

# A marker may appear in a file that is *discussing* it rather than using it as a path. Each
# exemption names the one reason, so a new hit in one of these files is still reported.
_DISCUSSED_NOT_USED = {
    # The guard itself, and the plan and tests that specify it: `/Users/` is the string config.py
    # matches against, and "miniforge3" is one of the markers the package-wide check forbids.
    "src/bmcpore/config.py",
    "tests/test_config.py",
    "tests/test_rosetta_session.py",
    "tests/test_repo_docs.py",
    "docs/plans/2026-12-08-rosetta-docking-stages.md",
    # Design 3.5 catalogues machine-specific values in the *prior-art scripts* this pipeline
    # replaced, as the defects to lift into config. The conda environment name appears there as the
    # thing being reported, in an already-elided path (`~/miniforge3/envs/.../database`), not as a
    # path anything reads. Left standing and reported to the author rather than rewritten.
    "docs/design/2026-12-08-rosetta-stages-design.md",
}

# Files whose prose describes the code as it is now. A plan and a design document are dated records
# of what was decided -- a plan step that says "stages 06 onward do not exist" was true when it was
# written and is part of the history -- so they are not checked for this; the README, the configs,
# the stage docstrings and the directory READMEs are.
_DATED_RECORDS = ("docs/plans/", "docs/design/", ".superpowers/")

# Files every sweep below must actually have looked at. None is exempt, so a sweep that reached
# only the exempt files cannot pass.
_MUST_BE_SWEPT = ("README.md", "configs/pdua.yaml", "configs/pduj.yaml", "docs/testing.md",
                  "src/bmcpore/stages/README.md", "tests/README.md")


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


def test_no_tracked_document_describes_a_registered_stage_as_unwritten():
    """The README said "Stages 07 onward do not exist" for four releases after they were written,
    and both configs said no stage read their `rosetta:` block while three stages did.

    The claim is checked against the registry, not against a phrase: a sentence saying stage 10 is
    unwritten is true today and must stay allowed, while the same sentence about stage 09 must
    fail. That is what makes this fire when a stage is registered rather than when prose changes.
    """
    absent = (r"[Ss]tages?\s+`?(?P<subject>\d\d[^.!?]{0,60}?)`?\s*"
              r"(?:do(?:es)? not exist|are not (?:in this repository|here|written)"
              r"|is not (?:in this repository|here|written)|do(?:es)? not yet exist"
              r"|are unwritten|is unwritten|are planned and unwritten)")
    offenders: dict[str, list[str]] = {}
    for rel in _tracked((".md", ".yaml", ".yml", ".py", ".toml")):
        if rel == "tests/test_repo_docs.py" or rel.startswith(_DATED_RECORDS):
            continue
        for match in re.finditer(absent, (ROOT / rel).read_text(encoding="utf-8")):
            # Only the numbers the absence claim is *about*: between "Stage(s)" and the phrase, so
            # "Stages 10 and 11 do not exist" names 10 and 11 and not an 08 later in the sentence.
            named = set(re.findall(r"\b(\d\d)\b", match.group("subject")))
            live = sorted(n for n in named if any(s.startswith(n + "_") for s in STAGES))
            if live:
                offenders.setdefault(rel, []).append(f"{live}: {match.group(0)[:110]}")
    assert offenders == {}, f"registered stages described as absent: {offenders}"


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
    for pattern in ("*.pdb", "*.params", "*.pt", "*.pth", "*.ckpt"):
        assert pattern in ignore, f"{pattern} is no longer gitignored; the README section is stale"
    absence = README.split("What else is deliberately absent", 1)
    assert len(absence) == 2, "the README no longer says what is deliberately absent"
    section = absence[1].split("\n## ", 1)[0]
    for token in ("*.pdb", "*.params", "*.pt", "06_prepare_structure", "07_ligand_params",
                  "out/", "pyrosetta.__file__"):
        assert token in section, f"not accounted for in the absence section: {token}"


# ── no path from a developer's machine in a committed file ────────────────────

def test_no_tracked_file_carries_an_absolute_path_from_a_developer_machine():
    """A committed `PYTHONPATH=/private/tmp/claude-501/.../pytestpath` is a command nobody else can
    run. `test_rosetta_session.py` makes the same check over `src/` only; this one covers every
    tracked file, documents included, which is where the one that shipped was.
    """
    offenders: dict[str, list[str]] = {}
    for rel in _tracked((".md", ".yaml", ".yml", ".py", ".toml", ".txt", ".cfg")):
        if rel in _DISCUSSED_NOT_USED or rel.startswith(".superpowers/"):
            continue
        text = (ROOT / rel).read_text(encoding="utf-8")
        hits = [m for m in _MACHINE_PATHS if m in text]
        if hits:
            offenders[rel] = hits
    assert offenders == {}, f"paths from a developer's machine in tracked files: {offenders}"
