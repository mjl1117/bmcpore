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
import dataclasses
import re
import subprocess
from typing import get_type_hints

import pytest
import yaml

from bmcpore.config import ConfigError, RegimeConfig, _convert
from bmcpore.stages import STAGES
from bmcpore.stages.s08_ddg_scan import SCOPES

from .conftest import ROOT
from .guards import MACHINE_PATH_MARKERS, offending_markers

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

# A marker may appear in a file that is *discussing* it rather than using it as a path. The
# exemption is per file AND per marker. A whole-file blanket was the first version and it was
# wrong: injecting a fresh real path into any exempt file was reported in none of them, while the
# comment claimed otherwise. Each entry below lists exactly the markers that file legitimately
# contains today, so any *other* marker appearing in it still fails, and
# `test_every_permitted_marker_is_one_its_file_still_contains` fails once an entry goes stale.
#
# Exactly one file is wholly exempt, and it is the file that defines the marker list. The previous
# arrangement had two -- this one, and `tests/test_rosetta_session.py`, which spelled its own copy
# of the four package markers and was therefore exempt for every marker a real developer path would
# contain, while the comment here claimed one file alone. Both now import the lists from
# `tests/guards.py`, so each is exempt only for the markers its own self-tests write out.
_PERMITTED_MARKERS: dict[str, frozenset[str]] = {
    # The guard itself: `/Users/` is the string `load_config` rejects config values for.
    "src/bmcpore/config.py": frozenset({"/Users/"}),
    # Exercises that guard, so it spells the rejected prefix.
    "tests/test_config.py": frozenset({"/Users/"}),
    # Its self-test of the marker helper writes a file containing these three.
    "tests/test_rosetta_session.py": frozenset({"/Users/", "/opt/homebrew", "miniforge3"}),
    # The plan specifying both checks, which quotes the markers they match on.
    "docs/plans/2026-12-08-rosetta-docking-stages.md": frozenset({"/Users/", "miniforge3"}),
    # Defines both marker lists, so it necessarily contains every marker: the one total exemption,
    # which is why every self-test of those helpers runs on a constructed directory instead.
    "tests/guards.py": frozenset(MACHINE_PATH_MARKERS),
    # Its self-tests and docstrings spell these; `/private/tmp/` is the one that shipped.
    "tests/test_guards.py": frozenset({"/Users/", "/opt/homebrew", "miniforge3", "/private/tmp/"}),
    # The exemption table itself has to name the markers it exempts, and this file's prose quotes
    # the shipped `/private/tmp/...` command it was written to catch. Those four and no others: the
    # five remaining markers appearing here would still fail.
    "tests/test_repo_docs.py": frozenset({"/Users/", "/opt/homebrew", "miniforge3", "/private/tmp/"}),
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


# The three `.gitignore` sections that carry the release blockers: no structure, no Rosetta
# material, no model weights. The patterns under these headings are what the README's absence
# section must account for, and they are read out of the file rather than restated here -- the
# previous version of the test below iterated a hardcoded seven-element tuple while its docstring
# said "driven off the ignore patterns", so `*.ent`, `*.sdf`, `*.mdl`, `*.mol` and `*.safetensors`
# were all gitignored and all unmentioned, and adding a pattern could not fail it. The other
# sections (Python, editors, bulk sequence, figures, credentials) are housekeeping, not an absence
# a reader has to be told how to undo.
_ACCOUNTABLE_SECTIONS = ("Structures are never source",
                         "Rosetta ligand definitions are never committed",
                         "Model weights and checkpoints")


def _ignored_patterns(ignore: str, headings: tuple[str, ...]) -> list[str]:
    """Every glob listed under each of `headings`, up to the next section heading."""
    sections = re.split(r"^# ─+ (.*?) ─+$", ignore, flags=re.M)
    by_heading = dict(zip(sections[1::2], sections[2::2]))
    missing = [h for h in headings if h not in by_heading]
    assert not missing, f"no such .gitignore section: {missing} (found {list(by_heading)})"
    return [ln.strip() for h in headings for ln in by_heading[h].splitlines()
            if ln.strip().startswith("*.")]


def test_the_section_reader_finds_the_patterns_and_not_the_comments():
    """The self-test for the line above: a parser that returned nothing would make the check below
    pass on a README that accounts for nothing at all."""
    found = _ignored_patterns((ROOT / ".gitignore").read_text(encoding="utf-8"), _ACCOUNTABLE_SECTIONS)
    assert {"*.pdb", "*.pdb1", "*.cif", "*.ent", "*.mmcif", "*.params", "*.sdf", "*.mdl", "*.mol",
            "*.pt", "*.pth", "*.ckpt", "*.safetensors"} == set(found), found
    assert not any(p.startswith("#") or "never" in p for p in found)
    # a heading that is not there is a failure, not an empty list quietly passing
    with pytest.raises(AssertionError, match="no such .gitignore section"):
        _ignored_patterns("# \u2500\u2500 Structures are never source \u2500\u2500\n*.pdb\n", ("Nope",))


def test_the_readme_accounts_for_every_class_of_file_the_gitignore_keeps_out():
    """`.gitignore` is the enforcement; the README is where a reader learns what is missing and how
    to get it. Driven off the ignore patterns of the three sections that carry a release blocker,
    so adding a new never-committed class without documenting it fails here.
    """
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    patterns = tuple(_ignored_patterns(ignore, _ACCOUNTABLE_SECTIONS))
    assert len(patterns) >= 13, patterns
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

    This is a check on the citation, not on the behaviour: it requires the cited module to define a
    test whose NAME matches, so a test with the right name and an empty body would satisfy it.
    Tightening it would mean parsing assertions. Stated here so the next reader does not over-trust
    it -- what the named tests actually assert is read in `tests/test_structure.py`,
    `tests/test_ligands.py` and `tests/test_guards.py`.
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
    offenders = offending_markers([r for r in swept if not r.startswith(".superpowers/")],
                                  _PERMITTED_MARKERS, MACHINE_PATH_MARKERS)
    assert offenders == {}, _sweep_report(offenders, _in_the_index())


# ── a config example a reader copies is live documentation, whatever its date ──
# `_DATED_RECORDS` exempts `docs/design/` and `docs/plans/` from the *absence* claims above, which
# is right: "stages 06 onward do not exist" was true when it was written. It is wrong for *schema*
# claims. Section 9 of the design document shipped a `docking:` block whose `promote: true` sat one
# indent too deep, so `yaml.safe_load` gave `tiers` a fourth key named `promote` and `load_config`
# would have raised `ConfigError: docking.tiers.promote: expected a mapping, got bool`. It was the
# second config example in that document the schema rejected -- an earlier draft had
# `promote: {enabled: true}` -- and the commit that fixed the first one introduced this one. No test
# could catch either, so this is the guard for the class.

_SCHEMA_CHECKED_DIRS = ("docs/",)

# A document may elide a sub-block and point at the section that spells it out; `tiers: {...}` in
# section 6 does exactly that, deliberately, and `{...}` is not a tier. Skipped by value, not by
# key, so eliding a block never exempts the keys around it.
_ELIDED = ("...", {"...": None}, {Ellipsis: None})


def _yaml_blocks(text: str) -> list[str]:
    return re.findall(r"^```yaml\n(.*?)^```", text, re.M | re.S)


def _schema_faults(block: str) -> list[str]:
    """Every `ConfigError` the mappings in `block` provoke when type-converted.

    Partial by necessity: a documentation block shows the keys it is about, so `_build` on the
    whole dataclass would fail on every key the block legitimately omits. Each key present is
    converted against its own declared type instead, which is what catches a value of the wrong
    shape -- a tier that is a bool, a scalar where a list belongs, an unknown key.
    """
    data = yaml.safe_load(block)
    if not isinstance(data, dict):
        return []
    fields = {f.metadata.get("key", f.name): f for f in dataclasses.fields(RegimeConfig)}
    hints = get_type_hints(RegimeConfig)
    faults = []
    for key, value in data.items():
        if key not in fields:
            faults.append(f"unknown key: {key}")
            continue
        if value in _ELIDED:
            continue
        tp = hints[fields[key].name]
        if dataclasses.is_dataclass(tp) and isinstance(value, dict):
            # one level deeper, for the same reason: the block shows some of the block's keys
            sub = {f.metadata.get("key", f.name): f for f in dataclasses.fields(tp)}
            sub_hints = get_type_hints(tp)
            for k, v in value.items():
                if k not in sub:
                    faults.append(f"unknown key: {key}.{k}")
                elif v not in _ELIDED:
                    try:
                        _convert(sub_hints[sub[k].name], v, f"{key}.{k}")
                    except ConfigError as e:
                        faults.append(str(e))
            continue
        try:
            _convert(tp, value, key)
        except ConfigError as e:
            faults.append(str(e))
    return faults


def test_every_yaml_block_in_the_documentation_converts_against_the_real_schema():
    """A block a reader copies must load. Checked against `config.py`'s own converter, not a
    restatement of it, so the two cannot drift."""
    docs = [r for r in _tracked((".md", ".yaml", ".yml", ".py", ".toml", ".txt", ".cfg"))
            if r.endswith(".md") and r.startswith(_SCHEMA_CHECKED_DIRS)]
    blocks = [(rel, b) for rel in docs
              for b in _yaml_blocks((ROOT / rel).read_text(encoding="utf-8"))]
    assert blocks, "no yaml block found in docs/; this check would pass vacuously"
    checked = {rel for rel, _ in blocks}
    assert "docs/design/2026-12-08-rosetta-stages-design.md" in checked, checked
    faults = {f"{rel}: {f}" for rel, block in blocks for f in _schema_faults(block)}
    assert faults == set(), f"documentation YAML the schema rejects: {sorted(faults)}"


def test_the_schema_check_rejects_the_two_blocks_that_actually_shipped():
    """The non-vacuity counterweight, on the two faults this guard exists for.

    Without it a `_schema_faults` that returned `[]` for everything -- a mis-spelled key map, a
    swallowed exception -- would leave the test above green on any document at all.
    """
    nested_promote = ("docking:\n  tiers:\n    primary:\n      positions: pore\n"
                      "      ligands: all\n      n_trajectories: 100\n    promote: true\n")
    assert any("expected a mapping" in f for f in _schema_faults(nested_promote)), nested_promote
    # the earlier draft's spelling, which the schema never accepted either
    assert _schema_faults("docking:\n  promote: {enabled: true}\n")
    # a tier key that does not exist, and a scalar where a list belongs
    assert _schema_faults("docking:\n  tiers:\n    primary:\n      nonsense: 1\n")
    assert _schema_faults("pore_positions: 37\n")
    # and the shipped configs' own shape passes, so the check is not simply rejecting everything
    assert _schema_faults((ROOT / "configs" / "pdua.yaml").read_text(encoding="utf-8")) == []
    assert _schema_faults("docking:\n  tiers: {...}\n  promote: true\n") == []
