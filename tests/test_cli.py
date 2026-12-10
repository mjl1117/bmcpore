"""The ``bmcpore`` command line: stage listing, dispatch, flag propagation, exit codes.

Every flag-propagation test runs with the flag at its NON-default value: the default is what a
CLI that ignores the flag returns for free, so a default-valued test cannot fail.
"""
import importlib
import re
import shutil
from pathlib import Path

import pytest

from bmcpore.cli import main
from bmcpore.config import StageResult
from bmcpore.fasta import read_fasta, write_fasta
from bmcpore.stages import STAGES
from bmcpore.stages import s08_ddg_scan as s08

from .conftest import CONFIGS, ROOT

try:
    import tomllib
except ImportError:  # Python 3.10: the dev extra installs tomli
    import tomli as tomllib

CFG = str(CONFIGS / "pdua.yaml")
HOMOLOGS = ROOT / "inputs" / "pdua" / "homologs.fasta"
NAMES = ["01_fetch_homologs", "02_align", "03_conservation", "04_select_targets", "05_coevolution",
         "06_prepare_structure", "07_ligand_params", "08_ddg_scan",
         "09_dock_ligands"]

needs_aligner = pytest.mark.skipif(
    shutil.which("muscle") is None and shutil.which("clustalo") is None, reason="no aligner on PATH"
)


@pytest.fixture()
def small_set(tmp_path):
    """The reference plus 39 committed homologs, unaligned: stage 01's ``--from-file`` input."""
    records = read_fasta(HOMOLOGS)
    assert "P0A1C7" in records[0][0]
    path = tmp_path / "small.fasta"
    write_fasta(path, records[:40])
    return path


def _run(argv, capsys):
    rc = main(argv)
    out = capsys.readouterr()
    return rc, out.out, out.err


# ── the console script ────────────────────────────────────────────────────────

def test_declared_console_script_resolves_to_a_callable():
    """pyproject.toml declared ``bmcpore.cli:main`` while no cli.py existed, so the entry point an
    editable install creates was broken. Read the declaration rather than hardcoding it, so a
    rename in either place cannot desynchronise."""
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    assert "bmcpore" in scripts
    for name, target in scripts.items():
        module, _, attr = target.partition(":")
        assert module and attr, f"script {name!r} has a malformed target {target!r}"
        fn = getattr(importlib.import_module(module), attr)
        assert callable(fn), f"console script {name!r} -> {target} is not callable"


def test_the_console_script_runs_and_returns_an_int(capsys):
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    module, _, attr = scripts["bmcpore"].partition(":")
    rc = getattr(importlib.import_module(module), attr)(["stages"])
    assert rc == 0 and "02_align" in capsys.readouterr().out


# ── stages ────────────────────────────────────────────────────────────────────

def test_stages_lists_the_registry_in_pipeline_order(capsys):
    rc, out, _ = _run(["stages"], capsys)
    assert rc == 0
    lines = out.split()
    assert lines == list(STAGES)          # one source of truth: the CLI cannot disagree with execution
    assert lines == NAMES                 # and the shipped names carry no `s` prefix
    assert lines.index("01_fetch_homologs") < lines.index("02_align") < lines.index("03_conservation")


# ── argument errors ───────────────────────────────────────────────────────────

def test_unknown_stage_is_rejected_with_exit_2_and_names_the_valid_ones(capsys):
    rc, out, err = _run(["run", "99_nope", "--config", CFG], capsys)
    assert rc == 2 and out == ""
    assert "99_nope" in err and all(n in err for n in NAMES)


def test_the_s_prefixed_spelling_is_not_an_alias(capsys):
    rc, _, err = _run(["run", "s03_conservation", "--config", CFG, "--dry-run"], capsys)
    assert rc == 2 and "s03_conservation" in err


def test_unknown_until_is_rejected(capsys):
    rc, _, err = _run(["run", "all", "--config", CFG, "--until", "s02_align", "--dry-run"], capsys)
    assert rc == 2 and "s02_align" in err


def test_until_with_a_single_stage_is_rejected_rather_than_ignored(capsys):
    rc, _, err = _run(["run", "03_conservation", "--config", CFG, "--until", "02_align", "--dry-run"], capsys)
    assert rc == 2 and "--until" in err


def test_a_missing_config_is_exit_2(tmp_path, capsys):
    rc, _, err = _run(["run", "all", "--config", str(tmp_path / "absent.yaml"), "--dry-run"], capsys)
    assert rc == 2 and "absent.yaml" in err


def test_a_malformed_config_is_exit_2(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("regime: pdua\nnot_a_key: 1\n")
    rc, _, err = _run(["run", "all", "--config", str(bad), "--dry-run"], capsys)
    assert rc == 2 and "not_a_key" in err


def test_no_subcommand_is_exit_2(capsys):
    assert main([]) == 2


# ── flag propagation, with a recording fake for every stage ───────────────────

@pytest.fixture()
def recorder(monkeypatch):
    calls = []

    def make(name):
        def fake(cfg, io):
            calls.append((name, io))
            return StageResult(name, [], skipped=False, meta={"dry_run": io.dry_run, "would_run": True})
        return fake

    for name in list(STAGES):
        monkeypatch.setitem(STAGES, name, make(name))
    return calls


def test_until_stops_at_the_named_stage(recorder, tmp_path, capsys):
    rc, _, _ = _run(["run", "all", "--config", CFG, "--until", "02_align", "--out", str(tmp_path)], capsys)
    assert rc == 0
    assert [n for n, _ in recorder] == ["01_fetch_homologs", "02_align"]


def test_until_the_last_stage_runs_everything_and_until_the_first_runs_one(recorder, tmp_path, capsys):
    assert main(["run", "all", "--config", CFG, "--until", "09_dock_ligands", "--out", str(tmp_path)]) == 0
    assert [n for n, _ in recorder] == NAMES
    recorder.clear()
    assert main(["run", "all", "--config", CFG, "--until", "01_fetch_homologs", "--out", str(tmp_path)]) == 0
    assert [n for n, _ in recorder] == ["01_fetch_homologs"]


def test_all_without_until_runs_every_registered_stage_in_order(recorder, tmp_path):
    assert main(["run", "all", "--config", CFG, "--out", str(tmp_path)]) == 0
    assert [n for n, _ in recorder] == list(STAGES)


def test_a_single_stage_runs_only_that_stage(recorder, tmp_path):
    assert main(["run", "03_conservation", "--config", CFG, "--out", str(tmp_path)]) == 0
    assert [n for n, _ in recorder] == ["03_conservation"]


def test_flags_reach_every_stage_at_their_non_default_values(recorder, tmp_path):
    src = tmp_path / "from.fasta"
    assert main(["run", "all", "--config", CFG, "--out", str(tmp_path / "root"), "--force",
                 "--dry-run", "--from-file", str(src)]) == 0
    assert recorder, "no stage ran"
    for _, io in recorder:
        assert io.force is True and io.dry_run is True
        assert io.from_file == src
        assert io.out_dir == tmp_path / "root" / "pdua"   # <out>/<regime>


def test_flags_default_to_off_and_the_default_out_root_is_out(recorder):
    assert main(["run", "01_fetch_homologs", "--config", CFG]) == 0
    (_, io), = recorder
    assert io.force is False and io.dry_run is False and io.from_file is None
    assert io.out_dir == Path("out") / "pdua"


# ── --scope ───────────────────────────────────────────────────────────────────

def test_scope_reaches_every_stage_through_io_at_its_non_default_value(recorder, tmp_path):
    """`selected` is the default, so the flag is exercised at `all`: a CLI that parsed --scope and
    dropped it would still hand every stage `selected` and pass a default-valued assertion."""
    assert main(["run", "all", "--config", CFG, "--out", str(tmp_path), "--scope", "all"]) == 0
    assert recorder, "no stage ran"
    assert {io.scope for _, io in recorder} == {"all"}


def test_an_unknown_scope_is_rejected_with_exit_2_and_names_the_valid_ones(capsys):
    rc, out, err = _run(["run", "08_ddg_scan", "--config", CFG, "--scope", "everything"], capsys)
    assert rc == 2 and out == ""
    assert "everything" in err and all(s in err for s in s08.SCOPES)


def test_the_scope_the_cli_offers_is_the_scope_set_stage_08_has(capsys):
    """One source of truth, as `bmcpore stages` is for the stage names: the CLI cannot offer a
    scope stage 08 would refuse, nor hide one it accepts."""
    rc, _, err = _run(["run", "08_ddg_scan", "--config", CFG, "--scope", "everything"], capsys)
    assert rc == 2
    offered = set(re.findall(r"[\w]+", err.split("valid scopes:", 1)[1]))
    assert offered == set(s08.SCOPES)


@pytest.mark.parametrize("argv_scope, table", [([], "ddg_scan_selected.csv"),
                                               (["--scope", "all"], "ddg_scan_all.csv")])
def test_the_scope_decides_which_stage_08_table_stage_09_asks_for(argv_scope, table, tmp_path, capsys):
    """Through the real stage 09, not a recorder: a dry run on an empty tree reports the upstream
    table it would need, and that name is scope-templated. Both arms are asserted, so a stage that
    ignored --scope and always named one table would fail the other."""
    rc, out, _ = _run(["run", "09_dock_ligands", "--config", CFG, "--out", str(tmp_path),
                       "--dry-run", *argv_scope], capsys)
    assert rc == 0, out
    assert table in out
    other = {"ddg_scan_selected.csv", "ddg_scan_all.csv"} - {table}
    assert not (other & set(out.split()))


def test_a_failing_stage_stops_the_run_with_exit_1_and_says_which(recorder, monkeypatch, tmp_path, capsys):
    def boom(cfg, io):
        raise FileNotFoundError("no such input")
    monkeypatch.setitem(STAGES, "02_align", boom)
    rc, _, err = _run(["run", "all", "--config", CFG, "--out", str(tmp_path)], capsys)
    assert rc == 1
    assert "02_align" in err and "no such input" in err
    assert [n for n, _ in recorder] == ["01_fetch_homologs"]      # nothing after the failure ran


def test_a_bug_in_a_stage_is_not_swallowed(monkeypatch, tmp_path):
    def bug(cfg, io):
        raise KeyError("a real bug")
    monkeypatch.setitem(STAGES, "01_fetch_homologs", bug)
    with pytest.raises(KeyError):
        main(["run", "01_fetch_homologs", "--config", CFG, "--out", str(tmp_path)])


# ── real stages, real files ───────────────────────────────────────────────────

def test_dry_run_writes_nothing(small_set, tmp_path, capsys):
    out_root = tmp_path / "out"
    rc, out, _ = _run(["run", "all", "--config", CFG, "--out", str(out_root), "--dry-run",
                       "--from-file", str(small_set)], capsys)
    assert rc == 0
    assert not out_root.exists()
    assert "dry run" in out.lower() and "01_fetch_homologs" in out


def test_rerun_is_a_noop_and_says_up_to_date(small_set, tmp_path, capsys):
    argv = ["run", "01_fetch_homologs", "--config", CFG, "--out", str(tmp_path / "o"), "--from-file", str(small_set)]
    rc, first, _ = _run(argv, capsys)
    assert rc == 0 and "up to date" not in first
    produced = tmp_path / "o" / "pdua" / "homologs.fasta"
    before = produced.stat().st_mtime_ns
    rc, second, _ = _run(argv, capsys)
    assert rc == 0 and "up to date" in second
    assert produced.stat().st_mtime_ns == before


def test_force_reruns_a_current_stage(small_set, tmp_path, capsys):
    argv = ["run", "01_fetch_homologs", "--config", CFG, "--out", str(tmp_path / "o"), "--from-file", str(small_set)]
    assert main(argv) == 0
    capsys.readouterr()
    produced = tmp_path / "o" / "pdua" / "homologs.fasta"
    before = produced.stat().st_mtime_ns
    rc, out, _ = _run([*argv, "--force"], capsys)
    assert rc == 0 and "up to date" not in out
    assert produced.stat().st_mtime_ns != before


def test_a_missing_from_file_is_exit_1_with_the_path(tmp_path, capsys):
    rc, _, err = _run(["run", "01_fetch_homologs", "--config", CFG, "--out", str(tmp_path),
                       "--from-file", str(tmp_path / "nope.fasta")], capsys)
    assert rc == 1 and "nope.fasta" in err


@needs_aligner
def test_run_all_until_04_completes_from_clean_and_rerun_is_a_noop(small_set, tmp_path, capsys):
    """Stages 01-04 run end to end, on 40 sequences so it finishes in seconds. Stopping at 04 is
    deliberate: 05 onward is covered by its own suite, and 06 reaches the network."""
    argv = ["run", "all", "--config", CFG, "--out", str(tmp_path / "o"), "--until", "04_select_targets",
            "--from-file", str(small_set)]
    rc, first, err = _run(argv, capsys)
    assert rc == 0, err
    d = tmp_path / "o" / "pdua"
    for name in ("homologs.fasta", "aligned.fasta", "conservation.csv", "ssm_targets.csv"):
        assert (d / name).is_file(), name
    assert not (d / "mi_apc.csv").exists()                        # --until 04 did not run stage 05
    assert "up to date" not in first
    mtimes = {p.name: p.stat().st_mtime_ns for p in d.iterdir()}
    rc, second, _ = _run(argv, capsys)
    assert rc == 0
    assert second.count("up to date") == 4
    assert {p.name: p.stat().st_mtime_ns for p in d.iterdir()} == mtimes


# ── degradation is visible through the CLI ────────────────────────────────────

def test_the_summary_line_carries_the_degradation_state(small_set, tmp_path, capsys):
    """40 sequences is below min_sequences=100: the line must say so, not merely `done`."""
    argv = ["run", "01_fetch_homologs", "--config", CFG, "--out", str(tmp_path / "o"), "--from-file", str(small_set)]
    rc, out, err = _run(argv, capsys)
    assert rc == 0
    line = next(ln for ln in out.splitlines() if ln.startswith("[01_fetch_homologs]"))
    assert "DEGRADED" in line and "below_min_sequences=True" in line
    rc, again, _ = _run(argv, capsys)                       # the no-op line states it too
    assert "up to date" in again and "DEGRADED" in again and "below_min_sequences=True" in again


@needs_aligner
def test_degraded_state_reaches_every_later_stage_line_and_warnings_reach_stderr(small_set, tmp_path, capsys):
    rc, out, err = _run(["run", "all", "--config", CFG, "--out", str(tmp_path / "o"), "--until", "04_select_targets",
                         "--from-file", str(small_set)], capsys)
    assert rc == 0
    lines = {ln.split("]")[0].lstrip("["): ln for ln in out.splitlines() if ln.startswith("[")}
    assert "fallback_used=False" in lines["02_align"] and "DEGRADED" not in lines["02_align"]
    assert "DEGRADED" in lines["03_conservation"] and "low_n=94" in lines["03_conservation"]
    assert "DEGRADED" in lines["04_select_targets"] and "low_n=" in lines["04_select_targets"]
    # the stage warnings are emitted deliberately, to stderr, not via Python's last-resort handler
    assert "below conservation.min_sequences" in err and "low_n" in err


def test_a_clean_state_is_stated_and_not_marked_degraded():
    from bmcpore.cli import _state
    assert _state({"fallback_used": False, "low_n_rows": 0}) == "  [fallback_used=False, low_n=0]"
    assert "DEGRADED" in _state({"fallback_used": True, "low_n_rows": 0})
    assert "DEGRADED" in _state({"fallback_used": False, "low_n_rows": 3})
    assert "DEGRADED" in _state({"n_low_n_rows": 2, "n_fallback_rows": 0})
    assert "DEGRADED" in _state({"fallback_used": False, "low_n": "unknown (not computed in a dry run)"})
    assert _state({"dry_run": True}) == ""


def test_logging_is_configured_once_and_only_on_the_bmcpore_logger(capsys):
    import logging
    main(["stages"])
    main(["stages"])
    log = logging.getLogger("bmcpore")
    handlers = [h for h in log.handlers if type(h).__name__ == "_StderrHandler"]
    assert len(handlers) == 1 and log.level == logging.WARNING
    logging.getLogger("bmcpore.stages.s03_conservation").warning("deliberate")
    assert "deliberate" in capsys.readouterr().err
    assert logging.getLogger().handlers == [] or all(type(h).__name__ != "_StderrHandler" for h in logging.getLogger().handlers)


# ── --traceback ───────────────────────────────────────────────────────────────

def test_traceback_flag_reraises_a_domain_error_and_default_does_not(monkeypatch, tmp_path, capsys):
    def boom(cfg, io):
        raise ValueError("domain failure")
    monkeypatch.setitem(STAGES, "01_fetch_homologs", boom)
    argv = ["run", "01_fetch_homologs", "--config", CFG, "--out", str(tmp_path)]
    rc, _, err = _run(argv, capsys)
    assert rc == 1 and "domain failure" in err and "Traceback" not in err
    with pytest.raises(ValueError, match="domain failure"):
        main([*argv, "--traceback"])
