"""Stage 08: the saturation ddG scan, with the scorer, the pose loader and the pose writer replaced.

The stage logic (which positions, the per-chain division, NaN handling, the checkpoint and what
invalidates it, which files are written where) is pure given those three seams, so it runs by
default with no PyRosetta. One ``rosetta``-marked test at the end runs the real scorer on one
position of the in-memory ring assembly, to show the seams are wired to the real thing.

The fake scorer's totals are a formula chosen so every variant differs; the tests that name a number
say where it comes from. Nothing here scans a real position set.
"""
from __future__ import annotations

import csv
import dataclasses
import importlib
import json
import math
import re
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from bmcpore.config import SymmetryCfg, load_config
from bmcpore.conservation import STANDARD_AAS
from bmcpore.rosetta.protocol import ScoreProtocol, VariantScore
from bmcpore.stages import STAGES, StageIO, manifest_path_for
from bmcpore.stages import s08_ddg_scan as s08

from .conftest import CONFIGS
from .test_structure import SEQ, write_assembly


# --------------------------------------------------------------------------------------------
# A small world: structure, reference, targets, and a scorer that is a formula
# --------------------------------------------------------------------------------------------

N_STRUCTURE = 8        # residues 1..8 are in the structure; 9 and 10 are in the reference only
N_REFERENCE = 10
NONSTANDARD = 4        # reference residue 4 is not one of the twenty
TARGETS = [2, 5]       # stage 04's selection: deliberately NOT the pore, and must not be scanned at `selected`
PORE = [3, 6, 8]       # pore_positions: the whole of the `selected` scope
SELECTED = PORE
ALL = [1, 2, 3, 5, 6, 7, 8]   # standard in the reference AND present in every chain


def total(pos, aa):
    """The fake's kept total: distinct for every (position, residue)."""
    return -100.0 + 0.25 * STANDARD_AAS.index(aa) + 0.5 * pos


class FakeScorer:
    """Stands in for ``score_variant``. Records every call; ``on_best`` receives a fake pose."""

    def __init__(self):
        self.calls = []
        self.nan = set()            # (position, aa) with no score
        self.clash = set()          # (position, aa) whose fa_rep is huge
        self.identical_trials = False
        self.bad_trial = set()      # (position, aa) whose FIRST trial failed but whose total is kept
        self.die_after = None       # raise after this many mutant calls have been made

    def mutants(self):
        return [c for c in self.calls if c["mutant"]]

    def __call__(self, pose, pos, aa, chains, protocol, on_best=None):
        mutant = on_best is not None
        self.calls.append({"pos": pos, "aa": aa, "chains": list(chains), "n_trials": protocol.n_trials,
                           "mutant": mutant})
        if mutant and self.die_after is not None and len(self.mutants()) > self.die_after:
            raise RuntimeError("killed")
        n = protocol.n_trials
        if (pos, aa) in self.nan:
            return VariantScore(math.nan, math.nan, (math.nan,) * n)
        t = total(pos, aa)
        trials = (t,) * n if self.identical_trials else tuple(t + 0.1 * k for k in range(n))
        if (pos, aa) in self.bad_trial:
            trials = (math.nan,) + trials[1:]
        if mutant:
            on_best(SimpleNamespace(tag=f"{pos}{aa}"))
        return VariantScore(t, 90.0 if (pos, aa) in self.clash else 1.0, trials)


def make_cfg(chains="ABCDEF", n_trials=3, pore=PORE):
    base = load_config(CONFIGS / "pdua.yaml")
    return dataclasses.replace(
        base, pore_positions=list(pore), symmetry=SymmetryCfg(equivalent_chains=list(chains)),
        rosetta=dataclasses.replace(base.rosetta, n_trials=n_trials))


def build_inputs(out, chains="ABCDEF", n_structure=N_STRUCTURE, targets=TARGETS):
    out.mkdir(parents=True, exist_ok=True)
    write_assembly(out / "prepared.pdb", list(chains), layout="chains", altloc=False, waters=0, ligand=False,
                   all_chains_residues=n_structure)
    cons = pd.DataFrame({
        "residue_num": range(1, N_REFERENCE + 1),
        "ref_aa": ["X" if n == NONSTANDARD else SEQ[n - 1] for n in range(1, N_REFERENCE + 1)],
        "ref_standard": [n != NONSTANDARD for n in range(1, N_REFERENCE + 1)],
    })
    cons.to_csv(out / "conservation.csv", index=False)
    pd.DataFrame({"residue_num": list(targets)}).to_csv(out / "ssm_targets.csv", index=False)  # present, and ignored


@pytest.fixture
def world(tmp_path):
    out = tmp_path / "out"
    build_inputs(out)
    scorer = FakeScorer()
    loads = []

    def load_pose(path, protocol):
        loads.append(path)
        return SimpleNamespace(tag="input")

    def dump_pose(pose, path):
        path.write_text(f"POSE {pose.tag}\n", encoding="utf-8")

    def run(cfg=None, scope="selected", **io_kw):
        return s08.run(cfg or make_cfg(), StageIO(out_dir=out, **io_kw), scope=scope, scorer=scorer,
                       load_pose=load_pose, dump_pose=dump_pose)

    return SimpleNamespace(out=out, tmp=tmp_path, scorer=scorer, loads=loads, run=run)


def table(w, scope="selected"):
    return pd.read_csv(w.out / f"ddg_scan_{scope}.csv")


def raw_rows(w, scope="selected"):
    with open(w.out / f"ddg_scan_{scope}.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def manifest(w, name):
    return json.loads(manifest_path_for(w.out / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------
# Scope
# --------------------------------------------------------------------------------------------

def test_scope_selects_the_position_set_and_names_the_output(world):
    sel = world.run(scope="selected")
    assert sel.outputs[0].name == "ddg_scan_selected.csv"
    # the pore positions and only those: stage 04's targets (2 and 5, both resolvable) are not scanned here
    assert sorted(table(world)["residue_num"].unique()) == SELECTED
    assert not {2, 5} & set(table(world)["residue_num"])

    every = world.run(scope="all")
    assert every.outputs[0].name == "ddg_scan_all.csv"
    # standard in the reference and present in every chain: 4 is not standard, 9 and 10 are not in the structure
    assert sorted(table(world, "all")["residue_num"].unique()) == ALL


def test_rows_are_ordered_by_position_then_alphabet_with_the_wild_type_left_out(world):
    world.run()
    # Independent oracle: the order the design states, spelled out rather than taken from enumerate_variants.
    expected = [(p, aa) for p in SELECTED for aa in "ACDEFGHIKLMNPQRSTVWY" if aa != SEQ[p - 1]]
    assert list(zip(table(world)["residue_num"], table(world)["mut_aa"])) == expected
    assert (table(world)["ref_aa"] == [SEQ[p - 1] for p, _ in expected]).all()


def test_the_registry_runs_this_stage_and_an_unknown_scope_is_refused(world):
    assert STAGES[s08.STAGE] is s08.run and s08.STAGE == "08_ddg_scan"
    with pytest.raises(ValueError, match="scope"):
        world.run(scope="everything")
    with pytest.raises(ValueError, match="scope"):
        s08.output_for("")


def test_scope_is_in_the_manifest_params_so_the_two_scopes_do_not_invalidate_each_other(world):
    world.run(scope="selected")
    world.run(scope="all")
    assert manifest(world, "ddg_scan_selected.csv")["params"]["scope"] == "selected"
    assert manifest(world, "ddg_scan_all.csv")["params"]["scope"] == "all"
    n = len(world.scorer.calls)
    assert world.run(scope="selected").skipped is True    # running `all` did not stale `selected`
    assert world.run(scope="all").skipped is True
    assert len(world.scorer.calls) == n


def test_each_scope_has_its_own_checkpoint_path(world):
    world.scorer.die_after = 3
    with pytest.raises(RuntimeError):
        world.run(scope="selected")
    assert (world.out / "ddg_scan_selected.checkpoint.csv").exists()
    assert not (world.out / "ddg_scan_all.checkpoint.csv").exists()


# --------------------------------------------------------------------------------------------
# ddg_per_chain_reu: the symmetric cost shared out, divided by the chains actually mutated
# --------------------------------------------------------------------------------------------

def test_per_chain_ddg_is_the_assembly_ddg_divided_by_the_chains_mutated(world):
    world.run()
    row = table(world).query("residue_num == 6 and mut_aa == 'A'").iloc[0]
    # Independent oracle, worked by hand from the fake's formula: G is index 5 and A index 0 of
    # ACDEFGHIKLMNPQRSTVWY, so the mutant is 1.25 lower than the wild type at the same position.
    assert row["ddg_reu"] == pytest.approx(-1.25)
    assert row["ddg_per_chain_reu"] == pytest.approx(-1.25 / 6)
    assert row["dg_wt_local_reu"] == pytest.approx(-95.75)
    assert row["dg_variant_reu"] == pytest.approx(-97.0)


def test_the_divisor_is_the_configured_chain_count_not_a_literal_six(tmp_path):
    out = tmp_path / "out"
    build_inputs(out, chains="ABC")
    scorer = FakeScorer()
    s08.run(make_cfg(chains="ABC"), StageIO(out_dir=out), scorer=scorer,
            load_pose=lambda p, pr: SimpleNamespace(tag="i"),
            dump_pose=lambda pose, path: path.write_text("p"))
    row = pd.read_csv(out / "ddg_scan_selected.csv").query("residue_num == 6 and mut_aa == 'A'").iloc[0]
    assert row["ddg_reu"] == pytest.approx(-1.25)
    assert row["ddg_per_chain_reu"] == pytest.approx(-1.25 / 3)
    assert {tuple(c["chains"]) for c in scorer.calls} == {("A", "B", "C")}   # and that is what was mutated


def test_the_scorer_is_given_every_equivalent_chain_for_baseline_and_mutant(world):
    world.run()
    assert {tuple(c["chains"]) for c in world.scorer.calls} == {tuple("ABCDEF")}
    base = [c for c in world.scorer.calls if not c["mutant"]]
    assert sorted(c["pos"] for c in base) == SELECTED          # one baseline per position, as the wild type
    assert all(c["aa"] == SEQ[c["pos"] - 1] for c in base)


# --------------------------------------------------------------------------------------------
# NaN is no data; 0.0 is a measured zero
# --------------------------------------------------------------------------------------------

def test_a_single_trial_reports_nan_spread_not_zero(world):
    world.run(cfg=make_cfg(n_trials=1))
    assert table(world)["trial_spread"].isna().all()
    assert {r["trial_spread"] for r in raw_rows(world)} == {""}      # an empty field, not "0" or "nan"


def test_a_measured_zero_spread_is_written_as_zero_and_stays_distinct_from_no_data(world):
    world.scorer.identical_trials = True
    world.run(cfg=make_cfg(n_trials=3))
    assert {r["trial_spread"] for r in raw_rows(world)} == {"0.0"}
    assert (table(world)["trial_spread"] == 0.0).all()
    assert not table(world)["trial_spread"].isna().any()


def test_n_trials_reports_the_usable_trials_and_the_spread_rests_on_them(world):
    world.scorer.bad_trial = {(6, "A")}
    world.run(cfg=make_cfg(n_trials=4))
    df = table(world)
    bad = df.query("residue_num == 6 and mut_aa == 'A'").iloc[0]
    good = df.query("residue_num == 6 and mut_aa == 'C'").iloc[0]
    assert good["n_trials"] == 4 and good["trial_spread"] == pytest.approx(0.3)
    assert bad["n_trials"] == 3 and bad["trial_spread"] == pytest.approx(0.2)   # trials 0.1..0.3 survive


def test_a_variant_with_no_score_reports_zero_usable_trials(world):
    world.scorer.nan = {(6, "A")}
    world.run()
    row = table(world).query("residue_num == 6 and mut_aa == 'A'").iloc[0]
    assert row["n_trials"] == 0 and math.isnan(row["trial_spread"])


def test_a_variant_that_fails_to_score_is_nan_in_every_derived_column_and_has_no_pose(world):
    world.scorer.nan = {(6, "A")}
    world.run()
    row = [r for r in raw_rows(world) if r["residue_num"] == "6" and r["mut_aa"] == "A"][0]
    for col in ("ddg_reu", "ddg_per_chain_reu", "dg_variant_reu", "fa_rep", "trial_spread"):
        assert row[col] == "", col
    assert row["dg_wt_local_reu"] == "-95.75"          # the baseline did score
    df = table(world)
    assert df.query("residue_num == 6 and mut_aa == 'A'")[["ddg_reu", "ddg_per_chain_reu"]].isna().all(axis=None)
    assert len(df) == 19 * len(SELECTED)               # kept, not dropped
    assert not (world.out / "poses" / "G6A.pdb").exists()
    assert (world.out / "poses" / "G6C.pdb").exists()


def test_a_baseline_that_fails_to_score_makes_every_ddg_at_that_position_nan(world):
    world.scorer.nan = {(6, "G")}
    world.run()
    at6 = table(world).query("residue_num == 6")
    assert at6["ddg_reu"].isna().all() and at6["ddg_per_chain_reu"].isna().all()
    assert at6["dg_wt_local_reu"].isna().all()
    assert at6["dg_variant_reu"].notna().all()          # the mutants did score; only the comparison is lost
    assert table(world).query("residue_num != 6")["ddg_reu"].notna().all()


def test_a_stale_pose_is_removed_when_a_rerun_cannot_score_that_variant(world):
    world.run()
    pose = world.out / "poses" / "G6A.pdb"
    assert pose.exists()
    world.scorer.nan = {(6, "A")}
    world.run(force=True)
    assert not pose.exists()


# --------------------------------------------------------------------------------------------
# Clash-dominated rows are kept
# --------------------------------------------------------------------------------------------

def test_clash_dominated_rows_are_kept_not_dropped(world):
    world.scorer.clash = {(3, "W"), (6, "P"), (8, "Y")}
    world.run()
    df = table(world)
    assert len(df) == 19 * len(SELECTED)                                   # nothing removed
    flagged = {(int(r.residue_num), r.mut_aa) for r in df[df["clash_dominated"]].itertuples()}
    assert flagged == world.scorer.clash
    kept = df.query("residue_num == 6 and mut_aa == 'P'").iloc[0]
    assert kept["ddg_reu"] == pytest.approx(total(6, "P") - total(6, "G"))   # and it still carries its ddG


def test_the_clash_threshold_is_the_configured_fraction(world):
    # fa_rep 90 against |total| of about 97: a clash at the shipped 0.5, not at 0.99
    world.scorer.clash = {(6, "P")}
    flag = lambda: bool(table(world).query("residue_num == 6 and mut_aa == 'P'")["clash_dominated"].item())  # noqa: E731
    world.run()
    assert flag() is True
    cfg = make_cfg()
    world.run(cfg=dataclasses.replace(cfg, rosetta=dataclasses.replace(cfg.rosetta, clash_fa_rep_fraction=0.99)))
    assert flag() is False


# --------------------------------------------------------------------------------------------
# Resume
# --------------------------------------------------------------------------------------------

def test_an_interrupted_scan_resumes_to_the_same_table_and_scores_only_what_is_left(world, tmp_path):
    full = tmp_path / "full"
    build_inputs(full / "out")
    s08.run(make_cfg(), StageIO(out_dir=full / "out"), scorer=FakeScorer(),
            load_pose=lambda p, pr: SimpleNamespace(tag="i"), dump_pose=lambda pose, path: path.write_text(f"POSE {pose.tag}\n"))
    expected = (full / "out" / "ddg_scan_selected.csv").read_bytes()

    world.scorer.die_after = 10
    with pytest.raises(RuntimeError, match="killed"):
        world.run()
    assert not (world.out / "ddg_scan_selected.csv").exists()
    assert not manifest_path_for(world.out / "ddg_scan_selected.csv").exists()
    scored_before = len(world.scorer.mutants()) - 1      # the call that raised scored nothing
    assert scored_before == 10

    world.scorer.die_after = None
    world.scorer.calls.clear()
    world.run()
    assert (world.out / "ddg_scan_selected.csv").read_bytes() == expected
    assert len(world.scorer.mutants()) == 19 * len(SELECTED) - 10     # nothing rescored
    assert not (world.out / "ddg_scan_selected.checkpoint.csv").exists()   # state is gone once committed


def test_a_changed_protocol_invalidates_the_checkpoint(world):
    # Review Focus 5: resuming across a protocol change would mix protocols in one table
    world.scorer.die_after = 10
    with pytest.raises(RuntimeError):
        world.run(cfg=make_cfg(n_trials=2))
    rows_before = (world.out / "ddg_scan_selected.checkpoint.csv").read_text()
    assert rows_before.count("\n") == 11                 # header and ten rows

    world.scorer.die_after = None
    world.scorer.calls.clear()
    world.run(cfg=make_cfg(n_trials=5))
    assert {r["n_trials"] for r in raw_rows(world)} == {"5"}
    assert len(world.scorer.mutants()) == 19 * len(SELECTED)          # the ten were redone, not reused
    assert {c["n_trials"] for c in world.scorer.calls} == {5}


def test_a_changed_structure_invalidates_the_checkpoint(world):
    world.scorer.die_after = 10
    with pytest.raises(RuntimeError):
        world.run()
    pdb = world.out / "prepared.pdb"
    pdb.write_text(pdb.read_text().replace("1.00 10.00", "1.00 11.00", 1))     # a different structure file
    world.scorer.die_after = None
    world.scorer.calls.clear()
    world.run()
    assert len(world.scorer.mutants()) == 19 * len(SELECTED)


def test_a_missing_pose_invalidates_the_checkpoint_rather_than_resuming_past_it(world):
    world.scorer.die_after = 10
    with pytest.raises(RuntimeError):
        world.run()
    next(iter((world.out / "poses").glob("*.pdb"))).unlink()
    world.scorer.die_after = None
    world.scorer.calls.clear()
    world.run()
    assert len(world.scorer.mutants()) == 19 * len(SELECTED)


def test_force_discards_the_checkpoint(world):
    world.scorer.die_after = 10
    with pytest.raises(RuntimeError):
        world.run()
    world.scorer.die_after = None
    world.scorer.calls.clear()
    world.run(force=True)
    assert len(world.scorer.mutants()) == 19 * len(SELECTED)


def test_a_failed_scan_leaves_no_table_and_no_manifest_but_keeps_its_resume_state(world):
    world.run()                                   # a good earlier run
    world.scorer.calls.clear()
    world.scorer.die_after = 5
    with pytest.raises(RuntimeError):
        world.run(force=True)
    assert not (world.out / "ddg_scan_selected.csv").exists()          # not the old table, now describing other poses
    assert not manifest_path_for(world.out / "ddg_scan_selected.csv").exists()
    assert (world.out / "ddg_scan_selected.checkpoint.csv").exists()


# --------------------------------------------------------------------------------------------
# Poses: only under out/<regime>/poses, named by label
# --------------------------------------------------------------------------------------------

def test_poses_are_cached_by_label_and_only_under_the_output_directory(world):
    world.run()
    poses = world.out / "poses"
    assert (poses / "G6A.pdb").read_text() == "POSE 6A\n"          # the pose of the kept trial of that variant
    assert (poses / "A3C.pdb").exists() and (poses / "I8Y.pdb").exists()
    assert len(list(poses.glob("*.pdb"))) == 19 * len(SELECTED)
    assert not list(poses.glob("*.part"))
    everywhere = {p.relative_to(world.tmp) for p in world.tmp.rglob("*") if p.is_file() and ".pdb" in p.name}
    assert all(p.parts[0] == "out" for p in everywhere)


def test_the_cached_poses_are_vouched_for_so_an_edited_pose_reruns_the_stage(world):
    world.run()
    n = len(world.scorer.calls)
    assert world.run().skipped is True and len(world.scorer.calls) == n
    (world.out / "poses" / "G6A.pdb").write_text("tampered\n")
    assert world.run().skipped is False
    assert (world.out / "poses" / "G6A.pdb").read_text() == "POSE 6A\n"


def test_poses_of_a_position_whose_baseline_failed_are_still_vouched_for(world):
    # ddg_reu is NaN for every variant at 6 (no baseline) while dg_variant_reu is present, so the two
    # columns disagree exactly here. The 19 poses there are real and must be in the manifest: an edit
    # to one has to rerun the stage. (Reading ddg_reu instead of dg_variant_reu would drop all 19.)
    world.scorer.nan = {(6, "G")}
    world.run()
    assert table(world).query("residue_num == 6")["ddg_reu"].isna().all()
    assert (world.out / "poses" / "G6A.pdb").exists()
    assert "G6A.pdb" in manifest(world, "ddg_scan_selected.csv")["outputs"].__repr__()
    n = len(world.scorer.calls)
    assert world.run().skipped is True and len(world.scorer.calls) == n
    (world.out / "poses" / "G6A.pdb").write_text("tampered\n")
    assert world.run().skipped is False


def test_a_dry_run_reports_a_structure_that_disagrees_with_the_reference_instead_of_raising(world):
    # Residue 3 of the reference is A in this world; give the reference a different wild type there.
    cons = pd.read_csv(world.out / "conservation.csv")
    cons.loc[cons.residue_num == 3, "ref_aa"] = "W"
    cons.to_csv(world.out / "conservation.csv", index=False)
    r = world.run(dry_run=True)
    assert r.meta["would_run"] is False and "disagrees with the reference" in r.meta["blocked_by"]
    assert not (world.out / "ddg_scan_selected.csv").exists()
    with pytest.raises(ValueError, match="disagrees with the reference"):
        world.run()


def test_pose_files_are_gitignored():
    import subprocess

    from .conftest import ROOT

    r = subprocess.run(["git", "check-ignore", "-q", "out/pdua/poses/S40A.pdb"], cwd=ROOT)
    assert r.returncode == 0


# --------------------------------------------------------------------------------------------
# Currency, dry run, and what is refused before anything is written
# --------------------------------------------------------------------------------------------

def test_a_second_run_is_a_no_op_and_the_manifest_is_the_commit_marker(world):
    first = world.run()
    assert first.skipped is False and first.meta["n_variants"] == 19 * len(SELECTED)
    assert world.run().skipped is True
    assert not (world.out / "ddg_scan_selected.checkpoint.csv").exists()
    assert not (world.out / "ddg_scan_selected.checkpoint.json").exists()


def test_a_dry_run_writes_nothing_and_loads_nothing(world):
    r = world.run(dry_run=True)
    assert r.skipped is False and r.meta["would_run"] is True and r.outputs == []
    assert not (world.out / "poses").exists() and not world.scorer.calls and not world.loads
    assert not list(world.out.glob("ddg_scan*"))


def test_a_missing_input_is_named_and_a_dry_run_reports_it_instead_of_raising(world):
    (world.out / "conservation.csv").unlink()
    with pytest.raises(FileNotFoundError, match="03_conservation"):
        world.run()
    r = world.run(dry_run=True)
    assert r.meta["would_run"] is False and "03_conservation" in r.meta["blocked_by"]


def test_stage_04s_table_is_not_an_input_of_either_scope(world):
    (world.out / "ssm_targets.csv").unlink()
    world.run()
    world.run(scope="all")
    assert "ssm_targets.csv" not in "".join(manifest(world, "ddg_scan_selected.csv")["inputs"])


def test_a_pore_position_missing_from_the_structure_is_refused_before_anything_is_written(world):
    with pytest.raises(ValueError, match=r"\[9\]"):
        world.run(cfg=make_cfg(pore=[3, 9]))      # 9 is in the reference but not in the structure
    assert not list(world.out.glob("ddg_scan*")) and not (world.out / "poses").exists() and not world.scorer.calls


def test_an_empty_pore_leaves_the_selected_scope_nothing_to_scan(world):
    with pytest.raises(ValueError, match="pore_positions is empty"):
        world.run(cfg=make_cfg(pore=[]))


def test_a_structure_that_disagrees_with_the_reference_wild_type_is_refused(world):
    pdb = world.out / "prepared.pdb"
    # residue 3 is ALA in the reference; make it SER in every chain of the structure
    pdb.write_text("\n".join(re.sub(r"ALA ([A-F])   3", r"SER \1   3", ln) for ln in pdb.read_text().splitlines()) + "\n")
    with pytest.raises(ValueError, match="wild type"):
        world.run()
    assert not world.scorer.calls and not list(world.out.glob("ddg_scan*"))


def test_chains_that_carry_different_residues_are_refused_not_scanned_as_one_assembly(world):
    pdb = world.out / "prepared.pdb"
    pdb.write_text(pdb.read_text().replace("ALA A   3", "SER A   3"))      # chain A only
    for scope in s08.SCOPES:
        with pytest.raises(ValueError, match="not symmetric"):
            world.run(scope=scope)
    assert not world.scorer.calls


def test_a_pose_is_loaded_only_when_a_variant_is_left_to_score(world):
    world.run()
    assert len(world.loads) == 1 and world.loads[0] == world.out / "prepared.pdb"


# --------------------------------------------------------------------------------------------
# Imports
# --------------------------------------------------------------------------------------------

def test_importing_the_stage_does_not_require_pyrosetta(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrosetta", None)
    saved = dict(vars(s08))
    try:
        importlib.reload(s08)
    finally:
        vars(s08).update(saved)


# --------------------------------------------------------------------------------------------
# The real scorer, once, on one position of the in-memory ring assembly
# --------------------------------------------------------------------------------------------

from .test_rosetta_variants import CHAINS as RING_CHAINS  # noqa: E402
from .test_rosetta_variants import PROTOCOL as RING_PROTOCOL  # noqa: E402
from .test_rosetta_variants import pose  # noqa: E402,F401 - the module-scoped fixture, reused


@pytest.mark.rosetta
def test_the_real_scorer_scans_one_position_and_caches_real_poses(tmp_path, pose):  # noqa: F811
    """19 variants at residue 40 of the ring, at the four trials every rosetta test shares (a Rosetta
    session admits one protocol per process). The ring is a fixture, not PduA: only that the numbers
    are finite, signed as the formula says, and that a real pose is written, is asserted."""
    out = tmp_path / "out"
    out.mkdir()
    pose.dump_pdb(str(out / "prepared.pdb"))
    pd.DataFrame({"residue_num": [40], "ref_aa": ["S"], "ref_standard": [True]}).to_csv(out / "conservation.csv", index=False)
    base = load_config(CONFIGS / "pdua.yaml")
    cfg = dataclasses.replace(
        base, pore_positions=[40], symmetry=SymmetryCfg(equivalent_chains=list(RING_CHAINS)),
        rosetta=dataclasses.replace(base.rosetta, score_function=RING_PROTOCOL.score_function,
                                    repack_radius=RING_PROTOCOL.repack_radius, n_trials=RING_PROTOCOL.n_trials,
                                    backbone_minimization=RING_PROTOCOL.backbone_minimization,
                                    clash_fa_rep_fraction=RING_PROTOCOL.clash_fa_rep_fraction,
                                    seed=RING_PROTOCOL.seed))
    assert ScoreProtocol.from_config(cfg) == RING_PROTOCOL
    result = s08.run(cfg, StageIO(out_dir=out))
    df = pd.read_csv(out / "ddg_scan_selected.csv")
    assert len(df) == 19 and set(df["residue_num"]) == {40}
    assert df["ddg_reu"].notna().all() and df["trial_spread"].notna().all()
    assert (df["ddg_per_chain_reu"] * len(RING_CHAINS)).to_numpy() == pytest.approx(df["ddg_reu"].to_numpy())
    assert df["ddg_reu"].to_numpy() == pytest.approx((df["dg_variant_reu"] - df["dg_wt_local_reu"]).to_numpy())
    import pyrosetta

    cached = pyrosetta.pose_from_file(str(out / "poses" / "S40A.pdb"))
    assert cached.total_residue() == pose.total_residue()
    assert result.meta["n_poses"] == 19
