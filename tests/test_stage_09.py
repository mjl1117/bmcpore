"""Stage 09: the tiered docking, with the pose builder and ``dock_variant`` replaced.

The stage logic (which variants, which tiers, which sites, the promotion rule and its refusal, the
NaN-vs-0.0 rule, the checkpoint and what invalidates it, the two tables) is pure given those two
seams, so it runs by default with no PyRosetta. One ``rosetta``-marked test at the end drives the
real :func:`dock_variant` through the stage on the docking suite's own ring assembly, to show the
seams are wired to the real thing.

Nothing here dockes a real structure or a real ligand: the fake's energies are a formula, and every
test that names a number says where the number comes from.
"""
from __future__ import annotations

import csv
import dataclasses
import importlib
import itertools
import json
import math
import pathlib
import re
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from bmcpore.config import SymmetryCfg, load_config
from bmcpore.rosetta.docking import DockResult
from bmcpore.scan import assign_tiers
from bmcpore.stages import STAGES, StageIO, manifest_path_for
from bmcpore.stages import s08_ddg_scan as s08
from bmcpore.stages import s09_dock_ligands as s09

from .conftest import CONFIGS

# --------------------------------------------------------------------------------------------
# A small world
# --------------------------------------------------------------------------------------------

PORE = [3, 6]            # cfg.pore_positions, so the primary tier's positions
SCREEN = 55              # in stage 08's table but not the pore, so `selected_minus_pore` holds it
LIGANDS = ["12PD", "PRA", "PRP"]
SCREEN_DEPTH = 25        # the shipped screen tier's n_trajectories
PRIMARY_DEPTH = 100      # the shipped primary tier's n_trajectories

#: (residue_num, ref_aa, mut_aa, clash_dominated, scored) rows of the fake stage-08 table.
DDG_ROWS = [
    (3, "S", "A", False, True),
    (3, "S", "C", True, True),     # clash-dominated: reported by stage 08, never docked here
    (3, "S", "D", False, False),   # stage 08 could not score it, so it has no pose to dock
    (6, "G", "A", False, True),
    (6, "G", "W", False, True),
    (SCREEN, "K", "A", False, True),
    (SCREEN, "K", "E", False, True),
]
DOCKABLE = [(p, r, m) for p, r, m, clash, scored in DDG_ROWS if not clash and scored]

_LABEL = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def _position_of(label: str) -> int:
    """The position a cached pose's label names; the prepared assembly is the wild type, position 0."""
    m = _LABEL.match(label)
    return int(m.group(2)) if m else s09.WILDTYPE_POSITION


class FakeDock:
    """Stands in for ``dock_variant``; records every call. Energies are a formula.

    ``interface_dg`` is ``-10.0 - 0.1 * (ligand index) - effect(position)``, so every ligand differs
    (the contrasts are non-zero and distinct) and the wild type, at position 0, has effect 0. The
    per-trajectory energies step by 0.1, so a run of ``n`` trajectories has a spread of
    ``0.1 * (n - 1)`` -- 2.4 at the screen's 25 -- and the kept (lowest) one is the formula's value.
    """

    def __init__(self):
        self.calls = []
        self.effect = {}             # position -> effect, default 0.01 * position
        self.identical = False       # every trajectory equal, so the spread is exactly 0.0
        self.step = {}                # (position, mut_aa) -> per-trajectory step, default 0.1
        self.n_failed = 0            # leading trajectories that produced no number
        self.all_failed = set()      # (position, mut_aa, ligand) with no usable trajectory at all
        self.zero = set()            # (position, mut_aa, ligand) whose energy is a measured 0.0
        self.no_interface = set()    # (position, mut_aa, ligand) with real contacts and no energy
        self.left = set()            # (position, mut_aa, ligand) placed but touching nothing
        self.die_after = None

    def __call__(self, pose, ligand_resnum, docking_cfg, protocol, n_trajectories, mode):
        label, ligand = pose.label, pose.ligand
        position = _position_of(label)
        self.calls.append({"label": label, "ligand": ligand, "mode": mode,
                           "n_trajectories": n_trajectories, "resnum": ligand_resnum})
        if self.die_after is not None and len(self.calls) > self.die_after:
            raise RuntimeError("killed")
        mut = label[-1] if _LABEL.match(label) else ""
        if (position, mut, ligand) in self.all_failed:
            return DockResult(math.nan, math.nan, math.nan, None, math.nan, None,
                              (math.nan,) * n_trajectories)
        if (position, mut, ligand) in self.zero:
            return DockResult(0.0, 0.0, 0.0, True, 0.0, 0, (0.0,) * n_trajectories)
        if (position, mut, ligand) in self.left:
            # A pose measured 17 A off the axis touching nothing: the placement is the result and the
            # energy is NaN. What unconstrained mode gave on the real hexamer.
            nan = float("nan")
            return DockResult(nan, 11.3, 17.462, False, 0.4, 0, (nan,) * n_trajectories)
        if (position, mut, ligand) in self.no_interface:
            # A pose whose placement is measured but whose analyzer found no interface: NaN energy
            # beside a positive geometric contact count. The real hexamer's funnel row.
            nan = float("nan")
            return DockResult(nan, 3.2, 2.0, True, 0.4, 6, (nan,) * n_trajectories)
        effect = self.effect.get(position, 0.01 * position)
        dg = -10.0 - 0.1 * LIGANDS.index(ligand) - effect
        step = self.step.get((position, mut), 0.1)
        trials = (dg,) * n_trajectories if self.identical else tuple(
            dg + step * k for k in range(n_trajectories))
        trials = (math.nan,) * self.n_failed + trials[self.n_failed:]
        return DockResult(dg, 4.0 + 0.01 * position, 2.0, True, 0.5, 6, trials)


class Geometry:
    """Stands in for the real ``pore_diameter`` measurement; records every pose it was handed.

    ``6.0 + 0.01 * position`` so every variant of a position shares one aperture and the positions
    differ, which is what the sidecar's one-row-per-variant shape has to survive.
    """

    def __init__(self):
        self.calls = []
        self.value = {}          # position -> aperture, overriding the formula

    def __call__(self, pose, ligand_resnum, cfg):
        position = _position_of(pose.label)
        self.calls.append((pose.label, pose.ligand))
        return self.value.get(position, 6.0 + 0.01 * position)


def make_cfg(mode="pore", promote=True, pore=PORE):
    base = load_config(CONFIGS / "pdua.yaml")
    return dataclasses.replace(
        base, pore_positions=list(pore), symmetry=SymmetryCfg(equivalent_chains=list("ABCDEF")),
        docking=dataclasses.replace(base.docking, mode=mode, promote=promote))


def build_inputs(out, rows=DDG_ROWS, scope="selected", targets=(77,)):
    out.mkdir(parents=True, exist_ok=True)
    (out / "prepared.pdb").write_text("REMARK a stand-in for the prepared assembly\n", encoding="utf-8")
    table = []
    for pos, ref, mut, clash, scored in rows:
        table.append({c: "" for c in s08.COLUMNS} | {
            "residue_num": pos, "ref_aa": ref, "mut_aa": mut, "scope": scope,
            "clash_dominated": str(clash), "n_trials": 20,
            "dg_variant_reu": repr(-100.0 + pos) if scored else "",
            "ddg_reu": repr(0.5 * pos) if scored else "",
        })
    with open(out / s08.output_for(scope), "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=s08.COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    (out / s08.POSE_DIR).mkdir(exist_ok=True)
    for pos, ref, mut, clash, scored in rows:
        if scored:
            (out / s08.POSE_DIR / f"{s08.pose_label(ref, pos, mut)}.pdb").write_text(
                f"REMARK pose {ref}{pos}{mut}\n", encoding="utf-8")
    (out / "ligands").mkdir(exist_ok=True)
    for name in LIGANDS:
        (out / "ligands" / f"{name}.params").write_text(f"NAME {name}\n", encoding="utf-8")
    # Stage 04's own output: present, and deliberately naming a position with no ddG row at all.
    pd.DataFrame({"residue_num": list(targets)}).to_csv(out / "ssm_targets.csv", index=False)


@pytest.fixture
def world(tmp_path):
    out = tmp_path / "out"
    build_inputs(out)
    dock = FakeDock()
    loads = []

    def load_pose(pose_path, params_path, protocol, cfg):
        loads.append((pose_path, params_path))
        return SimpleNamespace(label=pose_path.stem, ligand=params_path.stem), 7

    geometry = Geometry()

    def run(cfg=None, scope="selected", **kw):
        io_kw = {k: kw.pop(k) for k in ("force", "dry_run") if k in kw}
        return s09.run(cfg or make_cfg(), StageIO(out_dir=out, **io_kw), scope=scope, dock=dock,
                       load_pose=load_pose, measure_geometry=geometry, **kw)

    return SimpleNamespace(out=out, tmp=tmp_path, dock=dock, loads=loads, run=run, geometry=geometry)


def table(w):
    return pd.read_csv(w.out / s09.OUTPUT)


def selectivity(w):
    return pd.read_csv(w.out / s09.SELECTIVITY_OUTPUT)


def geometry(w):
    return pd.read_csv(w.out / s09.GEOMETRY_OUTPUT)


def raw(w, name=s09.OUTPUT):
    with open(w.out / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------------------------
# Where the plan comes from
# --------------------------------------------------------------------------------------------

def test_clash_dominated_variants_from_stage_08_are_not_docked(world):
    world.run()
    df = table(world)
    clashed = pd.DataFrame([{"residue_num": p, "mut_aa": m}
                            for p, _, m, clash, _ in DDG_ROWS if clash])
    assert not clashed.empty                                  # the fixture really has one
    assert df.merge(clashed, on=["residue_num", "mut_aa"]).empty
    # and the fake was never asked to dock it, so the absence is not just a filtered table
    assert not any(c["label"] == "S3C" for c in world.dock.calls)


def test_a_variant_skipped_for_clash_is_absent_not_zero(world):
    world.run()
    df = table(world)
    assert df.query("residue_num == 3 and mut_aa == 'C'").empty      # clash-dominated
    assert df.query("residue_num == 3 and mut_aa == 'D'").empty      # stage 08 could not score it
    # Not a zero row anywhere: every row that exists carries a docked energy.
    assert df["interface_dg"].notna().all()
    meta = world.run(force=True).meta
    assert meta["n_clash_dominated_absent"] == 1 and meta["n_unscored_absent"] == 1


def test_selected_is_derived_from_the_stage_08_table_and_not_from_stage_04(world):
    """Stage 04's selection (position 77) has no ddG row, so it must not reach the screen tier.

    Independently constructed expectation: the positions below are read off ``DDG_ROWS``, which is
    the fixture's stage-08 table, not off anything the stage computed.
    """
    result = world.run()
    assert result.meta["selected"] == sorted({p for p, *_ in DDG_ROWS})
    assert 77 not in set(table(world)["residue_num"])
    assert not any(_position_of(c["label"]) == 77 for c in world.dock.calls)
    # and the screen tier is exactly the ddG positions that are not the pore
    assert result.meta["tiers"]["screen"]["n_positions"] == 1
    assert result.meta["tiers"]["screen"]["role"] == "screen"
    assert set(table(world).query("tier == 'screen'")["residue_num"]) == {SCREEN}


def test_stage_09_refuses_to_run_before_stage_08(world):
    (world.out / s08.output_for("selected")).unlink()
    with pytest.raises(FileNotFoundError, match="ddg_scan_selected.csv is missing"):
        world.run()
    assert not (world.out / s09.OUTPUT).exists() and not world.dock.calls


def test_the_scope_asked_for_is_the_scope_read(world):
    """A scope whose table is absent is refused by name, rather than falling back to the other one."""
    with pytest.raises(FileNotFoundError, match="ddg_scan_all.csv is missing"):
        world.run(scope="all")
    assert not world.dock.calls


def test_an_empty_screen_tier_is_expected_not_an_error(tmp_path):
    """The shipped case: stage 08's `selected` scope is the pore alone, so `selected_minus_pore` is empty."""
    out = tmp_path / "out"
    build_inputs(out, rows=[r for r in DDG_ROWS if r[0] != SCREEN])
    dock = FakeDock()
    result = s09.run(make_cfg(), StageIO(out_dir=out), dock=dock,
                     load_pose=lambda p, q, pr, c: (SimpleNamespace(label=p.stem, ligand=q.stem), 7),
                     measure_geometry=Geometry())
    assert result.meta["tiers"]["screen"]["n_positions"] == 0
    assert result.meta["promotion"] == {}
    df = pd.read_csv(out / s09.OUTPUT)
    assert set(df["tier"]) == {"primary"} and len(df) == 3 * 3     # three variants, three ligands


# --------------------------------------------------------------------------------------------
# Tiers, depth and sites
# --------------------------------------------------------------------------------------------

def test_the_screen_tier_docks_one_ligand_and_the_primary_tier_docks_three(world):
    world.run()
    df = table(world)
    assert set(df.query("tier == 'screen'")["ligand"]) == {"12PD"}
    assert set(df.query("tier == 'primary'")["ligand"]) == {"12PD", "PRA", "PRP"}
    # the depths too, read off the calls rather than off the table's usable-trajectory count
    depths = {(c["label"], c["n_trajectories"]) for c in world.dock.calls}
    assert ("K55A", SCREEN_DEPTH) in depths and ("S3A", PRIMARY_DEPTH) in depths


def test_the_site_column_and_the_mode_handed_to_the_dock_come_from_docking_mode(world):
    """``docking.mode`` had no consumer before this stage; switching it must change what is docked."""
    world.run(cfg=make_cfg(mode="funnel"))
    assert set(table(world)["site"]) == {"funnel"}
    assert {c["mode"] for c in world.dock.calls} == {"funnel"}
    world.dock.calls.clear()
    world.run(cfg=make_cfg(mode="unconstrained"), force=True)
    assert set(table(world)["site"]) == {"unconstrained"}
    assert {c["mode"] for c in world.dock.calls} == {"unconstrained"}


def test_a_ligand_a_tier_names_must_be_a_configured_ligand(world):
    base = make_cfg()
    tiers = dict(base.docking.tiers)
    tiers["screen"] = dataclasses.replace(tiers["screen"], ligands=["ETOH"])
    cfg = dataclasses.replace(base, docking=dataclasses.replace(base.docking, tiers=tiers))
    with pytest.raises(ValueError, match="ETOH"):
        world.run(cfg=cfg)


# --------------------------------------------------------------------------------------------
# Promotion
# --------------------------------------------------------------------------------------------

def test_a_screened_position_inside_its_own_spread_is_not_promoted(world):
    """The fixture's default effect at 55 is 0.55 against a measured screen spread of 2.4."""
    result = world.run()
    assert result.meta["promotion"][s09.promotion_key(SCREEN, "pore")]["trial_spread"] == pytest.approx(0.1 * (SCREEN_DEPTH - 1))
    assert result.meta["promotion"][s09.promotion_key(SCREEN, "pore")]["promoted"] is False
    assert not table(world)["promoted"].any()
    assert table(world).query("residue_num == @SCREEN")["n_trajectories"].max() == SCREEN_DEPTH


def test_a_promoted_position_is_redocked_at_primary_depth_with_all_ligands(world):
    world.dock.effect[SCREEN] = 50.0          # 50 against the same measured spread of 2.4
    result = world.run()
    assert result.meta["promotion"][s09.promotion_key(SCREEN, "pore")]["promoted"] is True
    df = table(world)
    promoted = df[df["promoted"].astype(bool)]
    assert set(promoted["residue_num"]) == {SCREEN}
    assert set(promoted["ligand"]) == {"12PD", "PRA", "PRP"}
    assert (promoted["n_trajectories"] == PRIMARY_DEPTH).all()
    # the depth is the primary tier's, read off the call and not off the row
    redock = [c for c in world.dock.calls if c["label"] == "K55E" and c["ligand"] == "PRP"]
    assert [c["n_trajectories"] for c in redock] == [PRIMARY_DEPTH]
    # the screen rows that earned it stay, at their own depth
    assert (df.query("tier == 'screen'")["n_trajectories"] == SCREEN_DEPTH).all()


def test_promotion_is_refused_on_a_degenerate_spread_and_the_override_names_what_it_permits(world):
    """A spread of exactly 0.0 means the search did not explore, so the effect is measured against nothing.

    The effect here is 50.0, far outside anything the screen could have resolved, so this is not two
    zeros being compared: with a real spread the same numbers promote (the test above), and the only
    thing that changes between the two halves below is the override.
    """
    world.dock.effect[SCREEN] = 50.0
    world.dock.identical = True
    refused = world.run().meta["promotion"][s09.promotion_key(SCREEN, "pore")]
    assert refused["trial_spread"] == 0.0 and refused["spread_is_degenerate"] is True
    assert refused["would_promote"] is True and refused["refused_for_degenerate_spread"] is True
    assert refused["promoted"] is False
    assert not table(world)["promoted"].any()

    allowed = world.run(force=True, allow_promotion_on_degenerate_spread=True)
    decision = allowed.meta["promotion"][s09.promotion_key(SCREEN, "pore")]
    assert decision["refused_for_degenerate_spread"] is False and decision["promoted"] is True
    assert set(table(world)[table(world)["promoted"].astype(bool)]["ligand"]) == set(LIGANDS)


def test_promote_off_in_the_config_promotes_nothing_however_large_the_effect(world):
    """``docking.promote`` had no consumer before this stage; turning it off must change the outcome."""
    world.dock.effect[SCREEN] = 50.0
    result = world.run(cfg=make_cfg(promote=False))
    assert result.meta["promotion"] == {}
    assert not table(world)["promoted"].any()
    assert PRIMARY_DEPTH not in set(table(world).query("residue_num == @SCREEN")["n_trajectories"])
    # and no wild-type baseline was docked, because nothing had to be compared against one
    assert not any(c["label"] == "prepared" for c in world.dock.calls)


def test_the_wild_type_baseline_is_docked_at_the_screens_depth_and_is_not_a_row(world):
    """Comparing a 25-trajectory variant against a 100-trajectory wild type would compare two depths."""
    world.run()
    wt = [c for c in world.dock.calls if c["label"] == "prepared"]
    assert [c["n_trajectories"] for c in wt] == [SCREEN_DEPTH]
    assert [c["ligand"] for c in wt] == ["12PD"]
    assert s09.WILDTYPE_POSITION not in set(table(world)["residue_num"])
    assert world.run().skipped is True        # and the baseline is not re-docked on a fresh run


def test_a_screen_with_one_trajectory_has_no_spread_and_so_cannot_promote(world):
    """One trajectory cannot measure convergence, so the floor is NaN and no effect clears it."""
    base = make_cfg()
    tiers = dict(base.docking.tiers)
    tiers["screen"] = dataclasses.replace(tiers["screen"], n_trajectories=1)
    cfg = dataclasses.replace(base, docking=dataclasses.replace(base.docking, tiers=tiers))
    world.dock.effect[SCREEN] = 50.0
    decision = world.run(cfg=cfg).meta["promotion"][s09.promotion_key(SCREEN, "pore")]
    assert decision["trial_spread"] is None            # NaN: no data, not a measured 0.0
    assert decision["promoted"] is False and decision["refused_for_degenerate_spread"] is False


def test_a_positions_noise_floor_is_its_worst_converging_variant_not_its_best(world):
    """Two variants at 55, one converging ten times better than the other, one shared effect.

    Independently worked: the screen runs 25 trajectories, so the per-variant spread is 24 steps --
    2.4 for the variant stepping by 0.1 and 0.24 for the one stepping by 0.01. The effect is 1.0,
    which sits between them. Reading the floor off the better-converging variant would promote on
    sampling the position has already been shown not to have.
    """
    world.dock.effect[SCREEN] = 1.0
    world.dock.step[(SCREEN, "E")] = 0.01
    decision = world.run().meta["promotion"][s09.promotion_key(SCREEN, "pore")]
    assert decision["trial_spread"] == pytest.approx(2.4)
    assert decision["promoted"] is False
    assert not table(world)["promoted"].any()


def test_position_spread_is_the_largest_measured_per_variant_spread(world):
    assert s09.position_spread([1.0, 4.0, 2.0]) == 4.0
    assert s09.position_spread([math.nan, 3.0]) == 3.0
    assert math.isnan(s09.position_spread([math.nan, math.nan]))
    assert math.isnan(s09.position_spread([]))
    assert s09.position_spread([0.0, 0.0]) == 0.0       # a measured zero, which is the degenerate case


# --------------------------------------------------------------------------------------------
# NaN is no data; 0.0 is a measured zero
# --------------------------------------------------------------------------------------------

def test_no_usable_trajectory_leaves_contacts_and_the_face_empty_rather_than_zero_or_false(world):
    world.dock.all_failed = {(6, "A", "PRA")}
    world.run()
    row = next(r for r in raw(world)
               if (int(r["residue_num"]), r["mut_aa"], r["ligand"]) == (6, "A", "PRA"))
    assert row["contacts"] == "" and row["on_concave_face"] == ""
    assert row["interface_dg"] == "" and row["min_distance_to_pore"] == ""
    # and the distinction survives the read back: NaN, not 0 and not False
    df = table(world)
    cell = df.query("residue_num == 6 and mut_aa == 'A' and ligand == 'PRA'").iloc[0]
    assert pd.isna(cell["contacts"]) and pd.isna(cell["on_concave_face"])


def test_a_config_with_no_tier_to_dock_is_refused_rather_than_writing_an_empty_table(world):
    """Empty output would be the project's central claim stated by accident.

    A `docking.csv` with no rows reads as "nothing passes the pore". Before this refusal the stage
    got as far as the reference aperture and died on an IndexError, having no ligand to load the
    prepared assembly with.
    """
    base = make_cfg()
    cfg = dataclasses.replace(base, docking=dataclasses.replace(base.docking, tiers={}))
    with pytest.raises(ValueError, match="configures no ligand to dock"):
        world.run(cfg=cfg, force=True)
    assert not (world.out / s09.OUTPUT).exists()


def test_the_plans_resolved_site_and_tier_sites_agree_for_every_tier(world):
    """Two resolutions of the same question, and a divergence would be silent.

    `assign_tiers` resolves each tier's site onto its `TierPlan`; `tier_sites` resolves it again for
    a caller holding only a config. `_jobs` writes the plan's into the row while the promotion loop
    keys its decision on `tier_sites`', so if they ever disagreed the row would be written at one
    site and the decision filed under another -- `promotion_key(position, site)` would never be
    looked up, and the position's promotion would vanish from meta without an error. Checked across
    every combination of `docking.mode` and a tier that overrides it.
    """
    for mode in ("pore", "funnel", "unconstrained"):
        for override in (None, "pore", "funnel", "unconstrained"):
            base = make_cfg(mode=mode)
            tiers = dict(base.docking.tiers)
            tiers["screen"] = dataclasses.replace(tiers["screen"], site=override)
            cfg = dataclasses.replace(
                base, docking=dataclasses.replace(base.docking, tiers=tiers))
            plans = assign_tiers(cfg.docking, PORE, sorted({r[0] for r in DDG_ROWS}))
            for name, plan in plans.items():
                assert [plan.site] == s09.tier_sites(cfg, name), (mode, override, name)
            # and the override is what actually took effect, so the loop is not comparing two
            # copies of `mode` four times over
            assert plans["screen"].site == (override or mode)


def test_an_empty_contacts_and_not_an_empty_energy_is_what_marks_a_row_as_having_no_pose(world):
    """Since round 4 the energy cannot tell the two apart, so `contacts` has to.

    A row that produced no pose and a row whose pose touched nothing both carry an empty
    `interface_dg`. What separates them is `contacts`: empty for the first, a measured 0 for the
    second, along with a measured placement. Read through the stage's own writer, not asserted of a
    hand-built `DockResult`.
    """
    world.dock.all_failed = {(6, "A", "PRA")}      # no pose at all
    world.dock.left = {(6, "A", "PRP")}            # a pose, 17 A out, touching nothing
    world.run()
    rows = {r["ligand"]: r for r in raw(world)
            if (int(r["residue_num"]), r["mut_aa"]) == (6, "A")}

    assert rows["PRA"]["interface_dg"] == "" == rows["PRP"]["interface_dg"]   # same energy signal
    assert rows["PRA"]["contacts"] == ""                                      # no pose
    assert rows["PRP"]["contacts"] == "0"                                     # a pose, touching 0
    # and the placement is described for the second and not the first
    assert rows["PRA"]["distance_from_axis"] == ""
    assert float(rows["PRP"]["distance_from_axis"]) == pytest.approx(17.462)
    assert rows["PRA"]["on_concave_face"] == "" and rows["PRP"]["on_concave_face"] == "False"


def test_a_measured_zero_is_written_as_a_zero_and_not_as_no_data(world):
    world.dock.zero = {(6, "W", "PRP")}
    world.run()
    row = next(r for r in raw(world)
               if (int(r["residue_num"]), r["mut_aa"], r["ligand"]) == (6, "W", "PRP"))
    assert row["interface_dg"] == "0.0" and row["min_distance_to_pore"] == "0.0"
    assert row["contacts"] == "0" and row["on_concave_face"] == "True"


def test_n_trajectories_is_the_count_that_produced_a_number(world):
    world.dock.n_failed = 4
    world.run()
    assert set(table(world).query("tier == 'screen'")["n_trajectories"]) == {SCREEN_DEPTH - 4}
    assert set(table(world).query("tier == 'primary'")["n_trajectories"]) == {PRIMARY_DEPTH - 4}


# --------------------------------------------------------------------------------------------
# The selectivity contrasts
# --------------------------------------------------------------------------------------------

def test_the_contrasts_are_the_within_site_differences(world):
    world.run()
    sel = selectivity(world)
    row = sel.query("residue_num == 3 and mut_aa == 'A' and tier == 'primary'").iloc[0]
    # Independent oracle, worked by hand from the fake's formula: the ligands differ only by
    # -0.1 * their index, so 12PD - PRA is +0.1 and 12PD - PRP is +0.2, at every position.
    assert row["d_12pd_minus_pra"] == pytest.approx(0.1)
    assert row["d_12pd_minus_prp"] == pytest.approx(0.2)


def test_selectivity_contrasts_are_absent_where_a_ligand_was_not_docked(world):
    world.run()
    sel = selectivity(world)
    screened = sel.query("tier == 'screen' and not promoted")
    assert not screened.empty
    assert screened["d_12pd_minus_pra"].isna().all()
    assert screened["d_12pd_minus_prp"].isna().all()


def test_a_contrast_is_never_taken_across_two_sites():
    """Pure: two sites' rows for one variant give two contrasts, each inside its own site.

    The funnel may bind what the pore refuses, so a contrast mixing the two would hide the result
    the hypothesis predicts.
    """
    def row(site, ligand, dg):
        return {"residue_num": 3, "ref_aa": "S", "mut_aa": "A", "site": site, "tier": "primary",
                "promoted": "False", "ligand": ligand, "interface_dg": repr(dg)}

    rows = [row("pore", "12PD", -5.0), row("pore", "PRA", -1.0), row("pore", "PRP", -2.0),
            row("funnel", "12PD", -50.0), row("funnel", "PRA", -10.0), row("funnel", "PRP", -20.0)]
    out = {r["site"]: r for r in s09.selectivity_rows(rows)}
    assert set(out) == {"pore", "funnel"}
    assert float(out["pore"]["d_12pd_minus_pra"]) == pytest.approx(-4.0)
    assert float(out["funnel"]["d_12pd_minus_pra"]) == pytest.approx(-40.0)
    # -49.0 would be 12PD at the funnel minus PRA at the pore: the mistake this test exists for.
    assert float(out["funnel"]["d_12pd_minus_pra"]) != pytest.approx(-49.0)


def test_a_contrast_is_empty_when_the_ligand_it_needs_produced_no_number():
    rows = [{"residue_num": 3, "ref_aa": "S", "mut_aa": "A", "site": "pore", "tier": "primary",
             "promoted": "False", "ligand": lig, "interface_dg": dg}
            for lig, dg in (("12PD", "-5.0"), ("PRA", ""), ("PRP", "-2.0"))]
    (out,) = s09.selectivity_rows(rows)
    assert out["d_12pd_minus_pra"] == ""                 # no data, not 0.0
    assert float(out["d_12pd_minus_prp"]) == pytest.approx(-3.0)


# --------------------------------------------------------------------------------------------
# The pore aperture sidecar
# --------------------------------------------------------------------------------------------

def test_the_aperture_is_one_row_per_variant_and_not_a_repeated_column(world):
    world.run()
    geom = geometry(world)
    assert list(geom.columns) == s09.GEOMETRY_COLUMNS
    assert "pore_diameter" not in s09.COLUMNS          # not a column on the main table
    # Independently counted: the wild-type reference first, then one row per DOCKABLE variant,
    # however many ligands or sites each has.
    assert len(geom) == 1 + len(DOCKABLE)
    assert list(zip(geom["residue_num"], geom["mut_aa"].fillna(""))) == [
        (s09.WILDTYPE_POSITION, s09.WILDTYPE_MUT), *((p, m) for p, _, m in DOCKABLE)]
    assert not geom.duplicated(subset=["residue_num", "mut_aa"]).any()


def test_the_aperture_is_measured_once_per_variant_not_once_per_row(world):
    world.run()
    # Nine primary rows come from three variants, so nine measurements would mean the aperture was
    # being re-read per ligand -- which is how a repeated column drifts out of step with itself.
    variants = [c for c in world.geometry.calls if _LABEL.match(c[0])]
    assert len(variants) == len(DOCKABLE)
    assert len(table(world)) > len(variants)
    assert {label for label, _ in variants} == {s08.pose_label(r, p, m) for p, r, m in DOCKABLE}
    # the one extra measurement is the wild-type assembly the screen is compared against
    assert [c[0] for c in world.geometry.calls if not _LABEL.match(c[0])] == ["prepared"]


def test_the_aperture_values_are_the_measurements_taken(world):
    world.run()
    geom = geometry(world).set_index(["residue_num", "mut_aa"])
    # Independent oracle: the fake's own formula, 6.0 + 0.01 * position, written out here.
    assert geom.loc[(3, "A"), "pore_diameter"] == pytest.approx(6.03)
    assert geom.loc[(SCREEN, "E"), "pore_diameter"] == pytest.approx(6.55)


def test_a_closed_pore_is_a_measured_zero_and_an_unmeasurable_one_is_empty(world):
    world.geometry.value[3] = 0.0            # a lining atom on the axis: a real closed pore
    world.geometry.value[6] = math.nan       # no lining resolved: no data
    world.run()
    rows = {(int(r["residue_num"]), r["mut_aa"]): r
            for r in raw(world, s09.GEOMETRY_OUTPUT)}
    assert rows[(3, "A")]["pore_diameter"] == "0.0"
    assert rows[(6, "A")]["pore_diameter"] == ""
    geom = geometry(world).set_index(["residue_num", "mut_aa"])
    assert geom.loc[(3, "A"), "pore_diameter"] == 0.0
    assert pd.isna(geom.loc[(6, "A"), "pore_diameter"])


def test_a_variant_whose_rows_disagree_about_the_aperture_is_refused():
    """Pure: two apertures under one variant's name means two structures, not a number to choose."""
    def row(ligand, diameter):
        return {"residue_num": 3, "ref_aa": "S", "mut_aa": "A", "ligand": ligand,
                "pore_diameter": diameter}

    assert len(s09.geometry_rows([row("12PD", "6.03"), row("PRA", "6.03")])) == 1
    with pytest.raises(RuntimeError, match="two\\s+different pore diameters"):
        s09.geometry_rows([row("12PD", "6.03"), row("PRA", "7.00")])


def test_two_reference_residues_under_one_variant_are_refused_as_well():
    """`ref_aa` is carried, not keyed on, so a disagreement has to be caught rather than split.

    The table is keyed on (residue_num, mut_aa) -- the pair `run`'s measurement cache uses. Keying on
    `ref_aa` too would answer a structure that disagreed with itself by emitting two rows for one
    variant, which is the inconsistency a single table exists to make impossible.
    """
    def row(ref):
        return {"residue_num": 3, "ref_aa": ref, "mut_aa": "A", "ligand": "12PD",
                "pore_diameter": "6.03"}

    with pytest.raises(RuntimeError, match="reference residues"):
        s09.geometry_rows([row("S"), row("T")])


def test_the_wild_type_reference_aperture_is_in_the_table_whether_or_not_promotion_ran(world):
    """A table of variant apertures cannot say which substitutions open the pore without it.

    Present in both cases, and reached by two different routes: with promotion on, the wild type was
    docked anyway and the measurement is already cached; with promotion off, nothing needed it and the
    stage loads the prepared assembly to measure it.
    """
    assert world.run().meta["wild_type_pore_diameter"] == pytest.approx(6.0)
    reference = geometry(world).iloc[0]
    assert reference["residue_num"] == s09.WILDTYPE_POSITION
    assert reference["pore_diameter"] == pytest.approx(6.0)
    assert pd.isna(reference["mut_aa"]) and pd.isna(reference["ref_aa"])
    # promotion on: the wild type was docked, so no extra pose load was needed for the measurement
    assert [c[0] for c in world.geometry.calls].count("prepared") == 1

    world.geometry.calls.clear()
    world.dock.calls.clear()
    off = world.run(cfg=make_cfg(promote=False), force=True)
    assert off.meta["wild_type_pore_diameter"] == pytest.approx(6.0)
    assert geometry(world).iloc[0]["pore_diameter"] == pytest.approx(6.0)
    # promotion off: nothing docked the wild type, so the stage measured it on its own
    assert not any(c["label"] == "prepared" for c in world.dock.calls)
    assert [c[0] for c in world.geometry.calls].count("prepared") == 1


def test_an_unmeasurable_wild_type_aperture_is_reported_as_no_data_not_dropped(world):
    """NaN means "no data" and this project represents it rather than omitting it.

    The field used to vanish from `meta` when the aperture came back NaN, which left a consumer
    unable to tell "not measured" from an older version of the stage that never wrote the key. The
    key is now always present and carries `None`, the same convention `_promotion_decision` uses for
    a NaN spread; `None` and not the NaN itself because `meta` is written to JSON, which has no NaN.

    Asserted against the measured case above, not alone: a stage that reported `None` always would
    satisfy this test and fail that one.
    """
    world.geometry.value[s09.WILDTYPE_POSITION] = float("nan")
    meta = world.run().meta
    assert "wild_type_pore_diameter" in meta
    assert meta["wild_type_pore_diameter"] is None
    # the rest of the run is unaffected: one unmeasurable field, not a failed stage
    assert meta["n_rows"] > 0 and meta["would_run"]
    # and the geometry table carries the reference row with an empty cell, not a 0.0
    reference = geometry(world).iloc[0]
    assert reference["residue_num"] == s09.WILDTYPE_POSITION and pd.isna(reference["pore_diameter"])


def test_nothing_measurable_at_all_is_a_fault_rather_than_a_table_of_empty_fields(world):
    """One NaN aperture is a variant with no data; every aperture NaN is the lining never resolved.

    Formally the all-empty table satisfies the NaN rule, which is exactly why it has to be refused
    here: it is the rule applied at the wrong altitude, and the output would be correct and useless.
    The realistic cause is a config naming pore residues the pose does not contain.
    """
    world.geometry.value.update({0: math.nan, 3: math.nan, 6: math.nan, SCREEN: math.nan})
    with pytest.raises(RuntimeError, match="not one of the .* rows"):
        world.run()
    assert not (world.out / s09.GEOMETRY_OUTPUT).exists()

    # One measurable aperture is enough: the others are legitimately "no data". `force` because the
    # failed run left a checkpoint holding the NaN measurements, and a resume does not re-measure.
    world.geometry.value[3] = 6.03
    world.run(force=True)
    geom = geometry(world)
    assert geom["pore_diameter"].notna().sum() == 1
    assert geom["pore_diameter"].isna().sum() == len(geom) - 1


def test_the_guard_is_pure_and_lets_a_single_measurement_through():
    rows = [{"pore_diameter": ""}, {"pore_diameter": "6.03"}]
    s09.check_apertures(rows)                      # one measurement is a table, not a fault
    s09.check_apertures([])                        # nothing docked is not a fault either
    with pytest.raises(RuntimeError, match="never resolved"):
        s09.check_apertures([{"pore_diameter": ""}, {"pore_diameter": ""}])
    with pytest.raises(RuntimeError, match="never resolved"):
        s09.check_apertures([{"pore_diameter": ""}])
    # a measured 0.0 is a measurement: a pore closed to the axis, not a missing one
    s09.check_apertures([{"pore_diameter": "0.0"}])


# --------------------------------------------------------------------------------------------
# Contacts without an interface: the two measures disagreeing
# --------------------------------------------------------------------------------------------

def test_contacts_with_no_interface_energy_at_all_are_counted_and_warned_about(world, caplog):
    """`interface_dg` now returns NaN when the analyzer finds no interface, so the column is empty.

    Measured on wild-type 3NGK: funnel mode gave contacts = 2 and no interface (author's run, 2
    trajectories). The fake reproduces the shape: a row with real contacts and no energy.
    """
    world.dock.left = {(6, "W", "PRP")}          # contacts 0, no energy -- the ligand left
    world.dock.no_interface = {(6, "A", "PRA")}  # contacts 6, no energy -- the measures disagree
    with caplog.at_level("WARNING"):
        result = world.run()
    assert result.meta["n_contacts_without_interface"] == 1
    assert "no interface energy at all" in caplog.text and "grazing" in caplog.text
    assert "G6A" in caplog.text.replace(" ", "")

    # Distinguishable from the table alone, which is the documented reading rule.
    df = table(world)
    disagreeing = df[(df["contacts"] > 0) & df["interface_dg"].isna()]
    assert list(zip(disagreeing["residue_num"], disagreeing["mut_aa"], disagreeing["ligand"])) == [
        (6, "A", "PRA")]
    # and the row the ligand left is NOT counted: zero contacts is the first state, not the third
    assert not df[(df["contacts"] == 0) & df["interface_dg"].isna()].empty


def test_a_wild_type_that_scored_no_interface_refuses_promotion_and_says_so(world):
    """The third consumer. Promotion compares a variant to the wild type; with no baseline there is
    no comparison, so the position must not promote on an effect measured against nothing.

    The old 0.0 sentinel let it: the effect was computed against a wild type that was never scored,
    and the position promoted on the variant's own energy. The evidence stays in meta so this does
    not look like promotion simply being switched off.
    """
    world.dock.no_interface = {(s09.WILDTYPE_POSITION, s09.WILDTYPE_MUT, "12PD")}
    world.dock.effect = {SCREEN: 5.0}          # an effect that would promote against a real baseline
    result = world.run()
    decision = result.meta["promotion"][s09.promotion_key(SCREEN, "pore")]
    assert decision["promoted"] is False and decision["would_promote"] is False
    assert decision["wild_type_interface_dg"]["12PD"] is None
    assert result.meta["n_promoted_rows"] == 0


def test_a_contrast_built_on_a_row_with_no_interface_is_empty_rather_than_fabricated(world):
    """The defect the source fix closes: the old 0.0 sentinel made this contrast a real number.

    12PD scores, PRA does not. `d_12pd_minus_pra` must be empty -- no data -- and not 12PD's own
    energy, which is what subtracting a sentinel zero produced.
    """
    world.dock.no_interface = {(3, "A", "PRA")}
    world.run()
    row = selectivity(world).query("residue_num == 3 and mut_aa == 'A' and tier == 'primary'").iloc[0]
    assert pd.isna(row["d_12pd_minus_pra"])
    assert pd.notna(row["d_12pd_minus_prp"])       # the other contrast is untouched


def test_a_clean_run_reports_no_disagreement_and_logs_nothing(world, caplog):
    """Pinned to text the warning actually contains, so the assertion can still fail.

    It was pinned to "sentinel" before, a word that round 4 removed from the message, which made it
    unfailable: no run could have produced it whatever the counter did.
    """
    with caplog.at_level("WARNING"):
        result = world.run()
    assert result.meta["n_contacts_without_interface"] == 0
    assert "no interface energy at all" not in caplog.text and "grazing" not in caplog.text


def test_the_three_states_are_told_apart_by_the_pair_of_columns():
    """Pure. An empty `contacts` is no pose at all and is never a disagreement."""
    def row(contacts, dg):
        return {"residue_num": 3, "ref_aa": "S", "mut_aa": "A", "ligand": "12PD", "site": "funnel",
                "contacts": contacts, "interface_dg": dg}

    left = row("0", "")                    # the ligand left the protein
    weak = row("6", "-0.0001")             # on the protein, genuinely weak
    measured_zero = row("6", "0.0")        # a real measured 0.0 is NOT a disagreement any more
    grazing = row("2", "")                 # the two measures disagree
    nothing = row("", "")                  # no trajectory produced a pose
    assert s09.contacts_without_interface(
        [left, weak, measured_zero, grazing, nothing]) == [grazing]


def test_editing_the_aperture_table_reruns_the_stage(world):
    world.run()
    assert world.run().skipped is True
    (world.out / s09.GEOMETRY_OUTPUT).write_text("residue_num\n", encoding="utf-8")
    assert world.run().skipped is False


# --------------------------------------------------------------------------------------------
# Two sites in one campaign
# --------------------------------------------------------------------------------------------

def _two_site_cfg(promote=True):
    """The pore positions docked twice, at two sites, each tier with its own trajectory budget.

    ``promote`` is ON by default. An earlier version of this fixture turned it off, which exercised
    the two-site structure while disabling the machinery that walks it -- so it ran green over a
    checkpoint key that collided on the second site's wild-type baseline.
    """
    base = make_cfg()
    tiers = {
        "primary": dataclasses.replace(base.docking.tiers["primary"], site="pore"),
        "blind": dataclasses.replace(base.docking.tiers["primary"], site="unconstrained",
                                     ligands=["12PD"], n_trajectories=400),
        "screen": base.docking.tiers["screen"],
    }
    return dataclasses.replace(base, docking=dataclasses.replace(base.docking, tiers=tiers,
                                                                 promote=promote))


def test_one_position_can_be_docked_at_two_sites_each_with_its_own_depth(world):
    """Design 5.3's unconstrained tier: the same positions, no restraint, far more sampling."""
    world.run(cfg=_two_site_cfg())
    df = table(world)
    assert set(df["site"]) == {"pore", "unconstrained"}
    pore = df.query("site == 'pore' and residue_num == 3")
    blind = df.query("site == 'unconstrained' and residue_num == 3")
    assert set(pore["ligand"]) == set(LIGANDS) and set(blind["ligand"]) == {"12PD"}
    # the budgets are the tiers' own, which a per-tier LIST of sites could not have expressed
    assert {c["n_trajectories"] for c in world.dock.calls if c["mode"] == "unconstrained"} == {400}
    assert {c["n_trajectories"] for c in world.dock.calls if c["mode"] == "pore"} == {
        PRIMARY_DEPTH, SCREEN_DEPTH}
    # and the aperture is still one row per variant, not one per site
    assert len(geometry(world)) == 1 + len(DOCKABLE)


def test_a_contrast_is_computed_inside_each_site_when_both_were_run(world):
    world.run(cfg=_two_site_cfg())
    sel = selectivity(world)
    at = sel.query("residue_num == 3 and mut_aa == 'A'").set_index("site")
    assert at.loc["pore", "d_12pd_minus_pra"] == pytest.approx(0.1)
    assert pd.isna(at.loc["unconstrained", "d_12pd_minus_pra"])   # PRA was not docked blind


def test_a_tier_without_a_site_takes_docking_mode(world):
    assert s09.tier_sites(make_cfg(mode="funnel"), "primary") == ["funnel"]
    assert s09.tier_sites(_two_site_cfg(), "blind") == ["unconstrained"]
    assert s09.tier_sites(_two_site_cfg(), "screen") == ["pore"]   # no site of its own; mode is pore


def test_a_baseline_is_stored_under_the_tier_it_baselines(world):
    """Which is what puts trajectory DEPTH in its key, since a tier maps to exactly one depth.

    Read off the checkpoint, after a kill, because a successful run discards it. A 25-trajectory
    variant may only be read against a 25-trajectory wild type, so a key that could not tell two
    baselines apart would serve one screen the other's reference energy.
    """
    world.dock.effect[SCREEN] = 50.0
    world.dock.die_after = 12            # past the screen rows and its baseline, before the redock
    with pytest.raises(RuntimeError):
        world.run()
    wt = [r for r in raw(world, "docking.checkpoint.csv")
          if int(r["residue_num"]) == s09.WILDTYPE_POSITION]
    assert len(wt) == 1
    assert (wt[0]["tier"], wt[0]["site"], wt[0]["mut_aa"]) == ("screen", "pore", s09.WILDTYPE_MUT)
    assert int(wt[0]["n_trajectories"]) == SCREEN_DEPTH
    assert s09.WILDTYPE_POSITION not in {int(r["residue_num"])
                                         for r in raw(world, "docking.checkpoint.csv")
                                         if r["tier"] == "primary"}
    # and it is not a row of docking.csv, which is per variant
    assert not (world.out / s09.OUTPUT).exists()


def test_two_tiers_at_one_site_over_one_position_are_still_refused(world):
    """The per-site ownership key widened what is legal; a genuine double-claim is not."""
    base = make_cfg()
    tiers = {"primary": base.docking.tiers["primary"],
             "twin": dataclasses.replace(base.docking.tiers["primary"], ligands=["12PD"],
                                         n_trajectories=5)}
    cfg = dataclasses.replace(base, docking=dataclasses.replace(base.docking, tiers=tiers))
    with pytest.raises(ValueError, match="is in both tier"):
        world.run(cfg=cfg)
    assert not world.dock.calls


def test_a_parallel_site_tier_is_docked_reported_and_never_promoted_out_of(world):
    """Design 5.3's unconstrained search over the pore residues, with promotion ON.

    This is the configuration design 9 now ships in its own YAML block, and it is the one the old
    "every non-primary tier is a screen" rule got wrong: it would have docked the wild type at the
    blind tier's depth, read a blind variant against it, and redocked the winner into the
    pore-restrained primary tier -- a contrast across two sites, which 5.3 forbids.
    """
    base = make_cfg()
    tiers = {
        "primary": base.docking.tiers["primary"],
        "screen": base.docking.tiers["screen"],
        "wide": dataclasses.replace(base.docking.tiers["primary"], site="unconstrained",
                                    ligands=["12PD"], n_trajectories=500),
    }
    cfg = dataclasses.replace(base, docking=dataclasses.replace(base.docking, tiers=tiers))
    world.dock.effect[SCREEN] = 50.0          # the pore screen WOULD promote, and must still do so
    result = world.run(cfg=cfg)

    roles = {name: meta["role"] for name, meta in result.meta["tiers"].items()}
    assert roles == {"primary": "primary", "screen": "screen", "wide": "parallel"}
    assert s09.screen_tiers(assign_tiers(cfg.docking, cfg.pore_positions, result.meta["selected"])) \
        == ["screen"]
    assert s09.parallel_tiers(assign_tiers(cfg.docking, cfg.pore_positions,
                                           result.meta["selected"])) == ["wide"]

    # The parallel tier was really docked, at its own site and its own depth.
    blind = [c for c in world.dock.calls if c["mode"] == "unconstrained"]
    assert blind and {c["n_trajectories"] for c in blind} == {500}
    assert set(table(world).query("site == 'unconstrained'")["residue_num"]) == {3, 6}

    # No baseline was docked for it, and none of its positions produced a promotion decision.
    assert {c["n_trajectories"] for c in world.dock.calls if c["label"] == "prepared"} == {SCREEN_DEPTH}
    assert not any(c["mode"] == "unconstrained" for c in world.dock.calls if c["label"] == "prepared")
    assert set(result.meta["promotion"]) == {s09.promotion_key(SCREEN, "pore")}
    assert result.meta["tiers"]["wide"]["n_baseline_trajectories"] == 0

    # The same-site screen still promoted, into the primary tier at the primary site.
    promoted = table(world)[table(world)["promoted"].astype(bool)]
    assert set(promoted["site"]) == {"pore"} and set(promoted["ligand"]) == set(LIGANDS)
    assert (promoted["n_trajectories"] == PRIMARY_DEPTH).all()

# --------------------------------------------------------------------------------------------
# Resumability and currency
# --------------------------------------------------------------------------------------------

def test_the_module_docstring_spells_the_whole_checkpoint_key():
    """The docstring named four of the five parts for as long as `site` had been in the key, which
    is the defect this plan keeps paying for: prose that describes code it no longer matches. The
    expected text is built from `_KEY` itself, so adding or dropping a part fails here until the
    docstring is corrected, and the test cannot be satisfied by rewording.
    """
    assert s09._KEY == ("residue_num", "mut_aa", "ligand", "site", "tier")   # the behaviour under test
    spelled = "(" + ", ".join(s09._KEY) + ")"
    assert spelled in s09.__doc__

    # And no shorter spelling of the key is left standing beside the correct one, which is exactly
    # how the stale four-part version survived: `(residue_num, mut_aa, ligand, tier)` dropped a
    # part from the MIDDLE, so it is a subsequence of `_KEY` and not a prefix of it. A prefix-only
    # check -- the first version of this leg -- passed with the stale spelling appended, which is
    # the shape-7 defect of describing an exercise it did not perform. Every proper subsequence is
    # checked instead, which is 30 strings for a five-part key.
    for size in range(1, len(s09._KEY)):
        for shorter in itertools.combinations(s09._KEY, size):
            assert "(" + ", ".join(shorter) + ")" not in s09.__doc__, shorter


def test_a_killed_run_resumes_without_redocking_what_it_already_did(world):
    world.dock.die_after = 5
    with pytest.raises(RuntimeError):
        world.run()
    assert (world.out / "docking.checkpoint.csv").exists()
    assert not (world.out / s09.OUTPUT).exists()
    first = [(c["label"], c["ligand"]) for c in world.dock.calls]
    world.dock.die_after = None
    world.dock.calls.clear()
    world.run()
    again = [(c["label"], c["ligand"]) for c in world.dock.calls]
    assert not set(first[:5]) & set(again)              # the finished work was not repeated
    # Independently counted: three dockable pore variants x three ligands, plus two dockable
    # screen variants x the screen's one ligand.
    assert len(table(world)) == 3 * len(LIGANDS) + 2
    assert not (world.out / "docking.checkpoint.csv").exists()


def test_a_resumed_run_does_not_re_measure_an_aperture_it_already_recorded(world):
    """The kill lands mid-variant: S3A has rows for two ligands and none for the third.

    The aperture is checkpoint state, so the resumed run reads S3A's back rather than measuring the
    pose again. The second half changes what a fresh measurement WOULD return, so a re-measurement
    would be visible in the table rather than hidden behind an identical number.
    """
    world.dock.die_after = 2
    with pytest.raises(RuntimeError):
        world.run()
    assert [c[0] for c in world.geometry.calls] == ["S3A"]
    world.dock.die_after = None
    world.geometry.calls.clear()
    world.geometry.value[3] = 9.99          # only reachable by measuring position 3 again
    world.run()
    assert "S3A" not in [c[0] for c in world.geometry.calls]
    geom = geometry(world).set_index(["residue_num", "mut_aa"])
    assert geom.loc[(3, "A"), "pore_diameter"] == pytest.approx(6.03)   # the pre-kill measurement


def test_a_promoting_two_site_campaign_resumes_without_crossing_a_baseline(world):
    """The resume path the site-less checkpoint key broke, and the worst of the three failures.

    With the site out of the key, the blind tier's wild-type baseline and the pore screen's were one
    row. A fresh run crashed on the duplicate, which is survivable; a RESUMED run did not -- it found
    the key already done, docked no wild type at all, and reported a finished campaign in which the
    25-trajectory pore baseline was the reference energy for the 400-trajectory unconstrained screen.

    The kill lands early, so the resumed run reads most of the plan back off the checkpoint. The
    assertion is on the baselines: one per screen tier, each at its own site and its own depth, and
    both present however the work was split across the two runs.
    """
    cfg = _two_site_cfg()
    # The blind tier owns the pore positions at its own site, so it is parallel, not a screen; the
    # pore screen at 55 is the one promotion may lift out of.
    world.dock.effect[SCREEN] = 50.0
    world.dock.die_after = 3
    with pytest.raises(RuntimeError):
        world.run(cfg=cfg)
    first = [(c["label"], c["ligand"], c["mode"], c["n_trajectories"]) for c in world.dock.calls]
    world.dock.die_after = None
    world.dock.calls.clear()
    result = world.run(cfg=cfg)
    everything = first + [(c["label"], c["ligand"], c["mode"], c["n_trajectories"])
                          for c in world.dock.calls]

    baselines = [c for c in everything if c[0] == "prepared"]
    # Exactly one baseline, for the one screen tier, at the pore site and the screen's depth. The
    # parallel blind tier gets none, which is where the unbudgeted second-site dock went.
    assert baselines == [("prepared", "12PD", "pore", SCREEN_DEPTH)]
    assert set(result.meta["promotion"]) == {s09.promotion_key(SCREEN, "pore")}
    assert result.meta["tiers"]["blind"]["role"] == "parallel"
    assert result.meta["tiers"]["blind"]["n_baseline_trajectories"] == 0

    # And the resumed run produced a complete, uncrossed table: both sites present, the promotion
    # landed at the primary site, and no row was docked twice.
    df = table(world)
    assert set(df["site"]) == {"pore", "unconstrained"}
    assert not df.duplicated(subset=["residue_num", "mut_aa", "ligand", "site", "tier"]).any()
    promoted = df[df["promoted"].astype(bool)]
    assert set(promoted["site"]) == {"pore"} and set(promoted["ligand"]) == set(LIGANDS)


def test_a_re_relaxed_pose_discards_the_checkpoint_rather_than_mixing_two_structures(world):
    world.dock.die_after = 5
    with pytest.raises(RuntimeError):
        world.run()
    done = {(c["label"], c["ligand"]) for c in world.dock.calls}
    (world.out / s08.POSE_DIR / "S3A.pdb").write_text("REMARK re-relaxed\n", encoding="utf-8")
    world.dock.die_after = None
    world.dock.calls.clear()
    world.run()
    assert done <= {(c["label"], c["ligand"]) for c in world.dock.calls}   # all of it docked again
    assert not (world.out / "docking.checkpoint.csv").exists()


def test_a_current_pair_of_tables_is_a_no_op_and_a_re_relaxed_pose_is_not(world):
    world.run()
    n = len(world.dock.calls)
    assert world.run().skipped is True and len(world.dock.calls) == n
    (world.out / s08.POSE_DIR / "G6W.pdb").write_text("REMARK re-relaxed\n", encoding="utf-8")
    result = world.run()
    assert result.skipped is False and len(world.dock.calls) > n
    manifest = json.loads(manifest_path_for(world.out / s09.OUTPUT).read_text(encoding="utf-8"))
    assert str(world.out / s08.POSE_DIR / "G6W.pdb") in manifest["inputs"]


def test_editing_the_selectivity_table_reruns_the_stage(world):
    world.run()
    assert world.run().skipped is True
    (world.out / s09.SELECTIVITY_OUTPUT).write_text("site\n", encoding="utf-8")
    assert world.run().skipped is False


def test_changing_the_mode_reruns_rather_than_serving_the_other_questions_answer(world):
    world.run()
    assert world.run().skipped is True
    result = world.run(cfg=make_cfg(mode="funnel"))
    assert result.skipped is False and result.meta["rerun_reason"]
    assert set(table(world)["site"]) == {"funnel"}


def test_a_dry_run_writes_nothing_and_says_what_it_would_do(world):
    result = world.run(dry_run=True)
    assert result.meta["would_run"] is True and result.outputs == []
    assert str(world.out / s09.OUTPUT) in result.meta["would_write"]
    assert not (world.out / s09.OUTPUT).exists() and not world.dock.calls
    world.run()
    assert world.run(dry_run=True).skipped is True


@pytest.mark.parametrize("gone,named", [
    (s08.output_for("selected"), "08_ddg_scan"),
    ("prepared.pdb", "06_prepare_structure"),
    ("ligands/PRP.params", "07_ligand_params"),
])
def test_a_dry_run_on_a_tree_where_an_upstream_stage_has_not_run_reports_the_block(world, gone, named):
    """A dry run answers "could this start, and what would it cost?" -- it never raises.

    Design 10 makes dry-run costing a requirement rather than a nicety here, because this stage
    dominates the runtime and the question is normally asked before stage 08 has been paid for. Stage
    08 keeps the same contract. Every upstream artifact is parametrised, because the earlier version
    of this test deleted `prepared.pdb` only, which is not what its own name claimed and left the
    stage-08 case -- the one that mattered -- raising `FileNotFoundError` out of a dry run.
    """
    (world.out / gone).unlink()
    result = world.run(dry_run=True)
    assert result.meta["dry_run"] is True and result.meta["would_run"] is False
    assert result.outputs == []
    assert pathlib.Path(gone).name in result.meta["blocked_by"]
    assert named in result.meta["blocked_by"]
    assert not world.dock.calls and not (world.out / s09.OUTPUT).exists()


def test_a_real_run_on_that_same_tree_raises_rather_than_reporting(world):
    """The other half of the contract: a dry run reports, a real run refuses."""
    (world.out / s08.output_for("selected")).unlink()
    with pytest.raises(FileNotFoundError, match="ddg_scan_selected.csv is missing"):
        world.run()


def test_missing_ligand_params_is_a_refusal_naming_stage_07(world):
    (world.out / "ligands" / "PRP.params").unlink()
    with pytest.raises(FileNotFoundError, match="PRP.params is missing"):
        world.run()


def test_a_scored_variant_with_no_cached_pose_is_a_refusal_not_a_silent_gap(world):
    (world.out / s08.POSE_DIR / "G6A.pdb").unlink()
    with pytest.raises(FileNotFoundError, match="G6A"):
        world.run()
    assert not world.dock.calls


# --------------------------------------------------------------------------------------------
# Registry and imports
# --------------------------------------------------------------------------------------------

def test_the_registry_runs_this_stage(world):
    assert STAGES[s09.STAGE] is s09.run and s09.STAGE == "09_dock_ligands"
    assert s09.OUTPUT == "docking.csv" and s09.SELECTIVITY_OUTPUT == "docking_selectivity.csv"


def test_the_table_has_exactly_the_declared_columns(world):
    world.run()
    assert list(table(world).columns) == s09.COLUMNS
    assert list(selectivity(world).columns) == s09.SELECTIVITY_COLUMNS
    # the spread the promotion rule needs is checkpoint state, never a table column
    assert "trial_spread" not in s09.COLUMNS and "trial_spread" in s09._CHECKPOINT_COLUMNS


def test_importing_the_stage_does_not_require_pyrosetta(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrosetta", None)
    saved = dict(vars(s09))
    try:
        importlib.reload(s09)
    finally:
        vars(s09).update(saved)


# --------------------------------------------------------------------------------------------
# The real dock_variant, once, on the docking suite's ring assembly
# --------------------------------------------------------------------------------------------

from .test_rosetta_docking import CHAINS as RING_CHAINS  # noqa: E402
from .test_rosetta_docking import FIXTURE_FUNNEL_RADIUS  # noqa: E402
from .test_rosetta_docking import PROTOCOL as RING_PROTOCOL  # noqa: E402
from .test_rosetta_docking import assembly, pose, touching  # noqa: E402,F401 - module fixtures, reused


@pytest.mark.rosetta
def test_the_real_dock_runs_through_the_stage_on_the_ring_assembly(tmp_path, touching):  # noqa: F811
    """Two variants at one pore position, one ligand, two trajectories, docked for real.

    The pose builder is still a seam: no ligand ``.params`` file and no prepared PduA structure is
    committed here (PyRosetta's licence covers neither), so the ligand is the fixture's own
    one-residue chain and the cached-pose files are stand-ins that this seam ignores. What runs for
    real is ``dock_variant``: the restraints, the sampling, the stripping and the measurements.
    """
    out = tmp_path / "out"
    build_inputs(out, rows=[(39, "G", "A", False, True), (39, "G", "W", False, True)])
    base = load_config(CONFIGS / "pdua.yaml")
    tiers = {"primary": dataclasses.replace(base.docking.tiers["primary"], ligands=["12PD"],
                                            n_trajectories=2)}
    cfg = dataclasses.replace(
        base, pore_positions=[39], symmetry=SymmetryCfg(equivalent_chains=list(RING_CHAINS)),
        docking=dataclasses.replace(base.docking, tiers=tiers, promote=False,
                                    funnel_radius=FIXTURE_FUNNEL_RADIUS),
        rosetta=dataclasses.replace(base.rosetta, score_function=RING_PROTOCOL.score_function,
                                    repack_radius=RING_PROTOCOL.repack_radius,
                                    n_trials=RING_PROTOCOL.n_trials,
                                    backbone_minimization=RING_PROTOCOL.backbone_minimization,
                                    clash_fa_rep_fraction=RING_PROTOCOL.clash_fa_rep_fraction,
                                    seed=RING_PROTOCOL.seed))
    ligand_resnum = touching.total_residue()
    # `measure_geometry` is NOT a fake here: the real pore_diameter path runs on this pose.
    s09.run(cfg, StageIO(out_dir=out),
            load_pose=lambda *a: (touching, ligand_resnum))
    df = pd.read_csv(out / s09.OUTPUT)
    assert len(df) == 2 and set(df["mut_aa"]) == {"A", "W"}
    assert df["interface_dg"].notna().all()
    assert (df["n_trajectories"] == 2).all()
    # Contacts are REPORTED, which is the point of the column, not asserted to be positive.
    # Measured on this fixture at HEAD: the ligand starts 2.2 A off the pore and the kept trajectory
    # of two gives `contacts = 0` with a real interface energy of 0.019829 -- the ORDINARY row, not
    # the ligand-left row this comment used to call it. The two measures simply disagree in the
    # other direction here: the analyzer's interface definition is not the 4.5 A heavy-atom cutoff,
    # so it scored an interface the geometric test does not register. The energy is asserted to be
    # a number above; pinning the count at 0 would be pinning two trajectories of a stochastic
    # search, so only that it is a reported integer and not "no data" is asserted.
    #
    # THAT IS THE FIXTURE, NOT THE PROTOCOL. This cone has no real binding site. On wild-type 3NGK
    # with 12PD, pore mode binds: -4.2939 REU with 6 contacts, 1.166 A off the axis (author's run,
    # 2 trajectories at 50 MC cycles). A later reader should not take the drift here as how pore
    # mode behaves.
    assert df["contacts"].notna().all() and (df["contacts"] >= 0).all()
    assert df["contacts"].dtype.kind in "iu"
    assert df["min_distance_to_pore"].notna().all() and (df["min_distance_to_pore"] >= 0).all()
    sel = pd.read_csv(out / s09.SELECTIVITY_OUTPUT)
    assert sel["d_12pd_minus_pra"].isna().all()      # PRA was not docked at this tier
    # The real pore_diameter measurement, run for free on the fixture: its six helices converge to
    # about 6.7 A from the axis, so a centre-to-centre aperture over the 37-41 lining is positive and
    # finite. The value is the fixture's geometry and not PduA's (which is 9.0143 A on prepared
    # 3NGK), so only that it was measured -- one row per variant plus the reference, no NaN, no 0.0
    # -- is asserted. The three rows share one value because `load_pose` here hands every call the
    # same pose, the reference included; in production each reads its own cached pose.
    geom = pd.read_csv(out / s09.GEOMETRY_OUTPUT)
    # The wild-type reference first, then the two variants.
    assert len(geom) == 3 and list(geom["mut_aa"].fillna("")) == ["", "A", "W"]
    assert geom.iloc[0]["residue_num"] == s09.WILDTYPE_POSITION
    assert geom["pore_diameter"].notna().all() and (geom["pore_diameter"] > 0).all()
