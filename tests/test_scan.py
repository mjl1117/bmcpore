"""Variant enumeration, tier assignment and the promotion rule. Pure: needs no PyRosetta."""
from __future__ import annotations

import pytest

from bmcpore.config import TIER_POSITION_SETS, DockingCfg, TierCfg
from bmcpore.scan import (
    TierPlan,
    Variant,
    assign_tiers,
    enumerate_variants,
    resolve_positions,
    should_promote,
    spread_is_degenerate,
)

NAN = float("nan")


def _cfg(tiers=None):
    tiers = tiers or {
        "primary": TierCfg("pore", "all", 100),
        "screen": TierCfg("selected_minus_pore", ["12PD"], 25),
    }
    return DockingCfg(
        pore_constraint_residues=[37, 38, 39, 40, 41], constraint_distance=5.0, constraint_stdev=1.0,
        constraint_weight=10.0, translation_range=2.0, rotation_range=45.0, mc_kt=1.0,
        tiers=tiers, promote=True,
    )


def test_enumeration_excludes_the_wild_type_residue():
    vs = enumerate_variants([40], {40: "S"})
    assert len(vs) == 19 and all(v.mut_aa != "S" for v in vs)
    assert all(v == Variant(40, "S", v.mut_aa) for v in vs)


# Deliberate independent oracle: the 20 standard residues are a fact about biology, not about scan.py.
TWENTY = set("ACDEFGHIKLMNPQRSTVWY")


@pytest.mark.parametrize("wt", sorted(TWENTY))
def test_enumeration_yields_exactly_the_other_nineteen_standard_residues(wt):
    assert {v.mut_aa for v in enumerate_variants([7], {7: wt})} == TWENTY - {wt}


@pytest.mark.parametrize("bad", ["", "AC", "a", "XZ", "B"])
def test_enumeration_refuses_an_empty_multi_letter_or_nonstandard_wild_type(bad):
    # "" and "AC" are substrings of the alphabet string and once slipped through, yielding 20 variants.
    with pytest.raises(ValueError, match="standard"):
        enumerate_variants([40], {40: bad})


def test_enumeration_covers_each_position_once_even_when_listed_twice():
    vs = enumerate_variants([40, 41, 40], {40: "S", 41: "G"})
    assert len(vs) == 38
    assert len({(v.residue_num, v.mut_aa) for v in vs}) == 38


def test_enumeration_of_no_positions_is_empty():
    assert enumerate_variants([], {}) == []


def test_enumeration_refuses_a_position_with_no_known_wild_type():
    with pytest.raises(KeyError, match="41"):
        enumerate_variants([41], {40: "S"})


def test_enumeration_refuses_a_nonstandard_wild_type():
    with pytest.raises(ValueError, match="standard"):
        enumerate_variants([40], {40: "X"})


def test_selected_minus_pore_removes_the_pore_positions():
    assert resolve_positions("selected_minus_pore", pore=[37, 40], selected=[37, 40, 55]) == [55]


def test_each_position_set_resolves_to_its_own_positions():
    pore, selected = [40, 37], [55, 37, 79]
    assert resolve_positions("pore", pore, selected) == [37, 40]
    assert resolve_positions("selected", pore, selected) == [37, 55, 79]
    assert resolve_positions("all", pore, selected) == [37, 40, 55, 79]


def test_every_name_the_config_allows_resolves_to_its_expected_set():
    expected = {"pore": [1, 2], "selected": [2, 3], "selected_minus_pore": [3], "all": [1, 2, 3]}
    assert set(expected) == set(TIER_POSITION_SETS)
    for name, want in expected.items():
        assert resolve_positions(name, [1, 2], [2, 3]) == want


def test_an_unknown_position_set_is_refused_not_resolved_to_nothing():
    with pytest.raises(ValueError, match="unknown position set 'core'"):
        resolve_positions("core", [1], [2])


def test_the_two_tiers_partition_the_selected_positions_without_overlap():
    plans = assign_tiers(_cfg(), pore=[37, 40], selected=[37, 40, 55, 79])
    assert set(plans["primary"].positions) == {37, 40}
    assert set(plans["screen"].positions) == {55, 79}
    assert not set(plans["primary"].positions) & set(plans["screen"].positions)


def test_a_pore_position_that_selection_did_not_pick_is_still_primary_and_never_screened():
    plans = assign_tiers(_cfg(), pore=[37, 40], selected=[40, 55])
    assert plans["primary"].positions == [37, 40]
    assert plans["screen"].positions == [55]


def test_the_scanned_pore_positions_are_used_not_the_restraint_anchors():
    # The restraint residues (_cfg: 37-41) are not the scanned set here (37, 40); the unscanned ones may not
    # leak into either tier.
    plans = assign_tiers(_cfg(), pore=[37, 40], selected=[37, 40, 55])
    assert plans["primary"].positions == [37, 40]
    assert not {38, 39, 41} & set(plans["screen"].positions)


def test_tier_plans_carry_the_configured_ligands_and_depth():
    plans = assign_tiers(_cfg(), pore=[37], selected=[55])
    # `site` is the resolved one: neither tier names a site, so both take DockingCfg.mode, "pore".
    assert plans["primary"] == TierPlan("primary", [37], "all", 100, "pore")
    assert plans["screen"] == TierPlan("screen", [55], ["12PD"], 25, "pore")


def test_empty_selection_leaves_the_screen_tier_present_and_empty():
    plans = assign_tiers(_cfg(), pore=[37, 40], selected=[])
    assert plans["primary"].positions == [37, 40]
    assert plans["screen"].positions == []


def test_the_shipped_pdua_scope_leaves_the_screen_tier_empty_and_nothing_to_promote():
    # Stage 08's `selected` scope is the pore, so selected == pore and selected_minus_pore is empty.
    from pathlib import Path

    from bmcpore.config import load_config

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "pdua.yaml")
    plans = assign_tiers(cfg.docking, pore=cfg.pore_positions, selected=cfg.pore_positions)
    assert plans["primary"].positions == [37, 38, 39, 40, 41]
    assert plans["screen"].positions == []                    # kept, and legitimately empty
    # An empty screen has no variants to compare, so no promotion decision exists to be made.
    assert should_promote(wt_dg=-5.0, variant_dgs=[], trial_spread=1.0) is False


def test_empty_pore_sends_every_selected_position_to_the_screen():
    plans = assign_tiers(_cfg(), pore=[], selected=[55, 79])
    assert plans["primary"].positions == []
    assert plans["screen"].positions == [55, 79]


def test_two_site_less_tiers_claiming_one_position_are_still_refused():
    """The guard that existed before ownership was keyed on (position, site), unchanged.

    Neither tier names a site, so both resolve to ``DockingCfg.mode`` and collide. Widening an
    ownership key is how a double-ownership guard quietly stops firing, so this is pinned for the
    site-less case specifically -- which is every tier in both shipped configs, and the only case a
    consumer that knows nothing about sites can produce.
    """
    cfg = _cfg({"a": TierCfg("pore", "all", 100), "b": TierCfg("selected", "all", 25)})
    assert cfg.tiers["a"].site is None and cfg.tiers["b"].site is None
    with pytest.raises(ValueError, match="position 37"):
        assign_tiers(cfg, pore=[37], selected=[37, 55])


def test_two_tiers_claiming_one_position_at_the_same_named_site_are_refused():
    cfg = _cfg({"a": TierCfg("pore", "all", 100, "funnel"),
                "b": TierCfg("selected", "all", 25, "funnel")})
    with pytest.raises(ValueError, match="position 37.*at site 'funnel'"):
        assign_tiers(cfg, pore=[37], selected=[37, 55])


def test_a_named_site_equal_to_the_mode_still_collides_with_a_site_less_tier():
    """The hole a raw `None` in the key would leave: `site: pore` under `mode: pore` is one site."""
    cfg = _cfg({"a": TierCfg("pore", "all", 100, "pore"), "b": TierCfg("selected", "all", 25)})
    assert cfg.mode == "pore"
    with pytest.raises(ValueError, match="position 37"):
        assign_tiers(cfg, pore=[37], selected=[37, 55])


def test_one_position_may_be_claimed_by_two_tiers_at_two_different_sites():
    """Not duplication: the pore question and the blind question, asked of the same variant.

    Each tier keeps its own depth, which is the reason design 5.3 makes the unconstrained mode a tier
    rather than a site folded into an existing one.
    """
    cfg = _cfg({"near": TierCfg("pore", "all", 100, "pore"),
                "blind": TierCfg("pore", ["12PD"], 400, "unconstrained")})
    plans = assign_tiers(cfg, pore=[37, 40], selected=[37, 40])
    assert plans["near"] == TierPlan("near", [37, 40], "all", 100, "pore")
    assert plans["blind"] == TierPlan("blind", [37, 40], ["12PD"], 400, "unconstrained")


def test_the_regimes_mode_is_what_a_site_less_tier_resolves_to():
    cfg = _cfg({"only": TierCfg("pore", "all", 100)})
    assert assign_tiers(cfg, pore=[37], selected=[37])["only"].site == "pore"
    funnel = DockingCfg(
        pore_constraint_residues=[37, 38, 39, 40, 41], constraint_distance=5.0, constraint_stdev=1.0,
        constraint_weight=10.0, translation_range=2.0, rotation_range=45.0, mc_kt=1.0,
        tiers={"only": TierCfg("pore", "all", 100)}, promote=True, mode="funnel",
    )
    assert assign_tiers(funnel, pore=[37], selected=[37])["only"].site == "funnel"


def test_promotion_requires_exceeding_the_measured_spread_not_a_fixed_threshold():
    # best variant 2.0 below WT, spread 3.0 -> inside noise, not promoted
    assert should_promote(wt_dg=-5.0, variant_dgs=[-7.0, -4.0], trial_spread=3.0) is False
    # same difference, spread 0.5 -> outside noise, promoted
    assert should_promote(wt_dg=-5.0, variant_dgs=[-7.0, -4.0], trial_spread=0.5) is True


def test_promotion_scales_with_the_spread_at_any_magnitude():
    # a hard-coded cutoff cannot satisfy both: 0.02 promotes at spread 0.01 and not at 0.05
    assert should_promote(-5.0, [-5.02], 0.01) is True
    assert should_promote(-5.0, [-5.02], 0.05) is False
    assert should_promote(-5.0, [-45.0], 39.0) is True
    assert should_promote(-5.0, [-45.0], 41.0) is False


def test_an_effect_equal_to_the_spread_is_inside_the_noise():
    assert should_promote(wt_dg=-5.0, variant_dgs=[-7.0], trial_spread=2.0) is False


def test_effects_are_compared_individually_not_summed():
    # each effect (1.0) is inside the spread (1.5); their sum (3.0) is not. Summing would over-promote.
    assert should_promote(wt_dg=0.0, variant_dgs=[-1.0, -1.0, -1.0], trial_spread=1.5) is False
    assert should_promote(wt_dg=0.0, variant_dgs=[-1.0, -1.0, -2.0], trial_spread=1.5) is True


def test_the_largest_effect_decides_in_either_direction():
    # the worsening variant (+4) is the largest effect; the improving one (-1) is not
    assert should_promote(-5.0, [-6.0, -1.0], 3.0) is True
    assert should_promote(-5.0, [-6.0, -4.5], 3.0) is False


def test_promotion_is_refused_when_the_spread_is_unknown():
    assert should_promote(wt_dg=-5.0, variant_dgs=[-99.0], trial_spread=float("nan")) is False


def test_promotion_is_refused_without_a_wild_type_or_any_variant_energy():
    assert should_promote(NAN, [-99.0], 0.5) is False
    assert should_promote(-5.0, [], 0.5) is False
    assert should_promote(-5.0, [NAN, NAN], 0.5) is False


def test_a_variant_without_data_neither_promotes_nor_blocks_the_others():
    assert should_promote(-5.0, [NAN], 0.5) is False
    assert should_promote(-5.0, [NAN, -7.0], 0.5) is True


def test_a_negative_spread_is_refused():
    with pytest.raises(ValueError, match="negative"):
        should_promote(-5.0, [-7.0], -0.1)


def test_a_measured_zero_spread_promotes_any_nonzero_effect_and_only_that():
    # Decision on the record (ruling U1): 0.0 is a real measured zero, not "no data".
    assert should_promote(-5.0, [-5.001], 0.0) is True
    assert should_promote(-5.0, [-5.0, -5.0], 0.0) is False


def test_a_zero_spread_is_reported_degenerate_and_nothing_else_is():
    assert spread_is_degenerate(0.0) is True
    assert spread_is_degenerate(0.001) is False
    assert spread_is_degenerate(NAN) is False
    assert spread_is_degenerate(-0.5) is False
