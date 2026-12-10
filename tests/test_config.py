import math
from pathlib import Path

import pytest
import yaml

from bmcpore.config import ConfigError, load_config

from .conftest import CONFIGS

MINIMAL = {
    "regime": "test",
    "protein": {"name": "PduX", "uniprot": "P00000", "uniref_cluster": "UniRef50_P00000", "uniref_divergence_identity": 0.9, "length": 10},
    "structure": {"pdb_id": "1ABC", "n_chains": 6, "back_mutations": []},
    "pore_positions": [1, 2],
    "hypothesis_pair": [1, 2],
    "alignment": {"aligner": None, "allow_pairwise_fallback": False, "super5_above": 5000},
    "conservation": {"gap_threshold": 0.5},
    "targets": {"selection": "quantile", "quantile": 0.5, "max_admitted_fraction": 0.1},
    "rosetta": {"score_function": "ref2015", "repack_radius": 8.0},
    "ligands": [{"name": "12PD", "cid": 259994}],
    "symmetry": {"equivalent_chains": ["A", "B", "C", "D", "E", "F"]},
    "docking": {
        "pore_constraint_range": [1, 4],
        "constraint_distance": 5.0,
        "constraint_stdev": 1.0,
        "constraint_weight": 10.0,
        "translation_range": 2.0,
        "rotation_range": 45.0,
        "mc_kt": 1.0,
        "tiers": {
            "primary": {"positions": "pore", "ligands": "all", "n_trajectories": 100},
            "screen": {"positions": "selected_minus_pore", "ligands": ["12PD"], "n_trajectories": 25},
        },
        "promote": True,
    },
}


def _write(tmp_path, data):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def _without(d, key):
    return {k: v for k, v in d.items() if k != key}


def _flat_keys(d, prefix=""):
    """Set of dotted key paths, ignoring values. Lists of dicts are merged under ``key[]``."""
    out = set()
    for k, v in d.items():
        path = f"{prefix}{k}"
        out.add(path)
        if isinstance(v, dict):
            out |= _flat_keys(v, path + ".")
        elif isinstance(v, list) and k != "back_mutations":  # variable-length data list
            for item in v:
                if isinstance(item, dict):
                    out |= _flat_keys(item, path + "[].")
    return out


def test_pdua_and_pduj_have_identical_key_sets():
    a = yaml.safe_load((CONFIGS / "pdua.yaml").read_text())
    j = yaml.safe_load((CONFIGS / "pduj.yaml").read_text())
    assert _flat_keys(a) == _flat_keys(j)


def test_load_config_accepts_minimal(tmp_path):
    c = load_config(_write(tmp_path, MINIMAL))
    assert c.regime == "test"
    assert c.ligands[0].cid == 259994


def test_load_config_rejects_unknown_key(tmp_path):
    with pytest.raises(ConfigError, match="unknown key: nonsense"):
        load_config(_write(tmp_path, {**MINIMAL, "nonsense": 1}))


def test_load_config_rejects_unknown_nested_key(tmp_path):
    bad = {**MINIMAL, "alignment": {**MINIMAL["alignment"], "bogus": 1}}
    with pytest.raises(ConfigError, match="unknown key: alignment.bogus"):
        load_config(_write(tmp_path, bad))


def test_load_config_rejects_missing_required_key(tmp_path):
    with pytest.raises(ConfigError, match="pore_positions"):
        load_config(_write(tmp_path, _without(MINIMAL, "pore_positions")))


def test_load_config_rejects_absolute_user_path(tmp_path):
    bad = {**MINIMAL, "structure": {**MINIMAL["structure"], "pdb_id": "/Users/x/a.pdb"}}
    with pytest.raises(ConfigError, match="/Users/"):
        load_config(_write(tmp_path, bad))


def test_pdua_config_values():
    c = load_config(CONFIGS / "pdua.yaml")
    assert c.protein.uniprot == "P0A1C7"
    assert c.protein.uniref_cluster == "UniRef50_P0A1C7"
    assert c.protein.length == 94
    assert c.pore_positions == [37, 38, 39, 40, 41]   # KIGSG in the P0A1C7 reference
    assert c.alignment.allow_pairwise_fallback is False
    assert c.targets.selection == "quantile"


def test_pduj_config_values():
    c = load_config(CONFIGS / "pduj.yaml")
    assert c.structure.pdb_id == "5D6V"
    assert c.pore_positions == [36, 37, 38, 39, 40]   # KIGSG in the H9L478 reference: PduA's 37-41 less one
    assert c.protein.length == 91


def test_no_absolute_paths_in_configs():
    for p in CONFIGS.glob("*.yaml"):
        assert "/Users/" not in p.read_text()


def test_pduj_fixes():
    c = load_config(CONFIGS / "pduj.yaml")
    assert c.protein.uniprot == "H9L478"
    assert c.targets.max_admitted_fraction == 0.90
    (bm,) = c.structure.back_mutations
    assert (bm.position, bm.from_aa, bm.to_aa) == (25, "A", "K")


def test_pdua_back_mutations_empty():
    c = load_config(CONFIGS / "pdua.yaml")
    assert c.structure.back_mutations == []


def test_the_orphaned_wt_pdb_key_is_rejected_not_silently_ignored(tmp_path):
    """Stage 06's output is a constant (``s06.OUTPUT``); a config naming its own path would be ignored."""
    bad = {**MINIMAL, "structure": {**MINIMAL["structure"], "wt_pdb": "x.pdb"}}
    with pytest.raises(ConfigError, match="structure.wt_pdb"):
        load_config(_write(tmp_path, bad))


def test_old_field_name_rejected(tmp_path):
    bad = {**MINIMAL, "targets": {"selection": "quantile", "quantile": 0.5, "min_admitted_warn": 0.1}}
    with pytest.raises(ConfigError, match="unknown key: targets.min_admitted_warn"):
        load_config(_write(tmp_path, bad))


LIGANDS = [("12PD", 259994), ("PRA", 527), ("PRP", 104745)]


@pytest.mark.parametrize("name", ["pdua", "pduj"])
def test_verbatim_values_both_regimes(name):
    c = load_config(CONFIGS / f"{name}.yaml")
    assert [(x.name, x.cid) for x in c.ligands] == LIGANDS
    assert c.targets.max_admitted_fraction == 0.90
    assert c.targets.quantile == 0.55
    assert c.protein.uniref_cluster == "UniRef50_P0A1C7"
    assert c.protein.uniref_divergence_identity == 0.90


def test_structure_cfg_back_mutations_defaults_empty():
    from bmcpore.config import StructureCfg

    assert StructureCfg("1ABC", 6).back_mutations == []


def _mut(base, section, key, value):
    return {**base, section: {**base[section], key: value}}


@pytest.mark.parametrize(
    "section,key,value,match",
    [
        ("alignment", "allow_pairwise_fallback", "no", "allow_pairwise_fallback"),
        ("alignment", "allow_pairwise_fallback", 0, "allow_pairwise_fallback"),
        ("protein", "length", "94", "protein.length"),
        ("protein", "length", True, "protein.length"),
        ("protein", "length", 94.5, "protein.length"),
        ("targets", "quantile", "0.5", "targets.quantile"),
        ("targets", "quantile", True, "targets.quantile"),
        ("structure", "pdb_id", 1234, "structure.pdb_id"),
        ("alignment", "aligner", 5, "alignment.aligner"),
        ("protein", "uniref_cluster", 5, "protein.uniref_cluster"),
    ],
)
def test_scalar_type_checks(tmp_path, section, key, value, match):
    with pytest.raises(ConfigError, match=match):
        load_config(_write(tmp_path, _mut(MINIMAL, section, key, value)))


def test_list_element_type_checked(tmp_path):
    with pytest.raises(ConfigError, match=r"pore_positions\[1\]"):
        load_config(_write(tmp_path, {**MINIMAL, "pore_positions": [37, "x"]}))


def test_int_accepted_for_float_field(tmp_path):
    c = load_config(_write(tmp_path, _mut(MINIMAL, "targets", "quantile", 1)))
    assert c.targets.quantile == 1


def test_null_allowed_for_optional_scalars(tmp_path):
    c = load_config(_write(tmp_path, _mut(MINIMAL, "protein", "uniref_cluster", None)))
    assert c.protein.uniref_cluster is None


def test_omitting_super5_above_resolves_to_5000_not_the_approximate_algorithm_trap(tmp_path):
    """1000 silently switched the 1,082-sequence set to MUSCLE's approximate -super5."""
    data = {**MINIMAL, "alignment": {"aligner": None, "allow_pairwise_fallback": False}}
    assert "super5_above" not in data["alignment"]
    assert load_config(_write(tmp_path, data)).alignment.super5_above == 5000


def test_alignment_cfg_default_matches_the_shipped_configs():
    from bmcpore.config import AlignmentCfg

    assert AlignmentCfg(None, False).super5_above == 5000
    assert load_config(CONFIGS / "pdua.yaml").alignment.super5_above == 5000


# ── conservation.min_sequences and the quantile ──────────────────────────────

@pytest.mark.parametrize("name", ["pdua", "pduj"])
def test_shipped_configs_set_min_sequences_100_and_keep_quantile_055(name):
    c = load_config(CONFIGS / f"{name}.yaml")
    assert c.conservation.min_sequences == 100
    assert c.targets.quantile == 0.55


@pytest.mark.parametrize("name", ["pdua", "pduj"])
def test_the_quantile_comment_says_it_is_a_budget_not_a_provisional_measurement(name):
    text = (CONFIGS / f"{name}.yaml").read_text()
    assert "PROVISIONAL" not in text
    assert "compute-budget" in text


def test_min_sequences_defaults_to_100_when_the_key_is_absent(tmp_path):
    assert load_config(_write(tmp_path, MINIMAL)).conservation.min_sequences == 100


def test_min_sequences_belongs_to_conservation_not_alignment_or_targets(tmp_path):
    for block in ("alignment", "targets"):
        data = {**MINIMAL, block: {**MINIMAL[block], "min_sequences": 100}}
        with pytest.raises(ConfigError, match=f"unknown key: {block}.min_sequences"):
            load_config(_write(tmp_path, data))


def test_min_sequences_must_be_an_int(tmp_path):
    for bad in (True, 100.5, "100"):
        data = {**MINIMAL, "conservation": {"gap_threshold": 0.5, "min_sequences": bad}}
        with pytest.raises(ConfigError, match="conservation.min_sequences"):
            load_config(_write(tmp_path, data))


def test_symmetry_and_docking_blocks_load_from_the_shipped_configs():
    cfg = load_config(CONFIGS / "pdua.yaml")
    assert cfg.symmetry.equivalent_chains == ["A", "B", "C", "D", "E", "F"]
    assert cfg.rosetta.n_trials == 20 and cfg.rosetta.seed == 2026
    assert cfg.docking.tiers["primary"].n_trajectories == 100
    assert cfg.docking.tiers["screen"].n_trajectories == 25
    assert cfg.docking.tiers["screen"].ligands == ["12PD"]


# Deliberate independent oracle: the residues of each pore, written out, not derived from the config code.
SHIPPED_PORES = {"pdua.yaml": [37, 38, 39, 40, 41], "pduj.yaml": [36, 37, 38, 39, 40]}


@pytest.mark.parametrize("config", sorted(SHIPPED_PORES))
def test_the_restraint_range_is_expanded_to_every_residue_it_spans(config):
    # The YAML holds a two-element [start, end]; the dataclass must hold all five residues, never the pair.
    assert load_config(CONFIGS / config).docking.pore_constraint_residues == SHIPPED_PORES[config]


def test_the_expansion_is_inclusive_at_both_ends_and_fills_the_interior(tmp_path):
    wide = {**MINIMAL, "docking": {**MINIMAL["docking"], "pore_constraint_range": [1, 6]}}
    assert load_config(_write(tmp_path, wide)).docking.pore_constraint_residues == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("config", sorted(SHIPPED_PORES))
def test_the_shipped_restraint_and_scanned_set_currently_agree(config):
    # Two keys, deliberately separate (a regime may anchor away from what it scans). Today they hold the same
    # five residues; if one is edited alone this fails, so the divergence is a visible decision.
    cfg = load_config(CONFIGS / config)
    assert cfg.docking.pore_constraint_residues == cfg.pore_positions


@pytest.mark.parametrize("config", sorted(SHIPPED_PORES))
def test_each_shipped_config_has_its_own_measured_funnel_radius(config):
    # Deliberate independent oracle: the shipped values written out. Both regimes, because pduj.yaml
    # has twice carried a stale value that pdua.yaml had corrected.
    cfg = load_config(CONFIGS / config)
    assert cfg.docking.mode == "pore"
    # Measured per structure, not shared: 3NGK's concave surface stops rising at about 16 A and
    # 5D6V's at about 20. A single shared number was the PduA value carried over to PduJ.
    expected = {"pdua.yaml": 16.0, "pduj.yaml": 20.0}[config]
    assert cfg.docking.funnel_radius == expected


def test_a_docking_mode_the_pipeline_does_not_have_is_refused(tmp_path):
    for bad in ("Pore", "blind", "", "pore funnel"):
        data = {**MINIMAL, "docking": {**MINIMAL["docking"], "mode": bad}}
        with pytest.raises(ConfigError, match="docking.mode"):
            load_config(_write(tmp_path, data))


@pytest.mark.parametrize("mode", ["pore", "funnel", "unconstrained"])
def test_each_of_the_three_modes_loads(tmp_path, mode):
    data = {**MINIMAL, "docking": {**MINIMAL["docking"], "mode": mode}}
    assert load_config(_write(tmp_path, data)).docking.mode == mode


def test_a_funnel_radius_that_bounds_no_funnel_is_refused(tmp_path):
    for bad in (0.0, -18.0):
        data = {**MINIMAL, "docking": {**MINIMAL["docking"], "funnel_radius": bad}}
        with pytest.raises(ConfigError, match="funnel_radius"):
            load_config(_write(tmp_path, data))


def test_a_config_written_before_the_modes_existed_loads_as_the_pore_run(tmp_path):
    # The defaults are what an older regime file meant, not a new behaviour it never asked for.
    assert "mode" not in MINIMAL["docking"] and "funnel_radius" not in MINIMAL["docking"]
    cfg = load_config(_write(tmp_path, MINIMAL))
    assert cfg.docking.mode == "pore" and cfg.docking.funnel_radius == 18.0
    assert cfg.docking.funnel_restraint_radius == 11.5
    assert cfg.docking.funnel_restraint_offset == 12.0


def test_the_old_restraint_key_is_refused_so_a_stale_pair_cannot_be_misread(tmp_path):
    old = {**MINIMAL, "docking": {k: v for k, v in MINIMAL["docking"].items() if k != "pore_constraint_range"}
           | {"pore_constraint_residues": [1, 4]}}
    with pytest.raises(ConfigError, match="unknown key: docking.pore_constraint_residues"):
        load_config(_write(tmp_path, old))


@pytest.mark.parametrize("bad,why", [
    ([4, 1], "reversed"),
    ([1], "exactly two"),
    ([1, 2, 4], "exactly two"),
    ([2, 4], "does not cover"),     # misses pore position 1
    ([1, 1], "does not cover"),     # a one-residue range cannot cover a two-residue pore
    ([0, 4], "outside the reference"),
    ([1, 11], "outside the reference"),
])
def test_a_malformed_or_non_covering_restraint_range_names_the_regime_and_both_values(tmp_path, bad, why):
    data = {**MINIMAL, "docking": {**MINIMAL["docking"], "pore_constraint_range": bad}}
    with pytest.raises(ConfigError, match=why) as e:
        load_config(_write(tmp_path, data))
    assert "test" in str(e.value) and str(bad) in str(e.value)


def test_a_range_covering_the_pore_from_both_sides_is_accepted(tmp_path):
    # Cover means contain, not equal: a regime may restrain over a wider stretch than it scans.
    data = {**MINIMAL, "pore_positions": [2, 3], "docking": {**MINIMAL["docking"], "pore_constraint_range": [1, 4]}}
    assert load_config(_write(tmp_path, data)).docking.pore_constraint_residues == [1, 2, 3, 4]


def test_a_range_missing_the_pore_at_the_far_end_is_refused(tmp_path):
    data = {**MINIMAL, "pore_positions": [2, 5], "docking": {**MINIMAL["docking"], "pore_constraint_range": [1, 4]}}
    with pytest.raises(ConfigError, match="does not cover"):
        load_config(_write(tmp_path, data))


def test_each_regimes_hypothesis_pair_is_K_and_S_in_its_own_reference():
    from bmcpore.fasta import read_fasta

    from .conftest import ROOT

    for config, accession, pair in (("pdua.yaml", "P0A1C7", [37, 40]), ("pduj.yaml", "H9L478", [36, 39])):
        cfg = load_config(CONFIGS / config)
        assert cfg.hypothesis_pair == pair
        _, seq = next(r for r in read_fasta(ROOT / "inputs" / "pdua" / "homologs.fasta") if accession in r[0].split()[0])
        assert "".join(seq[p - 1] for p in cfg.hypothesis_pair) == "KS"


@pytest.mark.parametrize("bad,why", [
    ([1], "exactly two"),
    ([1, 2, 3], "exactly two"),
    ([3, 3], "twice"),
    ([1, 11], "position 11"),
    ([0, 2], "position 0"),
])
def test_a_malformed_hypothesis_pair_names_the_regime(tmp_path, bad, why):
    with pytest.raises(ConfigError, match=why) as e:
        load_config(_write(tmp_path, {**MINIMAL, "hypothesis_pair": bad}))
    assert "test: hypothesis_pair" in str(e.value)


def test_the_hypothesis_pair_is_required_and_may_reach_outside_the_pore(tmp_path):
    with pytest.raises(ConfigError, match="hypothesis_pair"):
        load_config(_write(tmp_path, _without(MINIMAL, "hypothesis_pair")))
    # A pore-to-upstream pair is a legitimate hypothesis, so subset-of-pore is not required.
    assert load_config(_write(tmp_path, {**MINIMAL, "hypothesis_pair": [2, 9]})).hypothesis_pair == [2, 9]


def test_pduj_restraint_range_is_pduas_shifted_down_by_one():
    pdua, pduj = load_config(CONFIGS / "pdua.yaml"), load_config(CONFIGS / "pduj.yaml")
    assert pduj.docking.pore_constraint_residues == [r - 1 for r in pdua.docking.pore_constraint_residues]
    assert pduj.docking.pore_constraint_residues == [36, 37, 38, 39, 40]


def test_an_empty_pore_is_refused_naming_the_regime(tmp_path):
    with pytest.raises(ConfigError, match="test: pore_positions must name at least one"):
        load_config(_write(tmp_path, {**MINIMAL, "pore_positions": []}))


def test_a_tier_naming_an_unknown_position_set_is_rejected(tmp_path):
    # positions must be one of "pore", "selected", "selected_minus_pore", "all"
    tiers = {"primary": {"positions": "everything", "ligands": "all", "n_trajectories": 100}}
    bad = {**MINIMAL, "docking": {**MINIMAL["docking"], "tiers": tiers}}
    with pytest.raises(ConfigError, match="positions"):
        load_config(_write(tmp_path, bad))


def test_every_documented_position_set_is_accepted(tmp_path):
    for name in ("pore", "selected", "selected_minus_pore", "all"):
        tiers = {"t": {"positions": name, "ligands": "all", "n_trajectories": 1}}
        ok = {**MINIMAL, "docking": {**MINIMAL["docking"], "tiers": tiers}}
        assert load_config(_write(tmp_path, ok)).docking.tiers["t"].positions == name


@pytest.mark.parametrize("chains", [["A", "A"], []])
def test_equivalent_chains_must_be_non_empty_and_unique(tmp_path, chains):
    bad = {**MINIMAL, "symmetry": {"equivalent_chains": chains}}
    with pytest.raises(ConfigError, match="equivalent_chains"):
        load_config(_write(tmp_path, bad))


def test_rosetta_defaults_apply_when_the_new_keys_are_omitted(tmp_path):
    c = load_config(_write(tmp_path, MINIMAL))
    assert (c.rosetta.n_trials, c.rosetta.backbone_minimization) == (20, True)
    assert (c.rosetta.clash_fa_rep_fraction, c.rosetta.seed) == (0.5, 2026)


def test_tier_ligands_must_be_a_string_or_a_list_of_strings(tmp_path):
    tiers = {"t": {"positions": "pore", "ligands": 7, "n_trajectories": 1}}
    bad = {**MINIMAL, "docking": {**MINIMAL["docking"], "tiers": tiers}}
    with pytest.raises(ConfigError, match="ligands"):
        load_config(_write(tmp_path, bad))


@pytest.mark.parametrize("config,accession", [("pdua.yaml", "P0A1C7"), ("pduj.yaml", "H9L478")])
def test_each_regimes_pore_positions_read_KIGSG_in_its_own_reference(config, accession):
    """The pore is five residues, K I G S G. PduJ's numbering is PduA's less one; check it, don't assume it."""
    from bmcpore.fasta import read_fasta

    from .conftest import ROOT

    cfg = load_config(CONFIGS / config)
    header, seq = next(r for r in read_fasta(ROOT / "inputs" / "pdua" / "homologs.fasta") if accession in r[0].split()[0])
    assert len(seq) == cfg.protein.length
    assert "".join(seq[p - 1] for p in cfg.pore_positions) == "KIGSG"
    assert cfg.pore_positions == list(range(cfg.pore_positions[0], cfg.pore_positions[0] + 5))


# The pore lysine's NZ as measured on 3NGK: 8.9 A from the axis, 5.0 A along it. A CONSTRUCTED point,
# written out here - no structure is read - because the funnel restraint that excluded the throat
# would search the funnel everywhere except where its chemistry is.
THROAT_RADIUS, THROAT_HEIGHT = 8.9, 5.0


@pytest.mark.parametrize("config", sorted(SHIPPED_PORES))
def test_every_shipped_configs_funnel_restraint_ball_contains_the_throat(config):
    """The requirement on the two new keys, checked for each regime's own numbers.

    ORACLE: the distance from the ball's centre to the written-out throat point, by Pythagoras. A
    ball derived mechanically from the funnel radius fails this - half of PduA's 16 A funnel, centred
    8 A up the face, leaves the throat 9.39 A away from a radius of 8 - which is why the keys are
    configured rather than computed.
    """
    dock = load_config(CONFIGS / config).docking
    reach = math.hypot(THROAT_RADIUS, dock.funnel_restraint_offset - THROAT_HEIGHT)
    assert reach <= dock.funnel_restraint_radius, (config, reach)
    # And the two ends the loader also checks, restated here against the shipped values rather than
    # against a rejection: the ball clears the mid-plane and stays inside the funnel.
    assert dock.funnel_restraint_offset - dock.funnel_restraint_radius > 0
    assert dock.funnel_restraint_radius <= dock.funnel_radius


def test_a_funnel_restraint_ball_that_reaches_into_the_constriction_is_refused(tmp_path):
    # offset <= radius puts the ball's lowest point at or below the ring's mid-plane, where the
    # constriction is (t about -1 to -7): the restraint would then be free of charge in the region
    # the pore mode exists to ask about.
    for radius, offset in ((11.5, 11.5), (11.5, 4.0)):
        data = {**MINIMAL, "docking": {**MINIMAL["docking"],
                                       "funnel_restraint_radius": radius,
                                       "funnel_restraint_offset": offset}}
        with pytest.raises(ConfigError, match="constriction"):
            load_config(_write(tmp_path, data))


def test_a_funnel_restraint_ball_wider_than_the_funnel_is_refused(tmp_path):
    data = {**MINIMAL, "docking": {**MINIMAL["docking"], "funnel_radius": 16.0,
                                   "funnel_restraint_radius": 16.5,
                                   "funnel_restraint_offset": 20.0}}
    with pytest.raises(ConfigError, match="past the funnel rim"):
        load_config(_write(tmp_path, data))


def test_a_funnel_restraint_ball_with_no_volume_is_refused(tmp_path):
    for bad in (0.0, -2.0):
        data = {**MINIMAL, "docking": {**MINIMAL["docking"], "funnel_restraint_radius": bad}}
        with pytest.raises(ConfigError, match="funnel_restraint_radius"):
            load_config(_write(tmp_path, data))
