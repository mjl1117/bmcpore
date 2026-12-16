import math
from pathlib import Path

import pytest
import yaml

from bmcpore.config import DOCK_MODES, ConfigError, load_config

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
    assert cfg.docking.funnel_restraint_radius == 8.0
    assert cfg.docking.funnel_restraint_offset == 9.0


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


def test_a_tier_site_must_be_a_dock_mode_and_is_optional(tmp_path):
    """A tier may name its own question; omitting it means "whatever `docking.mode` asks"."""
    for mode in DOCK_MODES:
        tiers = {"t": {"positions": "pore", "ligands": "all", "n_trajectories": 1, "site": mode}}
        ok = {**MINIMAL, "docking": {**MINIMAL["docking"], "tiers": tiers}}
        assert load_config(_write(tmp_path, ok)).docking.tiers["t"].site == mode
    tiers = {"t": {"positions": "pore", "ligands": "all", "n_trajectories": 1, "site": "pour"}}
    bad = {**MINIMAL, "docking": {**MINIMAL["docking"], "tiers": tiers}}
    with pytest.raises(ConfigError, match=r"tiers\.t\.site"):
        load_config(_write(tmp_path, bad))


def test_the_shipped_tiers_name_no_site_so_both_regimes_ask_their_configured_mode(tmp_path):
    """A config written before tiers could carry a site still asks one question everywhere."""
    for name in ("pdua.yaml", "pduj.yaml"):
        cfg = load_config(CONFIGS / name)
        assert all(t.site is None for t in cfg.docking.tiers.values())
        assert cfg.docking.mode in DOCK_MODES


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


# The two regimes' pore lysine NZ positions in their own face frames, as the author measured them on
# 3NGK and 5D6V: (distance from the axis, distance along the face). CONSTRUCTED points written out
# here - no structure is read - and used to REPORT where each shipped ball sits relative to its
# regime's lysine, which is a property and not a requirement. See below for why it cannot be one.
LYSINE_NZ = {"pdua.yaml": (8.87, 5.02), "pduj.yaml": (12.08, 4.65)}

# How far above the mid-plane the shipped balls keep their lowest point, in angstroms.
MID_PLANE_CLEARANCE = 1.0

# Each regime's funnel depth in angstroms - the highest in-funnel BACKBONE atom above the mid-plane,
# as the author measured it on 3NGK and 5D6V. Unrounded: the percentages below move by about half a
# point between 13.0 and 13.08, which does not change which radius the criterion picks but does change
# what the comments claim. An INPUT to the radius derivation, recorded here and in the config comments;
# deliberately not a config key, because a sphere cannot honour an axial extent.
FUNNEL_DEPTH = {"pdua.yaml": 13.08, "pduj.yaml": 14.19}

# The share of the restraint's volume that may sit above the structure. The criterion the radii were
# chosen by: the largest radius on a 0.5 A grid that stays under this. A FLOOR on the solvent, not the
# solvent fraction - the depth is the highest backbone atom and the surface dips toward the axis - so
# this bound should not be tightened as though the shares it admits were exact.
MAX_SOLVENT_SHARE = 0.20


def solvent_share(radius, depth, clearance=MID_PLANE_CLEARANCE):
    """Fraction of the restraint ball's volume lying above ``depth``.

    A spherical cap, written out: with the centre at ``radius + clearance`` the top of the ball is at
    ``2 * radius + clearance``, so the cap above ``depth`` has height ``a`` and volume
    ``pi a^2 (3 r - a) / 3`` against the sphere's ``4 pi r^3 / 3``. An independent oracle in the sense
    that matters here - the shipped code computes no such fraction; this is the criterion the shipped
    radius was chosen by, so the test can check the choice rather than restate it.
    """
    a = 2 * radius + clearance - depth
    return 0.0 if a <= 0 else a * a * (3 * radius - a) / (4 * radius ** 3)


@pytest.mark.parametrize("config", sorted(SHIPPED_PORES))
def test_each_regimes_funnel_ball_is_the_largest_one_under_the_solvent_bound(config):
    """The criterion the radii were chosen by, recomputed from the funnel depths.

    ORACLE: `solvent_share`, the spherical-cap formula written out, against the depth measured for
    each structure. The assertion is two-sided - this radius is under the bound AND the next step up
    the 0.5 A grid is over it - so a radius chosen by preference rather than by the criterion fails.
    """
    dock = load_config(CONFIGS / config).docking
    depth = FUNNEL_DEPTH[config]
    assert solvent_share(dock.funnel_restraint_radius, depth) <= MAX_SOLVENT_SHARE
    assert solvent_share(dock.funnel_restraint_radius + 0.5, depth) > MAX_SOLVENT_SHARE
    # The shares themselves, so a reader sees what the restraint actually covers.
    expected = {"pdua.yaml": 0.151, "pduj.yaml": 0.176}[config]
    assert solvent_share(dock.funnel_restraint_radius, depth) == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize("config", sorted(SHIPPED_PORES))
def test_each_regimes_funnel_ball_clears_the_mid_plane_and_the_rim(config):
    # The two hard limits, restated against the shipped values rather than against a rejection, plus
    # the placement rule: the centre sits as low as the clearance allows, which for a given radius is
    # what minimises the share above the shell.
    dock = load_config(CONFIGS / config).docking
    assert dock.funnel_restraint_offset - dock.funnel_restraint_radius == pytest.approx(MID_PLANE_CLEARANCE)
    assert dock.funnel_restraint_radius < dock.funnel_radius
    # What is given up: the ball reaches this much of the funnel's radial extent, and no more.
    coverage = dock.funnel_restraint_radius / dock.funnel_radius
    assert coverage == pytest.approx({"pdua.yaml": 0.50, "pduj.yaml": 0.45}[config], abs=0.01)


@pytest.mark.parametrize("config", sorted(SHIPPED_PORES))
def test_the_two_regimes_funnel_balls_are_not_the_same_ball(config):
    # They were identical once, which was PduA's ball used for PduJ's 4 A wider funnel. Asserted per
    # regime against the written-out values so neither can drift back to the other's.
    dock = load_config(CONFIGS / config).docking
    expected = {"pdua.yaml": (8.0, 9.0), "pduj.yaml": (9.0, 10.0)}[config]
    assert (dock.funnel_restraint_radius, dock.funnel_restraint_offset) == expected


@pytest.mark.parametrize("config", sorted(SHIPPED_PORES))
def test_where_each_regimes_funnel_lysine_sits_relative_to_its_ball_is_reported(config):
    """A measurement of the shipped balls, not a constraint on them.

    The funnel lysine's side-chain tip need not be inside the ball: the lysine charges the volume the
    ligand is held in. On PduJ it CANNOT be inside - an axis-centred ball containing (12.08, +4.65)
    while keeping its lowest point above the mid-plane needs a radius of at least 19.65 A, which is
    the whole funnel and so no restraint at all. The arithmetic for that bound is asserted below, so
    the impossibility is pinned rather than asserted in prose.

    This test exists so that a future change to either ball surfaces its effect on this property
    instead of hiding it: the distances are pinned to 0.01 A.
    """
    dock = load_config(CONFIGS / config).docking
    r, t = LYSINE_NZ[config]
    reach = math.hypot(r, dock.funnel_restraint_offset - t)
    expected = {"pdua.yaml": 9.72, "pduj.yaml": 13.21}[config]
    assert reach == pytest.approx(expected, abs=0.01)
    # At the sizes the solvent criterion gives, BOTH lysines fall outside, by 1.72 and 4.21 A. Real
    # margins, so both are asserted; an earlier larger ball put PduA's 0.07 A inside, which was a
    # coincidence of two rounded measurements and was deliberately not asserted.
    assert reach > dock.funnel_restraint_radius
    assert reach - dock.funnel_restraint_radius == pytest.approx(
        {"pdua.yaml": 1.72, "pduj.yaml": 4.21}[config], abs=0.01)
    if config == "pduj.yaml":
        # What "contains (r, t) and keeps the lowest point `clear` above the mid-plane" forces: with
        # the centre at rho + clear, r^2 + (rho - (t - clear))^2 <= rho^2, so with d = t - clear,
        # rho >= (r^2 + d^2) / (2 d). Even at the barest 0.5 A clearance that is 19.65 A, wider than
        # the funnel itself; at the clearance these configs actually use it is 21.82 A.
        def needed(clear):
            d = t - clear
            return (r * r + d * d) / (2 * d)

        assert needed(0.5) == pytest.approx(19.66, abs=0.01)
        assert needed(MID_PLANE_CLEARANCE) == pytest.approx(21.82, abs=0.01)
        # At the clearance these configs use it is wider than the funnel, so containment is
        # impossible. At the barest 0.5 A it just fits - 19.66 of a 20.0 A funnel - which is the
        # sharper statement: a ball containing this lysine is not geometrically impossible, it is
        # 98% of the funnel's own radius and confines the ligand to nothing.
        assert needed(MID_PLANE_CLEARANCE) > dock.funnel_radius
        assert needed(0.5) / dock.funnel_radius > 0.98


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


# ── load-time sanity on the docking numbers (parked P2) ───────────────────────
# Each of these already failed, but late: `constraint_stdev` and `constraint_distance` inside
# `add_pore_constraints`, `n_trajectories` inside `trajectory_seeds`, a bare-string `ligands` inside
# `_ligands_of`. Late means after the prepared assembly and a cached pose have been loaded, and for
# the string case it means a message naming `['1', '2', 'P', 'D']`. The reader these matter to is
# writing their first config for their own shell protein.

def _tier(base, name, key, value):
    tiers = {**base["docking"]["tiers"]}
    tiers[name] = {**tiers[name], key: value}
    return _mut(base, "docking", "tiers", tiers)


@pytest.mark.parametrize("key", ["constraint_distance", "constraint_stdev"])
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_a_restraint_with_no_width_or_no_target_distance_is_refused_at_load(tmp_path, key, value):
    with pytest.raises(ConfigError, match=f"docking.{key} must be positive"):
        load_config(_write(tmp_path, _mut(MINIMAL, "docking", key, value)))


def test_a_docking_block_with_no_tiers_at_all_is_refused_at_load(tmp_path):
    """An EMPTY tier is legitimate and stays legitimate; no tier at all is not.

    Both halves asserted, because a check written as "tiers must be non-empty and so must each
    tier" would take the shipped configs' empty `screen` with it -- and design 9 turns on that
    distinction: under the pore scope `selected_minus_pore` resolves to nothing and the screen tier
    is kept, empty.
    """
    with pytest.raises(ConfigError, match="at least one tier"):
        load_config(_write(tmp_path, _mut(MINIMAL, "docking", "tiers", {})))
    kept = load_config(_write(tmp_path, MINIMAL))
    assert set(kept.docking.tiers) == {"primary", "screen"}


@pytest.mark.parametrize("value", [0, -5])
def test_a_tier_that_would_sample_nothing_is_refused_at_load(tmp_path, value):
    with pytest.raises(ConfigError, match="n_trajectories must be at least 1"):
        load_config(_write(tmp_path, _tier(MINIMAL, "screen", "n_trajectories", value)))


def test_a_bare_string_ligands_that_is_not_all_is_refused_with_the_list_spelled_out(tmp_path):
    """`ligands: 12PD` for `ligands: [12PD]` is the mistake, and the message has to name the fix.

    Without this the string reaches `_ligands_of`, which iterates it character by character and
    reports `tier ligand(s) ['1', '2', 'P', 'D'] are not configured ligands`.
    """
    with pytest.raises(ConfigError, match=r"not a ligand list") as e:
        load_config(_write(tmp_path, _tier(MINIMAL, "screen", "ligands", "12PD")))
    assert "[12PD]" in str(e.value)
    # "all" is the one string that is not a list, and it still loads
    assert load_config(_write(tmp_path, _tier(MINIMAL, "screen", "ligands", "all"))
                       ).docking.tiers["screen"].ligands == "all"
    # and so does a real one-element list, so the check is not refusing the correct spelling
    assert load_config(_write(tmp_path, _tier(MINIMAL, "screen", "ligands", ["12PD"]))
                       ).docking.tiers["screen"].ligands == ["12PD"]
