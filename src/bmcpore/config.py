"""Regime configuration: one frozen dataclass graph, validated against its declared fields."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml


class ConfigError(ValueError):
    """Raised for unknown, missing, or malformed configuration keys."""


@dataclass(frozen=True)
class ProteinCfg:
    name: str
    uniprot: str
    uniref_cluster: str | None
    uniref_divergence_identity: float
    length: int


@dataclass(frozen=True)
class BackMutationCfg:
    """Revert a crystallised mutation to wild type (YAML keys: position, from, to)."""

    position: int
    from_aa: str = field(metadata={"key": "from"})
    to_aa: str = field(metadata={"key": "to"})


@dataclass(frozen=True)
class StructureCfg:
    pdb_id: str
    n_chains: int
    back_mutations: list[BackMutationCfg] = field(default_factory=list)


# Above this many sequences MUSCLE 5 switches from the accurate `-align` (PPP) to the approximate
# `-super5`. It must exceed the committed 1,082-sequence PduA set: at 1000 that set silently got
# `-super5` and a different, plausible-looking alignment (215 columns instead of 226).
DEFAULT_SUPER5_ABOVE = 5000


@dataclass(frozen=True)
class AlignmentCfg:
    aligner: str | None
    allow_pairwise_fallback: bool
    super5_above: int = DEFAULT_SUPER5_ABOVE


@dataclass(frozen=True)
class ConservationCfg:
    gap_threshold: float
    # Below this many aligned sequences, per-column Shannon entropy over 20 states is not
    # trustworthy. Stage 01 (homolog fetch) warns; stage 03 (conservation) flags rows with `low_n`. Neither refuses.
    min_sequences: int = 100


@dataclass(frozen=True)
class TargetsCfg:
    selection: str
    quantile: float
    max_admitted_fraction: float


@dataclass(frozen=True)
class RosettaCfg:
    score_function: str
    repack_radius: float
    # Independent repack/minimise trials per variant; the lowest-scoring one is kept.
    n_trials: int = 20
    # Minimise backbone as well as side chains after repacking each variant.
    backbone_minimization: bool = True
    # A variant whose fa_rep exceeds the wild type's by more than this fraction is classed as a clash.
    clash_fa_rep_fraction: float = 0.5
    # Base random seed, so a rerun reproduces the same trajectories.
    seed: int = 2026


@dataclass(frozen=True)
class LigandCfg:
    name: str
    cid: int


@dataclass(frozen=True)
class SymmetryCfg:
    # Chains related by the assembly's symmetry; every one is mutated together so the assembly stays symmetric.
    equivalent_chains: list[str]


# The closed set of `docking.tiers.*.positions` values; load_config rejects anything else.
TIER_POSITION_SETS = ("pore", "selected", "selected_minus_pore", "all")

# The closed set of `docking.mode` values; load_config rejects anything else. One mode per question
# (design 5.3): `pore` restrains the ligand toward the pore residues, `funnel` holds it in the funnel on
# the concave face, `unconstrained` restrains it not at all. `bmcpore.rosetta.docking.DockMode` is the
# same set as a type, and a test pins the two together.
DOCK_MODES = ("pore", "funnel", "unconstrained")


@dataclass(frozen=True)
class TierCfg:
    positions: str                 # one of TIER_POSITION_SETS
    ligands: str | list[str]       # "all" or an explicit list of ligand names
    n_trajectories: int
    # Which question THIS tier asks: one of DOCK_MODES, or `None` to take `DockingCfg.mode`.
    #
    # Per tier and not only per regime, because the three modes have different sampling needs: with no
    # restraint the unconstrained mode must find a site by searching, so it needs far more trajectories
    # per variant than the pore mode (design 5.3). A single regime-wide mode would force a campaign to
    # ask one question, and a per-tier LIST of sites would make every site on a tier share that tier's
    # one trajectory budget - which is the whole reason the unconstrained mode is a tier of its own.
    # One site per tier, with its own depth, is what expresses that.
    #
    # `None` rather than a default of "pore": `None` means "whatever the regime asks", so a config that
    # sets `docking.mode` and no tier sites still asks one question everywhere, as it did before tiers
    # could carry a site. `assign_tiers` resolves `None` to `DockingCfg.mode` BEFORE deciding who owns a
    # position, so two site-less tiers over one position still collide, as they always have.
    site: str | None = None


@dataclass(frozen=True)
class DockingCfg:
    # The residues the docked ligand is restrained toward, EXPANDED: every residue from the first to the last
    # of the YAML `pore_constraint_range: [start, end]`, inclusive (so [37, 41] is stored as 37, 38, 39, 40, 41).
    # `load_config` does the expansion once; nothing downstream sees the raw pair. A DockingCfg built directly
    # (as tests do) must be given the expanded list. Its own key, not `pore_positions` (the scanned set): a
    # regime may anchor the restraint on residues other than the ones it scans.
    pore_constraint_residues: list[int] = field(metadata={"key": "pore_constraint_range"})
    constraint_distance: float
    constraint_stdev: float
    constraint_weight: float
    translation_range: float
    rotation_range: float
    mc_kt: float
    tiers: dict[str, TierCfg]
    promote: bool
    # Which question the docking asks: one of DOCK_MODES. Defaulted rather than required so that a
    # config written before the funnel and unconstrained modes existed still loads, and loads as what
    # it meant: the pore-restrained run.
    mode: str = "pore"
    # How far out the funnel reaches on THIS regime's structure, in angstroms from the axis. It is
    # per-regime and the two regimes differ (see each config file). Two things read it and neither
    # restrains anything with it: `concave_face` places its radial bands against it, so the face is
    # measured over the funnel rather than over the lateral tiling edge, and a docked pose is
    # classified by whether it lies within it. The region the funnel restraint actually holds the
    # ligand in is the next two keys, which are deliberately separate: a reader who sets this and gets
    # a different amount of confinement is the silent mismatch those keys exist to prevent.
    # The default measures NOTHING and bounds nothing: no structure's funnel is 18 A. It exists only
    # so a config written before this key still loads, and it sits between the two regimes' measured
    # values rather than silently handing one regime the other's. Every shipped config sets its own.
    funnel_radius: float = 18.0
    # The ball the funnel restraint holds the ligand inside, both in angstroms: its radius, and how
    # far along the concave face its centre sits from the ring's mid-plane. PER REGIME, like
    # `funnel_radius` - see each config file for its own derivation.
    #
    # What the ball is for: covering the funnel MOUTH above the constriction. Axis-centred, lowest
    # point clear of the mid-plane (below which the constriction lies), widest point inside the rim.
    #
    # SIZED BY CRITERION, not by preference: the largest radius, on a 0.5 A grid, whose volume lying
    # ABOVE the structure's highest in-funnel backbone atom is at most 20% - with the centre placed as
    # low as the mid-plane clearance allows, since that is strictly best for the same radius. The
    # fraction is a spherical cap: with the centre at radius + 1.0 the top sits at 2 * radius + 1.0,
    # so a funnel of depth D leaves a cap of height a = 2 * radius + 1.0 - D and a share of
    # a^2 (3 * radius - a) / (4 * radius^3). D is the author's measurement per structure: 13.08 A on
    # 3NGK and 14.19 A on 5D6V, and every percentage quoted in this project comes from those two
    # figures and not from rounded ones.
    #
    # The share is a FLOOR on the solvent, not the solvent fraction: D is the HIGHEST in-funnel
    # backbone atom and the surface dips toward the axis, so more of the ball is solvent than the
    # figure says. Do not tighten the bound as though the figure were exact. Quote the figures (at
    # least about 15% on PduA, 18% on PduJ) rather than a fraction: 15.07% is below a sixth, so "at
    # least a sixth" would be false on the primary regime.
    #
    # Why that criterion and not "no solvent at all": a sphere is the wrong shape for a funnel and no
    # parameter fixes that. A funnel is 13.08-14.19 A deep and 16-20 A wide, so an axis-centred sphere
    # reaching the rim must stand about twice as tall as the funnel. Zero solvent needs radius
    # (D - 1) / 2, which is 6.0-6.6 A and gives up two thirds of the funnel's radial extent. 20% buys
    # back half of it. A cone or a disc would fit properly, and Rosetta cannot express either without
    # a virtual residue on the axis, which would shift every pose index (see
    # `bmcpore.rosetta.docking.funnel_ball`). There is deliberately NO funnel-depth key: the depth is
    # an input to the derivation above, recorded in each config's comment, not a knob, because a knob
    # would imply control over an axial extent the sphere cannot honour.
    #
    # It is NOT required to contain the funnel lysine's side-chain tip, and at these sizes neither
    # regime's lysine is inside. The lysine charges the volume the ligand is held in; where it falls
    # is a reported property (the tests measure it), not a constraint.
    #
    # `load_config` refuses a ball that crosses the mid-plane or passes the rim; those two are the
    # hard limits and everything above is a policy on top of them.
    funnel_restraint_radius: float = 8.0
    funnel_restraint_offset: float = 9.0


@dataclass(frozen=True)
class RegimeConfig:
    regime: str
    protein: ProteinCfg
    structure: StructureCfg
    pore_positions: list[int]
    # The one coevolution claim under test: the two reference positions whose APC-corrected MI stage 05 records.
    # Not derived from `pore_positions` (the scanned set); see `_validate_pair`.
    hypothesis_pair: list[int]
    alignment: AlignmentCfg
    conservation: ConservationCfg
    targets: TargetsCfg
    rosetta: RosettaCfg
    ligands: list[LigandCfg]
    symmetry: SymmetryCfg
    docking: DockingCfg


@dataclass(frozen=True)
class StageResult:
    """Returned by every pipeline stage's ``run()``."""

    stage: str
    outputs: list[Path] = field(default_factory=list)
    skipped: bool = False
    meta: dict = field(default_factory=dict)


def _build(cls: type, data: Any, path: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'}: expected a mapping, got {type(data).__name__}")
    hints = get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    prefix = f"{path}." if path else ""
    keymap = {f.metadata.get("key", n): n for n, f in fields.items()}
    for key in data:
        if key not in keymap:
            raise ConfigError(f"unknown key: {prefix}{key}")
    kwargs = {}
    for name, f in fields.items():
        required = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        key = f.metadata.get("key", name)
        if key not in data:
            if required:
                raise ConfigError(f"missing required key: {prefix}{key}")
            continue
        kwargs[name] = _convert(hints[name], data[key], f"{prefix}{key}")
    return cls(**kwargs)


# Config values containing this are rejected: it marks a machine-specific absolute path.
_HOME_MARKER = "/Users/"


def _convert(tp: Any, value: Any, path: str) -> Any:
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, path)
    if value is None:
        if type(None) in get_args(tp):
            return None
        raise ConfigError(f"{path}: null not allowed")
    if get_origin(tp) is list:
        if not isinstance(value, list):
            raise ConfigError(f"{path}: expected a list")
        (inner,) = get_args(tp)
        return [_convert(inner, v, f"{path}[{i}]") for i, v in enumerate(value)]
    if get_origin(tp) is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping")
        key_tp, val_tp = get_args(tp)
        for k in value:
            _convert(key_tp, k, f"{path}.{k}")
        return {k: _convert(val_tp, v, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, list):
        # A union with a list arm (e.g. `str | list[str]`) takes the list arm for list values.
        (list_arm,) = [t for t in get_args(tp) if get_origin(t) is list] or [None]
        if list_arm is not None:
            return _convert(list_arm, value, path)
    scalars = [t for t in (get_args(tp) or (tp,)) if t is not type(None) and get_origin(t) is None]
    for t in scalars:
        if _is_instance(value, t):
            break
    else:
        names = " or ".join(t.__name__ for t in scalars)
        raise ConfigError(f"{path}: expected {names}, got {type(value).__name__} ({value!r})")
    if isinstance(value, str) and _HOME_MARKER in value:
        raise ConfigError(f"{path}: absolute path containing {_HOME_MARKER} is not allowed")
    return value


def _is_instance(value: Any, t: type) -> bool:
    """Strict scalar check: bool is never an int/float; int is acceptable for float."""
    if t is bool:
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if t is float:
        return isinstance(value, (int, float))
    return isinstance(value, t)


def load_config(path: Path | str) -> RegimeConfig:
    """Load and validate a regime YAML file."""
    with open(path) as fh:
        data = yaml.safe_load(fh)
    cfg = _build(RegimeConfig, data, "")
    _validate(cfg)
    _validate_pair(cfg)
    return _expand_pore_anchor(cfg)


def _expand_pore_anchor(cfg: RegimeConfig) -> RegimeConfig:
    """Check the `pore_constraint_range` pair and replace it with the residues it spans, inclusive.

    A range that does not cover the scanned pore is an error, not a warning. This key was off by one for
    the whole project and nothing noticed, because a restraint on the wrong residues still docks and still
    scores. A warning would be one more line in a long log; a restraint that silently misses the pore
    invalidates every docking result it touches. A regime that really wants an anchor away from the pore
    is a deliberate, reviewed change: it relaxes this check in the same commit and says why.
    """
    raw = cfg.docking.pore_constraint_residues
    where = f"{cfg.regime}: docking.pore_constraint_range {raw!r}"
    if len(raw) != 2:
        raise ConfigError(f"{where} must be exactly two residues [start, end], got {len(raw)}")
    start, end = raw
    if start > end:
        raise ConfigError(f"{where} is reversed: start {start} is above end {end}")
    if start < 1 or end > cfg.protein.length:
        raise ConfigError(f"{where} lies outside the reference, residues 1-{cfg.protein.length}")
    pore = cfg.pore_positions
    if not (start <= min(pore) and end >= max(pore)):
        raise ConfigError(
            f"{where} does not cover pore_positions {pore!r} (span {min(pore)}-{max(pore)}): "
            "the restraint would miss part of the pore"
        )
    return dataclasses.replace(
        cfg, docking=dataclasses.replace(cfg.docking, pore_constraint_residues=list(range(start, end + 1)))
    )


def _validate_pair(cfg: RegimeConfig) -> None:
    """`hypothesis_pair` is two distinct positions inside the reference.

    It need not be a subset of `pore_positions`: the project's claim is about sequence "at and upstream of"
    the pore, so a pair that couples a pore residue to an upstream one is a legitimate hypothesis, and
    requiring a subset would forbid it. What is required is that both positions exist in this regime's
    reference, because a position past its end can never be measured.
    """
    pair = cfg.hypothesis_pair
    where = f"{cfg.regime}: hypothesis_pair {pair!r}"
    if len(pair) != 2:
        raise ConfigError(f"{where} must be exactly two positions, got {len(pair)}")
    if pair[0] == pair[1]:
        raise ConfigError(f"{where} names one position twice; a coevolution pair needs two")
    for pos in pair:
        if not 1 <= pos <= cfg.protein.length:
            raise ConfigError(f"{where}: position {pos} is not in the reference, residues 1-{cfg.protein.length}")


def _validate_funnel_ball(cfg: RegimeConfig) -> None:
    """The funnel restraint's ball must sit inside the funnel it claims to search.

    Two geometric requirements, both about the thing the funnel mode exists to distinguish. The ball
    must not reach down through the ring's mid-plane, below which is the constriction, so its centre
    has to stand further off the mid-plane than its own radius; and it must not reach out past the
    funnel rim, so its radius cannot exceed `funnel_radius`.

    What is NOT checked here, and is not checked anywhere: that the ball contains the funnel throat or
    the funnel lysine. That was once a requirement and is no longer one - at the shipped sizes NEITHER
    regime's lysine is inside its ball, and on PduJ containing it is impossible (it would need a radius
    of 21.8 A inside a 20 A funnel). `tests/test_config.py` REPORTS where each lysine falls, pinning
    the distances so that a resize surfaces its effect; it does not require containment, and no edit is
    blocked by it. Said plainly because the previous wording here promised a check that had already
    been removed, which is worse than the gap: it tells the next reader not to add one.

    Also not checked here: the share of the ball's volume sitting above the structure, which is the
    criterion the shipped radii were chosen by. That needs each structure's funnel depth, which is
    deliberately not a config key (see `DockingCfg.funnel_restraint_radius`), so it is pinned in the
    config tests from the depths recorded there rather than enforced at load time.
    """
    d = cfg.docking
    where = f"{cfg.regime}: docking.funnel_restraint_radius {d.funnel_restraint_radius}"
    if not d.funnel_restraint_radius > 0:
        raise ConfigError(f"{where} must be positive to restrain the ligand to anything")
    if not d.funnel_restraint_offset > d.funnel_restraint_radius:
        raise ConfigError(
            f"{where} with offset {d.funnel_restraint_offset} reaches through the ring's mid-plane: "
            "the restraint would be free of charge in the constriction, which is the pore mode's "
            "question and not the funnel's. The offset must exceed the radius."
        )
    if d.funnel_restraint_radius > d.funnel_radius:
        raise ConfigError(
            f"{where} reaches past the funnel rim at {d.funnel_radius}: the restraint would be free "
            "of charge outside the funnel it claims to search"
        )


def _validate(cfg: RegimeConfig) -> None:
    if not cfg.pore_positions:
        raise ConfigError(f"{cfg.regime}: pore_positions must name at least one position; "
                          "an empty pore leaves nothing to scan, restrain or dock")
    chains = cfg.symmetry.equivalent_chains
    if not chains or len(set(chains)) != len(chains):
        raise ConfigError(f"symmetry.equivalent_chains: must be non-empty and unique, got {chains!r}")
    if cfg.docking.mode not in DOCK_MODES:
        raise ConfigError(
            f"{cfg.regime}: docking.mode {cfg.docking.mode!r} is not one of {list(DOCK_MODES)}"
        )
    if not cfg.docking.funnel_radius > 0:
        raise ConfigError(
            f"{cfg.regime}: docking.funnel_radius must be positive to bound a funnel, got "
            f"{cfg.docking.funnel_radius}"
        )
    _validate_funnel_ball(cfg)
    # Load-time sanity on the docking numbers. Each of these already failed, loudly, but LATE: the
    # stdev and the distance raise inside `add_pore_constraints` and the trajectory count inside
    # `trajectory_seeds`, which is after the prepared assembly and a cached pose have been loaded.
    # The target reader is writing their first config for their own shell protein, so these belong
    # at `load_config`.
    for key, value in (("constraint_distance", cfg.docking.constraint_distance),
                       ("constraint_stdev", cfg.docking.constraint_stdev)):
        if not value > 0:
            raise ConfigError(
                f"{cfg.regime}: docking.{key} must be positive, got {value}; a restraint with no "
                f"width or no target distance restrains nothing"
            )
    if not cfg.docking.tiers:
        raise ConfigError(
            f"{cfg.regime}: docking.tiers must name at least one tier; an EMPTY tier is a "
            f"legitimate state, but no tier at all leaves nothing to dock"
        )
    for name, tier in cfg.docking.tiers.items():
        if tier.n_trajectories < 1:
            raise ConfigError(
                f"docking.tiers.{name}.n_trajectories must be at least 1, got "
                f"{tier.n_trajectories}; a tier that samples nothing is a tier that reports nothing"
            )
        # A bare string is "all" and nothing else. Without this a config writing `ligands: 12PD`
        # instead of `ligands: [12PD]` reaches `_ligands_of`, which iterates the string character by
        # character and fails with `tier ligand(s) ['1', '2', 'P', 'D'] are not configured ligands`
        # -- after the expensive setup, and baffling.
        if isinstance(tier.ligands, str) and tier.ligands != "all":
            raise ConfigError(
                f"docking.tiers.{name}.ligands: {tier.ligands!r} is not a ligand list; write "
                f"[{tier.ligands}] for one ligand, or \"all\" for every configured ligand"
            )
        if tier.positions not in TIER_POSITION_SETS:
            raise ConfigError(
                f"docking.tiers.{name}.positions: {tier.positions!r} is not one of {list(TIER_POSITION_SETS)}"
            )
        if tier.site is not None and tier.site not in DOCK_MODES:
            raise ConfigError(
                f"docking.tiers.{name}.site: {tier.site!r} is not one of {list(DOCK_MODES)} "
                f"(omit it to take docking.mode)"
            )
