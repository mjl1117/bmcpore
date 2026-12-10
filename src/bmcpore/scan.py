"""What gets computed: variant enumeration, the two docking tiers, and the promotion rule.

Pure by design: no PyRosetta, no network, no I/O. A mistake here does not produce a wrong energy, it
produces a run that costs several times what it should, or one that never promotes anything.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .config import TIER_POSITION_SETS, DockingCfg
from .conservation import STANDARD_AAS


@dataclass(frozen=True)
class Variant:
    residue_num: int
    ref_aa: str
    mut_aa: str


@dataclass(frozen=True)
class TierPlan:
    """One tier's work order: which positions, against which ligands, at what depth, at which site.

    ``site`` is RESOLVED: the tier's own site if it names one, else the regime's ``DockingCfg.mode``.
    A plan therefore always says which of the three questions its trajectories answer, and no consumer
    has to re-apply the default.
    """

    name: str
    positions: list[int]
    ligands: str | list[str]       # "all" or an explicit list, exactly as the config states it
    n_trajectories: int
    site: str


def enumerate_variants(positions: Sequence[int], ref_aa: Mapping[int, str]) -> list[Variant]:
    """Every substitution at each position, wild type excluded. Duplicate positions are scanned once."""
    variants: list[Variant] = []
    for pos in dict.fromkeys(positions):
        if pos not in ref_aa:
            raise KeyError(f"no wild-type residue known for position {pos}")
        wt = ref_aa[pos]
        if wt not in STANDARD_AAS:  # a list, so membership is per residue, never a substring
            raise ValueError(f"position {pos}: wild type {wt!r} is not one of the 20 standard residues")
        variants.extend(Variant(pos, wt, aa) for aa in STANDARD_AAS if aa != wt)
    return variants


def resolve_positions(name: str, pore: Sequence[int], selected: Sequence[int]) -> list[int]:
    """The sorted, de-duplicated positions a tier's position-set name stands for.

    `pore` is the scanned pore positions (`pore_positions`), never the restraint anchors. `all` is every
    position under consideration, the union of `pore` and `selected`: a docking tier's position set.
    It is NOT stage 08's `all` scope (every standard reference residue present in every chain, ~88),
    which does not go through this function.
    """
    pore_set, selected_set = set(pore), set(selected)
    if name == "pore":
        chosen = pore_set
    elif name == "selected":
        chosen = selected_set
    elif name == "selected_minus_pore":
        chosen = selected_set - pore_set
    elif name == "all":
        chosen = pore_set | selected_set
    else:
        raise ValueError(f"unknown position set {name!r}; expected one of {list(TIER_POSITION_SETS)}")
    return sorted(chosen)


def assign_tiers(cfg: DockingCfg, pore: Sequence[int], selected: Sequence[int]) -> dict[str, TierPlan]:
    """One TierPlan per configured tier, keyed by tier name. A tier with no positions is kept, empty.

    **Ownership is keyed on (position, site), not on position alone.** Docking one position twice at
    the SAME site is paid-for duplication and is refused, exactly as before. Docking it at two
    DIFFERENT sites is not duplication: it is the pore question and the funnel question asked of the
    same variant, which is what design 5.3 is about, and each tier carries its own trajectory budget
    because the modes do not need the same amount of sampling.

    The site a tier is judged on is the RESOLVED one -- ``tier.site`` if it names one, else
    ``cfg.mode``. Resolving before comparing is what keeps the old guard intact and closes the hole a
    raw ``None`` would leave: two tiers that both omit a site resolve to the same mode and collide,
    and a tier naming ``"pore"`` collides with a site-less tier under ``mode: pore`` rather than
    quietly docking the position twice.
    """
    plans: dict[str, TierPlan] = {}
    owner: dict[tuple[int, str], str] = {}
    for name, tier in cfg.tiers.items():
        positions = resolve_positions(tier.positions, pore, selected)
        site = tier.site if tier.site is not None else cfg.mode
        for pos in positions:
            if (pos, site) in owner:
                raise ValueError(f"position {pos} is in both tier {owner[(pos, site)]!r} and tier "
                                 f"{name!r}, both at site {site!r}")
            owner[(pos, site)] = name
        plans[name] = TierPlan(name, positions, tier.ligands, tier.n_trajectories, site)
    return plans


def should_promote(wt_dg: float, variant_dgs: Sequence[float], trial_spread: float) -> bool:
    """Whether a screened position has earned redocking at primary depth.

    True when the largest |variant - wild type| strictly exceeds the screen's own measured trial spread.
    There is no effect-size constant: the noise floor is what was measured. NaN anywhere is "no data" and
    never promotes. A spread of exactly 0.0 is a real measured zero, so any nonzero effect promotes;
    see `spread_is_degenerate` for how a caller notices that.
    """
    if math.isnan(trial_spread) or math.isnan(wt_dg):
        return False
    if trial_spread < 0:
        raise ValueError(f"trial_spread {trial_spread} is negative; a spread is max minus min")
    effects = [abs(dg - wt_dg) for dg in variant_dgs if not math.isnan(dg)]
    if not effects:
        return False
    return max(effects) > trial_spread


def spread_is_degenerate(trial_spread: float) -> bool:
    """True when the trials were all identical (spread exactly 0.0), i.e. the protocol is not sampling.

    Promotion against such a spread is arithmetically correct but promotes on any difference at all, so a
    caller should surface it rather than pay for it silently. NaN is "no data", not degenerate.
    """
    return trial_spread == 0.0
