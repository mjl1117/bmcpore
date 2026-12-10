"""The scoring protocol and the classifiers that read a scored variant.

Pure: nothing here imports PyRosetta. The PyRosetta-dependent modules are parameterised by
``ScoreProtocol`` and return ``VariantScore``, so this vocabulary stays testable without a licence.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bmcpore.config import RegimeConfig


@dataclass(frozen=True)
class ScoreProtocol:
    """Every setting that changes a score. Equality and hashing follow its values, so the manifest
    can hash it and two calls given equal protocols are interchangeable."""

    score_function: str
    repack_radius: float
    n_trials: int
    backbone_minimization: bool
    clash_fa_rep_fraction: float
    seed: int

    @classmethod
    def from_config(cls, cfg: RegimeConfig) -> ScoreProtocol:
        r = cfg.rosetta
        return cls(
            score_function=r.score_function,
            repack_radius=r.repack_radius,
            n_trials=r.n_trials,
            backbone_minimization=r.backbone_minimization,
            clash_fa_rep_fraction=r.clash_fa_rep_fraction,
            seed=r.seed,
        )


@dataclass(frozen=True)
class VariantScore:
    """The scored result for one variant: the kept total, its fa_rep term, and every trial's total."""

    total: float
    fa_rep: float
    trials: tuple[float, ...]


def classify_clash(score: VariantScore, threshold: float) -> bool:
    """True when fa_rep exceeds ``threshold`` times the magnitude of the total.

    The total is the variant's own, by decision (owner-confirmed): the question is whether this
    structure's energy is mostly repulsion. Rejected: comparing against the wild type's fa_rep, which
    would flag a substitution for adding repulsion relative to the reference.

    An absent fa_rep (NaN) is not evidence of a clash: every ordered comparison with NaN is False,
    so the comparison below returns False for it.
    """
    return score.fa_rep > threshold * abs(score.total)


def usable_trials(trials: Sequence[float]) -> list[float]:
    """The trials that produced a number, in order. A NaN trial is a failed one and carries no data."""
    return [t for t in trials if not math.isnan(t)]


def trial_spread(trials: Sequence[float]) -> float:
    """Spread (max minus min) across the trials that produced a number.

    A failed (NaN) trial is left out, wherever it sits: the spread of 49 good trials is a real
    measurement of 49 trials, and ``max``/``min`` over a list holding NaN would instead answer by the
    NaN's position (they keep the first element when every comparison is False), understating the
    spread in some orders. Fewer than two usable trials cannot measure convergence, so the answer is
    NaN ("no data"), never 0.0, which would read as a measured perfect agreement. The count the
    spread rests on is ``len(usable_trials(trials))``.
    """
    usable = usable_trials(trials)
    if len(usable) < 2:
        return float("nan")
    return max(usable) - min(usable)
