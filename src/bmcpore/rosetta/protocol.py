"""The scoring protocol and the classifiers that read a scored variant.

Pure: nothing here imports PyRosetta. The PyRosetta-dependent modules are parameterised by
``ScoreProtocol`` and return ``VariantScore``, so this vocabulary stays testable without a licence.
"""
from __future__ import annotations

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

    An absent fa_rep (NaN) is not evidence of a clash: every ordered comparison with NaN is False,
    so the comparison below returns False for it.
    """
    return score.fa_rep > threshold * abs(score.total)


def trial_spread(trials: Sequence[float]) -> float:
    """Spread (max minus min) across independent trials.

    One trial cannot measure convergence, so it returns NaN ("no data") rather than 0.0,
    which would read as a measured perfect agreement.
    """
    if len(trials) == 1:
        return float("nan")
    return max(trials) - min(trials)
