"""Choose which reference positions get a saturation-mutagenesis scan, by rank.

There is deliberately no absolute mutability threshold here. The notebook admitted positions with
``mutability >= 0.20``; that number was calibrated on the pairwise pseudo-MSA, where it admitted
92 of 94 positions (97.9%), and on a real MUSCLE alignment the same cut admits 43 of 94. A threshold
is a statement about one alignment's scale; a rank is not. Ranking survives a change of aligner
(top-10 overlap 9/10), so selection takes the top ``(1 - quantile)`` fraction by mutability.

What the quantile means: it fixes *how many* positions are scanned. That is a compute-budget
decision, not a measurement, and no distribution can calibrate it.

NaN means "no data" and is never treated as 0.0 (perfectly conserved): an unobserved position is
excluded from the pool before ranking, so it cannot be selected and does not dilute the quantile.
"""
from __future__ import annotations

import math

import pandas as pd

from bmcpore.config import TargetsCfg

DEFAULT_GAP_THRESHOLD = 0.5


class VacuousFilterError(ValueError):
    """The selection admitted (almost) everything, or nothing, so it selects no targets in any useful sense."""


def _count(quantile: float, n_pool: int) -> int:
    """How many of ``n_pool`` positions the top ``1 - quantile`` fraction is.

    ``(1 - 0.9) * 10`` is ``0.9999999999999998`` in IEEE doubles, which would floor to 0; rounding
    to 9 places first removes that noise without changing any intended count.
    """
    return int(math.floor(round((1.0 - quantile) * n_pool, 9)))


def select_targets(
    df: pd.DataFrame, cfg: TargetsCfg, gap_threshold: float = DEFAULT_GAP_THRESHOLD
) -> tuple[pd.DataFrame, dict]:
    """Select the most mutable positions among those with usable data.

    Parameters
    ----------
    df
        A :func:`bmcpore.conservation.conservation_table` frame (indexed by residue number).
    cfg
        ``selection`` must be ``"quantile"``; ``quantile`` is the fraction of the eligible pool
        left out (0.55 keeps the top 45%); ``max_admitted_fraction`` is the vacuity limit.
    gap_threshold
        Positions with ``gap_fraction >= gap_threshold`` are ineligible.

    Eligible means: gap fraction below the threshold, ``observed``, a finite mutability, and (when
    the column is present) a standard reference residue. Eligible positions are ranked by
    mutability, descending, ties broken by residue number, so the result never depends on row order.

    ``observed`` is not redundant with ``ref_standard``. ``ref_standard`` is optional, so on a table
    without it ``observed`` is the only guard; and ``observed=False`` beside a finite mutability is
    exactly the shape of a stale or hand-edited ``conservation.csv``, where the two columns no
    longer agree.

    Returns
    -------
    ``(selected, meta)``: the selected rows in residue order, and ``{selection, quantile,
    n_admitted, n_total, admitted_fraction}`` plus ``n_eligible`` and the two limits applied.

    ``n_admitted`` is named for the historical absolute cut, which *admitted* positions scoring
    above 0.20; under rank selection it is simply how many positions were selected, and
    ``admitted_fraction`` is ``n_admitted / n_total``. ``max_admitted_fraction`` is a tombstone for
    that bug rather than a live check: ``n_admitted <= floor((1 - quantile) * n_eligible)``, so
    ``admitted_fraction`` cannot exceed ``1 - quantile`` and the 0.90 limit cannot fire at all for
    ``quantile >= 0.10``. It is kept deliberately, so that lowering the quantile towards 0 cannot
    quietly reinstate a selection that keeps nearly everything.

    Raises
    ------
    ValueError
        Unknown ``selection``, or ``quantile`` outside [0, 1].
    VacuousFilterError
        Nothing was selected, or the admitted fraction of ``n_total`` exceeds
        ``cfg.max_admitted_fraction``.
    """
    if cfg.selection != "quantile":
        raise ValueError(f"unknown targets.selection {cfg.selection!r}; only 'quantile' is implemented")
    q = cfg.quantile
    if not (0.0 <= q <= 1.0):  # also False for NaN
        raise ValueError(f"targets.quantile must be within [0, 1], got {q!r}")

    mutability = df["mutability"]
    eligible = (df["gap_fraction"] < gap_threshold) & df["observed"].astype(bool) & mutability.notna()
    if "ref_standard" in df.columns:
        eligible &= df["ref_standard"].astype(bool)
    pool = df[eligible]

    n_total = len(df)
    n_pick = _count(q, len(pool))
    ranked = pool.assign(_rank_key=-pool["mutability"], _resnum=pool.index).sort_values(
        ["_rank_key", "_resnum"], kind="stable"
    )
    selected = ranked.head(n_pick).drop(columns=["_rank_key", "_resnum"]).sort_index()

    n_admitted = len(selected)
    fraction = n_admitted / n_total if n_total else 0.0
    meta = {
        "selection": cfg.selection,
        "quantile": q,
        "n_admitted": n_admitted,
        "n_total": n_total,
        "admitted_fraction": fraction,
        "n_eligible": len(pool),
        "gap_threshold": gap_threshold,
        "max_admitted_fraction": cfg.max_admitted_fraction,
    }
    if n_admitted == 0:
        raise VacuousFilterError(
            f"selected 0 of {n_total} positions (quantile {q}, {len(pool)} eligible after the gap "
            f"filter below {gap_threshold} and the observed/standard-residue checks); "
            "an empty target list would silently feed nothing to the scan"
        )
    if fraction > cfg.max_admitted_fraction:
        raise VacuousFilterError(
            f"the filter admitted {n_admitted} of {n_total} positions ({fraction:.1%}), above the "
            f"{cfg.max_admitted_fraction:.1%} limit (targets.max_admitted_fraction); a selection "
            f"that keeps nearly everything is not a selection. Raise targets.quantile (now {q})."
        )
    return selected, meta
