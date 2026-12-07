"""The historical bug, pinned: a filter that admits nearly everything is not a filter."""
from __future__ import annotations

import pytest

from bmcpore.config import TargetsCfg
from bmcpore.targets import VacuousFilterError, select_targets

from .test_targets import make_df


def _df_where_fraction_admitted(frac: float, n: int = 94):
    """``n`` positions of which ``round(frac * n)`` pass the gap filter (the rest are 90% gaps)."""
    n_pass = round(frac * n)
    return make_df(n, gaps={r: 0.9 for r in range(n_pass + 1, n + 1)})


def test_vacuous_filter_error_is_a_value_error():
    assert issubclass(VacuousFilterError, ValueError)


def test_vacuous_filter_raises_at_the_real_979_percent_case():
    df = _df_where_fraction_admitted(0.979)  # 92 of 94, the 0.20 threshold on the pseudo-MSA
    with pytest.raises(VacuousFilterError, match="97.9"):
        select_targets(df, TargetsCfg(selection="quantile", quantile=0.0, max_admitted_fraction=0.90))


def test_the_message_names_the_limit_and_the_remedy():
    df = _df_where_fraction_admitted(0.979)
    with pytest.raises(VacuousFilterError) as e:
        select_targets(df, TargetsCfg("quantile", 0.0, 0.90))
    msg = str(e.value)
    assert "90.0%" in msg and "92 of 94" in msg and "quantile" in msg


def test_admitting_exactly_the_limit_is_allowed_exceeding_it_is_not():
    df = make_df(10)
    _, meta = select_targets(df, TargetsCfg("quantile", 0.1, 0.90))  # 9 of 10 == 0.90
    assert meta["admitted_fraction"] == 0.9
    with pytest.raises(VacuousFilterError):
        select_targets(df, TargetsCfg("quantile", 0.0, 0.90))  # 10 of 10 > 0.90


def test_zero_selected_positions_raises_not_empty_csv():
    with pytest.raises(VacuousFilterError, match="selected 0"):
        select_targets(make_df(50), TargetsCfg(selection="quantile", quantile=1.0, max_admitted_fraction=0.90))


def test_a_quantile_that_rounds_to_zero_positions_also_raises():
    # 1 - 0.99 of 50 positions is 0.5 of a position: floors to zero
    with pytest.raises(VacuousFilterError, match="selected 0"):
        select_targets(make_df(50), TargetsCfg("quantile", 0.99, 0.90))


def test_everything_failing_the_gap_filter_raises_rather_than_returning_empty():
    df = make_df(20, gaps={r: 0.9 for r in range(1, 21)})
    with pytest.raises(VacuousFilterError, match="selected 0"):
        select_targets(df, TargetsCfg("quantile", 0.5, 0.90))


def test_the_shipped_quantile_on_a_well_formed_table_does_not_raise():
    sel, meta = select_targets(make_df(94), TargetsCfg("quantile", 0.55, 0.90))
    assert len(sel) == meta["n_admitted"] == 42
