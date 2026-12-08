"""Rank-based SSM target selection (spec section 5, second consequence: no absolute threshold)."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bmcpore.config import TargetsCfg
from bmcpore.targets import VacuousFilterError, select_targets

ROOT = Path(__file__).resolve().parents[1]
CFG = TargetsCfg(selection="quantile", quantile=0.50, max_admitted_fraction=0.90)


def make_df(n=50, gaps=None, unobserved=(), nonstandard=()) -> pd.DataFrame:
    """``n`` positions, distinct mutabilities in a scrambled (non-monotone) row order."""
    nums = np.arange(1, n + 1)
    mut = ((nums * 37) % n + 0.5) / n  # a permutation of (i + 0.5)/n: distinct, in (0, 1)
    df = pd.DataFrame(
        {
            "ref_aa": "A",
            "msa_col": nums - 1,
            "n_sequences": 1000,
            "gap_fraction": 0.1,
            "n_aa_types": 5,
            "mutability": mut,
            "conservation": 1.0 - mut,
            "observed": True,
            "ref_standard": True,
        },
        index=pd.Index(nums, name="residue_num"),
    )
    for r, g in (gaps or {}).items():
        df.loc[r, "gap_fraction"] = g
    for r in unobserved:
        df.loc[r, ["n_sequences", "n_aa_types", "observed", "ref_standard"]] = [0, 0, False, False]
        df.loc[r, ["mutability", "conservation"]] = np.nan
    for r in nonstandard:
        df.loc[r, "ref_standard"] = False
    df["observed"] = df["observed"].astype(bool)
    df["ref_standard"] = df["ref_standard"].astype(bool)
    return df


def test_selection_is_by_quantile_and_respects_gap_filter():
    df = make_df(50)
    top = df["mutability"].nlargest(5).index  # the five most mutable positions...
    for r in top:
        df.loc[r, "gap_fraction"] = 0.60      # ...are mostly gaps, so they must be filtered out
    sel, meta = select_targets(df, CFG)
    assert meta["selection"] == "quantile"
    assert all(sel["gap_fraction"] < 0.50)
    assert not set(top) & set(sel.index)


def test_gap_filter_is_strict_at_the_threshold():
    df = make_df(50, gaps={1: 0.5})
    sel, _ = select_targets(df, TargetsCfg("quantile", 0.0, 1.0), gap_threshold=0.5)
    assert 1 not in sel.index


def test_gap_threshold_is_a_parameter_not_a_constant():
    df = make_df(50, gaps={1: 0.5})
    sel, _ = select_targets(df, TargetsCfg("quantile", 0.0, 1.0), gap_threshold=0.6)
    assert 1 in sel.index


def test_quantile_selection_is_scale_invariant():
    # multiplying every mutability by 2.27 (the measured pseudo/real ratio)
    # must not change which positions are selected
    df = make_df(50)
    scaled = df.assign(mutability=df["mutability"] * 2.27)
    a, _ = select_targets(df, CFG)
    b, _ = select_targets(scaled, CFG)
    assert set(a.index) == set(b.index)
    assert b["mutability"].max() > 1.0  # the scaling really changed the values


def test_selection_does_not_depend_on_input_row_order():
    df = make_df(50)
    a, _ = select_targets(df, CFG)
    b, _ = select_targets(df.sample(frac=1.0, random_state=3), CFG)
    assert list(a.index) == list(b.index)


def test_ties_at_the_cut_are_broken_by_residue_number_not_row_order():
    df = make_df(10)
    df["mutability"] = 0.5  # every position tied
    cfg = TargetsCfg("quantile", 0.7, 1.0)  # 3 of 10
    a, _ = select_targets(df, cfg)
    b, _ = select_targets(df.iloc[::-1], cfg)
    assert list(a.index) == list(b.index) == [1, 2, 3]


def test_the_most_mutable_positions_are_the_ones_selected():
    df = make_df(50)
    sel, meta = select_targets(df, CFG)
    assert meta["n_admitted"] == 25
    assert sel["mutability"].min() >= df.drop(sel.index)["mutability"].max()


def test_exact_count_at_the_shipped_quantile_is_42_of_94():
    df = make_df(94)
    _, meta = select_targets(df, TargetsCfg("quantile", 0.55, 0.90))
    assert meta["n_admitted"] == 42 and meta["n_total"] == 94


def test_float_noise_in_one_minus_quantile_does_not_lose_a_position():
    # (1 - 0.9) * 10 == 0.9999999999999998 in IEEE doubles; the intended answer is 1
    _, meta = select_targets(make_df(10), TargetsCfg("quantile", 0.9, 1.0))
    assert meta["n_admitted"] == 1


def test_meta_records_admitted_fraction():
    _, meta = select_targets(make_df(50), CFG)
    assert meta["n_total"] == 50
    assert 0.0 < meta["admitted_fraction"] <= 1.0
    assert meta["admitted_fraction"] == meta["n_admitted"] / meta["n_total"]
    assert meta["quantile"] == 0.50


def test_unobserved_positions_are_never_selected():
    df = make_df(50, unobserved=(7, 8, 9))
    # A stale or hand-edited conservation.csv: observed=False, yet a finite maximal mutability and
    # a standard reference residue. `observed` must be what excludes these rows, so re-arm both of
    # the other two eligibility terms -- otherwise the test passes with `observed` deleted.
    df.loc[[7, 8, 9], "mutability"] = 1.0
    df.loc[[7, 8, 9], "ref_standard"] = True
    assert (df.loc[[7, 8, 9], "gap_fraction"] < 0.5).all()  # the gap term does not exclude them either
    sel, _ = select_targets(df, TargetsCfg("quantile", 0.0, 1.0))
    assert sel["observed"].all()
    assert not {7, 8, 9} & set(sel.index)


def test_observed_is_the_sole_guard_when_there_is_no_ref_standard_column():
    """``ref_standard`` is optional (targets.py applies it only if present); ``observed`` is not."""
    df = make_df(50, unobserved=(7, 8, 9)).drop(columns=["ref_standard"])
    df.loc[[7, 8, 9], "mutability"] = 1.0
    assert "ref_standard" not in df.columns
    sel, meta = select_targets(df, TargetsCfg("quantile", 0.0, 1.0))
    assert not {7, 8, 9} & set(sel.index)
    assert meta["n_eligible"] == 47


def test_nan_is_no_data_not_zero_and_is_not_counted_in_the_pool():
    # Three NaN rows leave a pool of 47. If NaN were read as 0.0 (perfectly conserved) they would
    # stay in the pool and the count would be floor(0.5 * 50) = 25 instead of floor(0.5 * 47) = 23.
    df = make_df(50, unobserved=(7, 8, 9))
    assert df["mutability"].isna().sum() == 3
    _, meta = select_targets(df, CFG)
    assert meta["n_admitted"] == 23
    assert meta["n_total"] == 50


def test_observed_but_nan_mutability_is_also_excluded():
    df = make_df(50)
    df.loc[5, "mutability"] = np.nan  # inconsistent input; observed is still True
    sel, _ = select_targets(df, TargetsCfg("quantile", 0.0, 1.0))
    assert 5 not in sel.index


def test_a_nonstandard_reference_residue_is_never_selected():
    df = make_df(50, nonstandard=(4,))
    sel, _ = select_targets(df, TargetsCfg("quantile", 0.0, 1.0))
    assert 4 not in sel.index and sel["ref_standard"].all()


def test_input_frame_is_not_modified():
    df = make_df(50)
    before = df.copy()
    select_targets(df, CFG)
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("name", ["threshold", "mutability", "Quantile", ""])
def test_only_quantile_selection_exists(name):
    with pytest.raises(ValueError, match="selection"):
        select_targets(make_df(10), TargetsCfg(name, 0.5, 1.0))


@pytest.mark.parametrize("q", [-0.01, 1.01, math.nan])
def test_quantile_outside_unit_interval_is_rejected(q):
    with pytest.raises(ValueError, match="quantile"):
        select_targets(make_df(10), TargetsCfg("quantile", q, 1.0))


# ── the structural "no absolute threshold" check ─────────────────────────────

_ORDERING = (ast.GtE, ast.Gt, ast.LtE, ast.Lt)


def _names_mutability(node: ast.AST) -> bool:
    """True if the expression mentions mutability by name, attribute or string key."""
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and "mutab" in n.id.lower():
            return True
        if isinstance(n, ast.Attribute) and "mutab" in n.attr.lower():
            return True
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and "mutab" in n.value.lower():
            return True
    return False


def _is_numeric_constant(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def _is_mutability_vs_constant(node: ast.Compare) -> bool:
    """An ordering comparison with mutability on one side and a numeric literal on the other.

    Inspects BOTH operands of every adjacent pair and accepts either order, so ``0.2 <= m`` is
    caught as well as ``m >= 0.2``, while ``len(x) >= 3`` and ``m >= cutoff_var`` are not.
    """
    operands = [node.left, *node.comparators]
    for op, left, right in zip(node.ops, operands, operands[1:]):
        if not isinstance(op, _ORDERING):
            continue
        if (_names_mutability(left) and _is_numeric_constant(right)) or (
            _names_mutability(right) and _is_numeric_constant(left)
        ):
            return True
    return False


def _offending(source: str) -> list[int]:
    return [
        n.lineno
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Compare) and _is_mutability_vs_constant(n)
    ]


@pytest.mark.parametrize(
    "src",
    [
        'df["mutability"] >= 0.20',
        "df.mutability >= 0.2",
        "mutability >= 0.2",
        "0.2 <= mutability",
        'row["mutability"] > 0.2',
        "mutability_values < 1",
        'df["mutability"] >= -0.5',
        "a < df.mutability <= 0.9",
    ],
)
def test_helper_flags_a_mutability_threshold(src):
    assert _offending(src) == [1]


@pytest.mark.parametrize(
    "src",
    [
        "len(x) >= 3",
        "gap_fraction < 0.5",
        'df["gap_fraction"] >= 0.2',
        "mutability >= cutoff",
        'df["mutability"] >= df["mutability"].quantile(q)',
        'df["mutability"] == 0.2',
        "n_selected == 0",
        "x >= 0.2 and 'mutability' in cols",
    ],
)
def test_helper_ignores_unrelated_comparisons(src):
    assert _offending(src) == []


def test_threshold_selection_is_not_implemented():
    """No mutability-vs-constant comparison may survive in stage 04 or the selector it calls.

    Walked structurally rather than grepped: the docstring explaining the removal contains the
    expression, so a text search matches itself. ``targets.py`` is covered as well as
    ``s04_select_targets.py`` because the selection logic lives there.
    """
    for rel in ("src/bmcpore/stages/s04_select_targets.py", "src/bmcpore/targets.py"):
        tree = ast.parse((ROOT / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                assert not _is_mutability_vs_constant(node), f"{rel}:{node.lineno}"
