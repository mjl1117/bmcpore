"""Coevolution by mutual information with APC (module) and stage 05."""
from __future__ import annotations

import dataclasses
import json
import logging
import subprocess

import numpy as np
import pandas as pd
import pytest

from bmcpore.align import ReferenceNotFound
from bmcpore.coevolution import apc_correct, mi_matrix, mutual_information, top_pairs
from bmcpore.config import load_config
from bmcpore.fasta import read_fasta, write_fasta
from bmcpore.io import is_current
from bmcpore.stages import STAGES, StageIO, manifest_path_for
from bmcpore.stages import s05_coevolution as s05
from bmcpore.stages import s06_prepare_structure as s06

from .conftest import CONFIGS, ROOT

REF = "sp|P0A1C7|PDUA_SALTY Shell protein"
C1, C2 = "AACCGGTTAC", "GATCCGTAAT"
RESNUMS = [3, 4, 5, 6, 7, 8]


def _tiny():
    return [
        ("r0 ref", "ACDEFG"),
        ("r1", "ACDEFG"),
        ("r2", "AGDEYG"),
        ("r3", "TCDQFA"),
        ("r4", "TGHQYA"),
        ("r5", "TGHEFG"),
    ]


def _sym(values: dict, n=6, fill=0.0):
    m = np.full((n, n), fill)
    for (i, j), v in values.items():
        m[i, j] = m[j, i] = v
    np.fill_diagonal(m, 0.0)
    return m


APC = _sym({(0, 1): 0.9, (0, 2): 0.5, (1, 2): 0.7, (3, 4): 0.2, (2, 5): 0.5, (4, 5): 0.1}, fill=0.05)


def _apc_with_nan():
    m = APC.copy()
    m[0, 3] = m[3, 0] = np.nan
    m[1, 4] = m[4, 1] = np.nan
    return m


def _apc_with_nan_shuffled():
    perm = [4, 2, 5, 0, 3, 1]
    return _apc_with_nan()[np.ix_(perm, perm)], [RESNUMS[p] for p in perm]


# ── mutual_information ───────────────────────────────────────────────────────

def test_mi_of_perfectly_correlated_columns_is_one_bit():
    assert mutual_information("AACC", "GGTT") == pytest.approx(1.0)


def test_mi_of_independent_columns_is_zero():
    assert mutual_information("ACAC", "AACC") == pytest.approx(0.0)


def test_mi_of_invariant_column_is_zero():
    assert mutual_information("AAAA", "ACGT") == pytest.approx(0.0)


def test_mi_is_symmetric():
    assert mutual_information(C1, C2) == pytest.approx(mutual_information(C2, C1))


def test_mi_of_four_equiprobable_matched_states_is_two_bits():
    assert mutual_information("ACGT", "TGCA") == pytest.approx(2.0)


def test_mi_of_an_invariant_column_is_a_measured_zero_not_nan():
    v = mutual_information("AAAA", "ACGT")
    assert v == 0.0 and not np.isnan(v)


def test_mi_with_no_shared_observation_is_nan_not_zero():
    """A pair never observed together has no MI; 0.0 would claim it was measured and independent."""
    assert np.isnan(mutual_information("AA--", "--CC"))
    assert np.isnan(mutual_information("----", "ACGT"))


def test_mi_ignores_rows_where_either_column_is_not_a_standard_residue():
    # rows 4 and 5 carry a gap / X on one side; the other four rows are perfectly correlated
    assert mutual_information("AACC-A", "GGTTXX") == pytest.approx(1.0)


def test_mi_is_case_insensitive():
    assert mutual_information("aacc", "ggtt") == pytest.approx(mutual_information("AACC", "GGTT"))


# ── mi_matrix ────────────────────────────────────────────────────────────────

def test_mi_matrix_is_reference_columns_only_and_symmetric():
    recs = [("ref", "AC-DE"), ("a", "ACGDE"), ("b", "TCGDA"), ("c", "TA-DA"), ("d", "AAGDE")]
    mi = mi_matrix(recs, ref_row=0)
    assert mi.shape == (4, 4)  # the insertion column (reference '-') has no row
    assert np.allclose(mi, mi.T, equal_nan=True)


def test_mi_matrix_entries_equal_the_scalar_function_on_the_same_columns():
    recs = [("ref", "ACDEFG"), ("a", "A-DEFG"), ("b", "TCDQ-A"), ("c", "TGHQYA"), ("d", "TGHEFX"), ("e", "AGDEYG")]
    mi = mi_matrix(recs, ref_row=0)
    cols = ["".join(s[c] for _, s in recs) for c in range(6)]
    for i in range(6):
        for j in range(i + 1, 6):
            assert mi[i, j] == pytest.approx(mutual_information(cols[i], cols[j]), nan_ok=True)


def test_mi_matrix_marks_a_pair_with_no_shared_observation_nan_and_an_invariant_pair_zero():
    recs = [("ref", "AAXX"), ("a", "AA--"), ("b", "A-TC"), ("c", "A-GC"), ("d", "A-T-")]
    mi = mi_matrix(recs, ref_row=0)
    # columns 1 and 3 hold standard residues in disjoint rows
    assert np.isnan(mi[1, 3]) and not np.isnan(mi[0, 2])
    assert mi[0, 2] == 0.0  # column 0 is invariant: a real, measured zero


def test_mi_matrix_diagonal_is_column_entropy():
    mi = mi_matrix(_tiny(), ref_row=0)
    assert mi[2, 2] == pytest.approx(-(2/3*np.log2(2/3) + 1/3*np.log2(1/3)))


# ── apc_correct ──────────────────────────────────────────────────────────────

def test_apc_matrix_is_symmetric_with_zero_diagonal():
    apc = apc_correct(mi_matrix(_tiny(), ref_row=0))
    assert np.allclose(apc, apc.T)
    assert np.allclose(np.diag(apc), 0.0)


def test_apc_of_uniform_mi_matrix_is_zero():
    """If every pair shares the same MI, all of it is background."""
    assert np.allclose(apc_correct(np.full((5, 5), 0.3)), 0.0, atol=1e-12)


def test_apc_matches_a_hand_computed_three_residue_example():
    mi = np.array([[9.0, 0.4, 0.2], [0.4, 9.0, 0.6], [0.2, 0.6, 9.0]])
    # off-diagonal row means: 0.3, 0.5, 0.4; grand off-diagonal mean = (0.4+0.2+0.6)/3 = 0.4
    out = apc_correct(mi)
    assert out[0, 1] == pytest.approx(0.4 - 0.3 * 0.5 / 0.4)
    assert out[0, 2] == pytest.approx(0.2 - 0.3 * 0.4 / 0.4)
    assert out[1, 2] == pytest.approx(0.6 - 0.5 * 0.4 / 0.4)


def test_apc_ignores_whatever_sits_on_the_diagonal():
    a = np.array([[0.0, 0.4, 0.2], [0.4, 0.0, 0.6], [0.2, 0.6, 0.0]])
    b = a.copy()
    np.fill_diagonal(b, 50.0)
    assert np.allclose(apc_correct(a), apc_correct(b))


def test_apc_keeps_nan_cells_nan_and_means_skip_them():
    mi = np.array([[0.0, 0.4, np.nan, 0.2], [0.4, 0.0, 0.5, 0.3], [np.nan, 0.5, 0.0, 0.6], [0.2, 0.3, 0.6, 0.0]])
    out = apc_correct(mi)
    assert np.isnan(out[0, 2]) and np.isnan(out[2, 0])
    rm = [np.mean([0.4, 0.2]), np.mean([0.4, 0.5, 0.3]), np.mean([0.5, 0.6]), np.mean([0.2, 0.3, 0.6])]
    grand = np.mean([0.4, 0.2, 0.5, 0.3, 0.6])
    assert out[1, 3] == pytest.approx(0.3 - rm[1] * rm[3] / grand)


# ── top_pairs ────────────────────────────────────────────────────────────────

def test_top_pairs_are_reference_numbered_and_sorted_descending():
    df = top_pairs(APC, RESNUMS, n=5)
    assert list(df["apc"]) == sorted(df["apc"], reverse=True)
    assert df[["i", "j"]].max().max() <= max(RESNUMS)
    assert (df["i"] < df["j"]).all()
    assert df.iloc[0][["i", "j"]].tolist() == [3, 4]  # the 0.9 cell, in residue numbers not indices


def test_top_pairs_ordering_is_input_order_independent_with_nan():
    a = top_pairs(_apc_with_nan(), RESNUMS, 8)
    m, rn = _apc_with_nan_shuffled()
    b = top_pairs(m, rn, 8)
    assert list(zip(a["i"], a["j"])) == list(zip(b["i"], b["j"]))
    assert list(a["apc"]) == list(b["apc"])
    assert list(a.index) == list(b.index)


def test_top_pairs_ties_break_by_residue_number_whatever_the_input_order():
    df = top_pairs(APC, RESNUMS, 4)  # (4,5)=0.7 then three-way... (3,5) and (5,8) tie at 0.5
    assert list(zip(df["i"], df["j"])) == [(3, 4), (4, 5), (3, 5), (5, 8)]
    perm = [5, 3, 1, 0, 2, 4]
    sh = top_pairs(APC[np.ix_(perm, perm)], [RESNUMS[p] for p in perm], 4)
    assert list(zip(sh["i"], sh["j"])) == list(zip(df["i"], df["j"]))


def test_top_pairs_never_ranks_a_nan_pair():
    m = _apc_with_nan()
    m[0, 1] = m[1, 0] = np.nan  # the would-be winner has no measurement
    df = top_pairs(m, RESNUMS, n=100)
    assert not df["apc"].isna().any()
    assert (3, 4) not in set(zip(df["i"], df["j"])) and (3, 6) not in set(zip(df["i"], df["j"]))
    assert len(df) == 15 - 3


def test_top_pairs_with_n_larger_than_available_returns_all_ranked_pairs():
    assert len(top_pairs(APC, RESNUMS, n=1000)) == 15


def test_top_pairs_rejects_a_resnum_vector_of_the_wrong_length():
    with pytest.raises(ValueError):
        top_pairs(APC, RESNUMS[:-1], 3)


# ── stage 05 ─────────────────────────────────────────────────────────────────

def make_cfg(min_sequences=4):
    base = load_config(CONFIGS / "pdua.yaml")
    return dataclasses.replace(base, conservation=dataclasses.replace(base.conservation, min_sequences=min_sequences))


_ROWS = ["ACDEF", "ACDQF", "AGDEY", "TCDQF", "TGHQY", "TGHEF", "AGDQF", "TCHEY"]


def write_align(out_dir, thin_col=None, fallback=False, aligner="muscle", records=None):
    """Eight rows, the reference at row 3; ``thin_col`` leaves only three standard residues (min is 4)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [list(r) for r in _ROWS]
    if thin_col is not None:
        for r in (0, 1, 2, 4, 5):
            rows[r][thin_col] = "-"
    recs = records or [(h, "".join(r)) for h, r in zip(
        ["t1 a", "t2 b", "t3 c", REF, "t5 e", "t6 f", "t7 g", "t8 h"], rows)]
    write_fasta(out_dir / "aligned.fasta", recs)
    (out_dir / "align_meta.json").write_text(json.dumps({"aligner": aligner, "fallback_used": fallback}))


def pairs(out_dir):
    return pd.read_csv(out_dir / "top_coevolving_pairs.csv")


def side(out_dir):
    return json.loads((out_dir / "coevolution_meta.json").read_text())


def test_stage_05_is_registered_in_pipeline_order():
    assert list(STAGES).index("05_coevolution") == 4 and STAGES["05_coevolution"] is s05.run


def test_s05_writes_three_outputs_a_sidecar_and_a_manifest_last(tmp_path):
    write_align(tmp_path)
    res = s05.run(make_cfg(), StageIO(tmp_path))
    names = ["mi_raw.csv", "mi_apc.csv", "top_coevolving_pairs.csv", "coevolution_meta.json"]
    assert res.skipped is False and [p.name for p in res.outputs] == names
    assert all((tmp_path / n).exists() for n in names)
    assert manifest_path_for(tmp_path / "top_coevolving_pairs.csv").exists()
    apc = pd.read_csv(tmp_path / "mi_apc.csv", index_col="residue_num")
    assert list(apc.index) == [1, 2, 3, 4, 5]


def test_s05_pairs_carry_reference_residue_letters(tmp_path):
    write_align(tmp_path, records=read_fasta_text())
    s05.run(make_cfg(), StageIO(tmp_path))
    df = pairs(tmp_path)
    assert set(df["i"]) | set(df["j"]) <= {1, 2, 3, 4, 5}
    assert dict(zip(df["i"], df["ref_aa_i"])).get(1, "A") == "A" and dict(zip(df["j"], df["ref_aa_j"])).get(5, "F") == "F"


def read_fasta_text():
    return [("t1 a", "ACDEF"), ("t2 b", "ACDQF"), ("t3 c", "AGDEY"), (REF, "ACDEF"), ("t5 e", "TGHQY"),
            ("t6 f", "TGHEF"), ("t7 g", "AGDQF"), ("t8 h", "TCHEY")]


def test_s05_reference_insertion_columns_do_not_get_residue_numbers(tmp_path):
    recs = [("t1 a", "ACGDEF"), ("t2 b", "ACGDQF"), ("t3 c", "AGTDEY"), (REF, "AC-DEF"), ("t5 e", "TGGHQY"),
            ("t6 f", "TG-HEF"), ("t7 g", "AGTDQF"), ("t8 h", "TCGHEY")]
    write_align(tmp_path, records=recs)
    s05.run(make_cfg(), StageIO(tmp_path))
    apc = pd.read_csv(tmp_path / "mi_apc.csv", index_col="residue_num")
    assert list(apc.index) == [1, 2, 3, 4, 5]


def test_s05_a_decoy_header_containing_the_accession_is_refused_not_resolved(tmp_path):
    recs = read_fasta_text() + [("decoy|P0A1C7|X also", "ACDEF")]
    write_align(tmp_path, records=recs)
    with pytest.raises(ReferenceNotFound):
        s05.run(make_cfg(), StageIO(tmp_path))
    assert not (tmp_path / "mi_raw.csv").exists()


def test_s05_fallback_true_reaches_every_output_and_the_result(tmp_path):
    write_align(tmp_path, fallback=True, aligner="pairwise-fallback")
    res = s05.run(make_cfg(), StageIO(tmp_path))
    assert (pairs(tmp_path)["fallback_used"] == True).all() and pairs(tmp_path)["fallback_used"].dtype == bool  # noqa: E712
    assert (pairs(tmp_path)["aligner"] == "pairwise-fallback").all()
    for n in ("mi_raw.csv", "mi_apc.csv"):
        t = pd.read_csv(tmp_path / n, index_col="residue_num")
        assert t["fallback_used"].dtype == bool and t["fallback_used"].all()
        assert (t["aligner"] == "pairwise-fallback").all()
    assert side(tmp_path)["fallback_used"] is True and res.meta["fallback_used"] is True


def test_s05_a_clean_alignment_is_stamped_false(tmp_path):
    write_align(tmp_path)
    s05.run(make_cfg(), StageIO(tmp_path))
    assert not pairs(tmp_path)["fallback_used"].any() and side(tmp_path)["fallback_used"] is False


def test_s05_refuses_a_sidecar_without_a_boolean_fallback_used(tmp_path):
    write_align(tmp_path)
    (tmp_path / "align_meta.json").write_text(json.dumps({"aligner": "muscle"}))
    with pytest.raises(ValueError, match="fallback_used"):
        s05.run(make_cfg(), StageIO(tmp_path))


@pytest.mark.parametrize("thin", [0, 1, 4])
def test_s05_pair_low_n_is_the_or_of_the_two_columns(tmp_path, thin):
    """Whichever member of the pair is thin, the pair is low_n; pairs of two healthy columns are not."""
    write_align(tmp_path, thin_col=thin)
    s05.run(make_cfg(min_sequences=4), StageIO(tmp_path))
    df = pairs(tmp_path)
    r = thin + 1
    touching = (df["i"] == r) | (df["j"] == r)
    assert touching.any() and (~touching).any()
    assert df.loc[touching, "low_n"].all()
    assert not df.loc[~touching, "low_n"].any()
    assert df["low_n"].dtype == bool


def test_s05_two_thin_columns_make_one_low_n_pair_and_matrix_rows_carry_the_column_flag(tmp_path):
    write_align(tmp_path, thin_col=1)
    # also thin column 3 by hand
    recs = read_fasta(tmp_path / "aligned.fasta")
    recs = [(h, s[:3] + ("-" if k in (0, 1, 2, 4, 5) else s[3]) + s[4:]) for k, (h, s) in enumerate(recs)]
    write_fasta(tmp_path / "aligned.fasta", recs)
    s05.run(make_cfg(min_sequences=4), StageIO(tmp_path))
    raw = pd.read_csv(tmp_path / "mi_raw.csv", index_col="residue_num")
    assert list(raw.index[raw["low_n"]]) == [2, 4]
    assert side(tmp_path)["n_low_n_columns"] == 2
    assert side(tmp_path)["n_low_n_pairs"] == 10 - 3  # C(5,2) minus the pairs among the 3 healthy columns


def test_s05_nan_pair_is_blank_in_the_matrix_csv_and_absent_from_the_ranking(tmp_path):
    """The reference is X at columns 2 and 4, so no row is observed in both: a pair with no data."""
    recs = [("t1 a", "ACG-"), ("t2 b", "A-GC"), ("t3 c", "ACG-"), (REF, "AXGX"), ("t5 e", "A-GC")]
    write_align(tmp_path, records=recs)
    s05.run(make_cfg(min_sequences=1), StageIO(tmp_path))
    raw = pd.read_csv(tmp_path / "mi_raw.csv", index_col="residue_num")
    apc = pd.read_csv(tmp_path / "mi_apc.csv", index_col="residue_num")
    assert np.isnan(raw.loc[2, "4"]) and np.isnan(raw.loc[4, "2"]) and np.isnan(apc.loc[2, "4"])
    assert raw.loc[1, "2"] == 0.0  # column 1 is invariant: a measured zero, not blank
    assert side(tmp_path)["n_nan_pairs"] == 1
    df = pairs(tmp_path)
    assert (2, 4) not in set(zip(df["i"], df["j"])) and len(df) == 5
    assert not df["apc"].isna().any() and not df["mi_raw"].isna().any()


def test_s05_pairs_mi_raw_is_the_matrix_value(tmp_path):
    write_align(tmp_path)
    s05.run(make_cfg(), StageIO(tmp_path))
    raw = pd.read_csv(tmp_path / "mi_raw.csv", index_col="residue_num")
    apc = pd.read_csv(tmp_path / "mi_apc.csv", index_col="residue_num")
    for _, r in pairs(tmp_path).iterrows():
        assert r["mi_raw"] == pytest.approx(raw.loc[int(r["i"]), str(int(r["j"]))])
        assert r["apc"] == pytest.approx(apc.loc[int(r["i"]), str(int(r["j"]))])
        assert r["mi_raw"] != pytest.approx(r["apc"])


def test_s05_records_the_hypothesis_pair_apc_for_the_configured_positions(tmp_path):
    cfg = make_cfg()
    cfg = dataclasses.replace(cfg, hypothesis_pair=[2, 4])
    write_align(tmp_path)
    res = s05.run(cfg, StageIO(tmp_path))
    apc = pd.read_csv(tmp_path / "mi_apc.csv", index_col="residue_num")
    pp = side(tmp_path)["hypothesis_pair"]
    assert (pp["i"], pp["j"]) == (2, 4) and pp["apc"] == pytest.approx(apc.loc[2, "4"])
    assert res.meta["hypothesis_pair"]["apc"] == pytest.approx(apc.loc[2, "4"])


def test_s05_hypothesis_pair_outside_the_reference_is_recorded_as_absent_not_zero(tmp_path):
    write_align(tmp_path)
    s05.run(dataclasses.replace(make_cfg(), hypothesis_pair=[37, 40]), StageIO(tmp_path))  # beyond this 5-residue toy
    assert side(tmp_path)["hypothesis_pair"]["apc"] is None


def test_s05_records_the_shipped_pair_not_null_and_follows_hypothesis_pair_not_pore_positions(tmp_path):
    # Replaces a test that pinned the pair as null (the key was then spelled `pore_pair`)
    # for the five-residue pore (added to make the loss visible).
    # The pair now comes from its own key, so the five scanned positions must neither suppress nor move it.
    cfg = dataclasses.replace(make_cfg(), pore_positions=[1, 2, 3, 4, 5], hypothesis_pair=[2, 4])
    assert len(cfg.pore_positions) == 5
    write_align(tmp_path)
    s05.run(cfg, StageIO(tmp_path))
    pp = side(tmp_path)["hypothesis_pair"]
    apc = pd.read_csv(tmp_path / "mi_apc.csv", index_col="residue_num")
    assert pp is not None and (pp["i"], pp["j"]) == (2, 4) and pp["apc"] == pytest.approx(apc.loc[2, "4"])


def test_s05_changing_the_hypothesis_pair_invalidates_a_current_output(tmp_path):
    write_align(tmp_path)
    s05.run(dataclasses.replace(make_cfg(), hypothesis_pair=[1, 2]), StageIO(tmp_path))
    res = s05.run(dataclasses.replace(make_cfg(), hypothesis_pair=[2, 4]), StageIO(tmp_path))
    assert res.skipped is False and (side(tmp_path)["hypothesis_pair"]["i"], side(tmp_path)["hypothesis_pair"]["j"]) == (2, 4)


def test_s05_contact_output_is_skipped_with_a_recorded_reason(tmp_path):
    write_align(tmp_path)
    res = s05.run(make_cfg(), StageIO(tmp_path))
    assert not (tmp_path / "contact_vs_apc.csv").exists()
    assert "structure" in side(tmp_path)["contact_skipped_reason"]
    assert res.meta["contact_skipped_reason"] == side(tmp_path)["contact_skipped_reason"]


def test_s05_second_run_is_a_no_op_and_force_reruns(tmp_path):
    write_align(tmp_path)
    s05.run(make_cfg(), StageIO(tmp_path))
    again = s05.run(make_cfg(), StageIO(tmp_path))
    assert again.skipped is True and again.meta["would_run"] is False
    forced = s05.run(make_cfg(), StageIO(tmp_path, force=True))
    assert forced.skipped is False and forced.meta["rerun_reason"] == "forced"


def test_s05_parameter_change_reruns(tmp_path):
    write_align(tmp_path)
    s05.run(make_cfg(min_sequences=4), StageIO(tmp_path))
    assert s05.run(make_cfg(min_sequences=9), StageIO(tmp_path)).skipped is False


def test_s05_no_op_reports_the_recorded_fallback_not_a_default(tmp_path):
    write_align(tmp_path, fallback=True, aligner="pairwise-fallback")
    s05.run(make_cfg(), StageIO(tmp_path))
    res = s05.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is True and res.meta["fallback_used"] is True and res.meta["aligner"] == "pairwise-fallback"
    dry = s05.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert dry.skipped is True and dry.meta["fallback_used"] is True


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_s05_fresh_run_warns_about_fallback_and_low_n(tmp_path, caplog):
    write_align(tmp_path, thin_col=1, fallback=True, aligner="pairwise-fallback")
    with caplog.at_level(logging.WARNING, logger=s05.__name__):
        s05.run(make_cfg(), StageIO(tmp_path))
    msgs = _warnings(caplog)
    assert any("FALLBACK" in m for m in msgs) and any("low_n" in m for m in msgs)


@pytest.mark.parametrize("dry", [False, True])
def test_s05_no_op_and_dry_run_still_warn_about_fallback(tmp_path, caplog, dry):
    write_align(tmp_path, fallback=True, aligner="pairwise-fallback")
    s05.run(make_cfg(), StageIO(tmp_path))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=s05.__name__):
        res = s05.run(make_cfg(), StageIO(tmp_path, dry_run=dry))
    assert res.skipped is True
    assert any("FALLBACK" in m for m in _warnings(caplog))


@pytest.mark.parametrize("dry", [False, True])
def test_s05_no_op_and_dry_run_still_warn_about_low_n(tmp_path, caplog, dry):
    write_align(tmp_path, thin_col=1)
    s05.run(make_cfg(), StageIO(tmp_path))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=s05.__name__):
        res = s05.run(make_cfg(), StageIO(tmp_path, dry_run=dry))
    assert res.skipped is True
    msgs = _warnings(caplog)
    assert any("low_n" in m for m in msgs) and not any("FALLBACK" in m for m in msgs)


@pytest.mark.parametrize("dry", [False, True])
def test_s05_clean_no_op_is_quiet(tmp_path, caplog, dry):
    write_align(tmp_path)
    s05.run(make_cfg(), StageIO(tmp_path))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=s05.__name__):
        s05.run(make_cfg(), StageIO(tmp_path, dry_run=dry))
    assert _warnings(caplog) == []


def test_s05_dry_run_before_any_run_warns_when_the_alignment_is_a_fallback(tmp_path, caplog):
    write_align(tmp_path, fallback=True, aligner="pairwise-fallback")
    with caplog.at_level(logging.WARNING, logger=s05.__name__):
        res = s05.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.skipped is False and res.meta["would_run"] is True and res.outputs == []
    assert any("FALLBACK" in m for m in _warnings(caplog))
    assert res.meta["fallback_used"] is True and res.meta["aligner"] == "pairwise-fallback"
    assert not (tmp_path / "mi_raw.csv").exists()


def test_s05_dry_run_launches_nothing_and_never_raises_on_missing_inputs(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a subprocess was started")
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(subprocess, "run", boom)
    res = s05.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.skipped is False and res.meta["would_run"] is False and "02_align" in res.meta["blocked_by"]
    write_align(tmp_path)
    (tmp_path / "align_meta.json").write_text("{not json")
    res = s05.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.meta["would_run"] is False and "blocked_by" in res.meta


def test_s05_missing_inputs_are_a_clear_error_naming_stage_02(tmp_path):
    with pytest.raises(FileNotFoundError, match="02_align"):
        s05.run(make_cfg(), StageIO(tmp_path))


def test_s05_edited_sidecar_forces_a_rerun_and_the_rebuilt_sidecar_is_true(tmp_path):
    write_align(tmp_path, fallback=True, aligner="pairwise-fallback")
    s05.run(make_cfg(), StageIO(tmp_path))
    meta = side(tmp_path)
    meta["fallback_used"] = False
    (tmp_path / "coevolution_meta.json").write_text(json.dumps(meta))
    res = s05.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is False and res.meta["fallback_used"] is True and side(tmp_path)["fallback_used"] is True


def test_s05_edited_pairs_table_that_disagrees_with_the_sidecar_is_rebuilt(tmp_path):
    write_align(tmp_path, thin_col=1)
    s05.run(make_cfg(), StageIO(tmp_path))
    t = pairs(tmp_path)
    t["low_n"] = False
    t.to_csv(tmp_path / "top_coevolving_pairs.csv", index=False)
    res = s05.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is False and pairs(tmp_path)["low_n"].any()


def test_s05_edited_matrix_flag_that_disagrees_with_the_sidecar_is_rebuilt(tmp_path):
    write_align(tmp_path, fallback=True, aligner="pairwise-fallback")
    s05.run(make_cfg(), StageIO(tmp_path))
    m = pd.read_csv(tmp_path / "mi_apc.csv")
    m["fallback_used"] = False
    m.to_csv(tmp_path / "mi_apc.csv", index=False)
    res = s05.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is False and res.meta["fallback_used"] is True


def test_s05_corrupt_or_missing_sidecar_means_rerun_not_an_exception(tmp_path):
    write_align(tmp_path)
    s05.run(make_cfg(), StageIO(tmp_path))
    (tmp_path / "coevolution_meta.json").write_text("{nope")
    assert s05.run(make_cfg(), StageIO(tmp_path)).skipped is False
    (tmp_path / "coevolution_meta.json").unlink()
    assert s05.run(make_cfg(), StageIO(tmp_path, dry_run=True)).meta["would_run"] is True
    assert s05.run(make_cfg(), StageIO(tmp_path)).skipped is False


def test_s05_a_crash_before_the_manifest_leaves_no_manifest(tmp_path, monkeypatch):
    write_align(tmp_path)
    s05.run(make_cfg(), StageIO(tmp_path))
    out = tmp_path / "top_coevolving_pairs.csv"

    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(s05, "write_json", boom)
    with pytest.raises(RuntimeError):
        s05.run(make_cfg(), StageIO(tmp_path, force=True))
    assert not manifest_path_for(out).exists()
    monkeypatch.undo()
    assert s05.run(make_cfg(), StageIO(tmp_path)).skipped is False


def test_s05_the_manifest_lists_both_input_files(tmp_path):
    write_align(tmp_path)
    s05.run(make_cfg(), StageIO(tmp_path))
    out = tmp_path / "top_coevolving_pairs.csv"
    assert is_current(out, [tmp_path / "aligned.fasta", tmp_path / "align_meta.json"],
                      {**s05._params(make_cfg()), "sidecar_sha256": s05._sha256(tmp_path / "coevolution_meta.json")},
                      {}, outputs=s05._outputs(tmp_path))


# ── the canonical alignment ──────────────────────────────────────────────────

CANONICAL = ROOT / "inputs" / "pdua" / "aligned_muscle5.fasta"


def test_canonical_alignment_hypothesis_pair_apc_is_measured_and_finite(tmp_path):
    (tmp_path / "aligned.fasta").write_bytes(CANONICAL.read_bytes())
    (tmp_path / "align_meta.json").write_text(json.dumps({"aligner": "muscle", "fallback_used": False}))
    cfg = load_config(CONFIGS / "pdua.yaml")  # the shipped config: its own hypothesis_pair, no override
    res = s05.run(cfg, StageIO(tmp_path))
    pp = res.meta["hypothesis_pair"]
    assert (pp["i"], pp["j"]) == (37, 40) and np.isfinite(pp["apc"])
    apc = pd.read_csv(tmp_path / "mi_apc.csv", index_col="residue_num")
    assert apc.shape[0] == 94 and pp["apc"] == pytest.approx(apc.loc[37, "40"]) == pytest.approx(apc.loc[40, "37"])
    assert not pairs(tmp_path)["fallback_used"].any()


def test_s05_a_column_with_exactly_min_sequences_residues_is_not_low_n(tmp_path):
    write_align(tmp_path, thin_col=1)  # that column holds exactly 3 standard residues
    s05.run(make_cfg(min_sequences=3), StageIO(tmp_path))
    assert not pairs(tmp_path)["low_n"].any() and side(tmp_path)["n_low_n_columns"] == 0
    s05.run(make_cfg(min_sequences=4), StageIO(tmp_path))
    assert pairs(tmp_path)["low_n"].any() and side(tmp_path)["n_low_n_columns"] == 1


def test_s05_a_matrix_cell_blanked_after_the_fact_is_noticed_and_rebuilt(tmp_path):
    write_align(tmp_path)
    s05.run(make_cfg(), StageIO(tmp_path))
    m = pd.read_csv(tmp_path / "mi_apc.csv")
    m.loc[0, "2"] = np.nan
    m.to_csv(tmp_path / "mi_apc.csv", index=False)
    res = s05.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is False and side(tmp_path)["n_nan_pairs"] == 0


def test_s05_a_finite_apc_value_edited_after_the_fact_makes_the_stage_rerun(tmp_path):
    """Output hashing end to end: 0.2 -> 0.9 changes no count, so only the output hash can catch it."""
    write_align(tmp_path)
    s05.run(make_cfg(), StageIO(tmp_path))
    recorded = side(tmp_path)
    m = pd.read_csv(tmp_path / "mi_apc.csv", index_col="residue_num")
    assert np.isfinite(m.loc[1, "2"])  # a finite cell edited to another finite value
    m.loc[1, "2"] = 0.9
    m.to_csv(tmp_path / "mi_apc.csv")
    # On the EDITED directory, every quantity the older sidecar cross-check recomputes still agrees
    # with the sidecar -- they are all counts, and a finite-to-finite edit changes none of them. So
    # that check was blind to this edit and only the output hash can catch it. Measured before the
    # rerun, because the rerun overwrites the edited file.
    measured = s05._measured(tmp_path)
    assert all(recorded[k] == v for k, v in measured.items()), measured
    res = s05.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is False
    assert pd.read_csv(tmp_path / "mi_apc.csv", index_col="residue_num").loc[1, "2"] != 0.9


def test_s05_a_finite_apc_value_edited_in_the_pairs_table_makes_the_stage_rerun(tmp_path):
    """The pairs table is an output too: n_top_pairs and min_top_n_shared are read from it, not recomputed."""
    write_align(tmp_path)
    s05.run(make_cfg(), StageIO(tmp_path))
    t = pairs(tmp_path)
    original = float(t.loc[0, "apc"])
    t.loc[0, "apc"] = original + 0.5
    t.to_csv(tmp_path / "top_coevolving_pairs.csv", index=False)
    res = s05.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is False
    assert float(pairs(tmp_path).loc[0, "apc"]) == pytest.approx(original)



# ── n_shared, the contact-skip reason, and the K37-S40 decomposition ─────────

def test_shared_counts_is_rows_standard_in_both_columns():
    from bmcpore.coevolution import reference_columns, shared_counts
    recs = [("ref", "AAAA"), ("a", "A-AX"), ("b", "-AA-"), ("c", "AA-A"), ("d", "a-aa")]
    codes, _, _ = reference_columns(recs, 0)
    n = shared_counts(codes)
    assert n.dtype.kind == "i" and (n == n.T).all()
    assert n[0, 1] == 2 and n[0, 2] == 3 and n[1, 3] == 2 and n[0, 3] == 3 and n[2, 3] == 2
    assert n[0, 0] == 4  # the diagonal is the column's own depth


def test_s05_pairs_n_shared_matches_an_independent_count_and_sees_gap_overlap(tmp_path):
    """Each column is deep (>= min_sequences) yet the pair shares few rows: low_n is False, n_shared says why."""
    recs = [("t1 a", "ACG-"), ("t2 b", "A-GC"), ("t3 c", "ACG-"), (REF, "ACGC"), ("t5 e", "A-GC"),
            ("t6 f", "ACG-"), ("t7 g", "A-GC"), ("t8 h", "ACGC")]
    write_align(tmp_path, records=recs)
    s05.run(make_cfg(min_sequences=4), StageIO(tmp_path))
    df = pairs(tmp_path)
    cols = ["".join(s[c] for _, s in recs) for c in range(4)]
    for _, r in df.iterrows():
        ci, cj = cols[int(r["i"]) - 1], cols[int(r["j"]) - 1]
        assert r["n_shared"] == sum(1 for x, y in zip(ci, cj) if x != "-" and y != "-")
    row = df[(df["i"] == 2) & (df["j"] == 4)].iloc[0]
    assert row["n_shared"] == 2 and bool(row["low_n"]) is False  # columns 2 and 4 hold 5 residues each
    assert df["n_shared"].dtype.kind == "i"
    assert side(tmp_path)["min_top_n_shared"] == int(df["n_shared"].min())


def test_s05_a_pairs_n_shared_edited_after_the_fact_is_noticed(tmp_path):
    write_align(tmp_path)
    s05.run(make_cfg(), StageIO(tmp_path))
    t = pairs(tmp_path)
    t["n_shared"] = 999
    t.to_csv(tmp_path / "top_coevolving_pairs.csv", index=False)
    assert s05.run(make_cfg(), StageIO(tmp_path)).skipped is False
    assert pairs(tmp_path)["n_shared"].max() <= 8


def test_s05_contact_skip_reason_says_why_not_merely_that_it_was_skipped(tmp_path):
    write_align(tmp_path)
    reason = s05.run(make_cfg(), StageIO(tmp_path)).meta["contact_skipped_reason"]
    assert "contact_vs_apc.csv" in reason and "numbering" in reason and "unvalidated" in reason
    # names stage 06's real output, and makes no claim about that stage being absent
    assert s06.STAGE in reason and s06.OUTPUT in reason
    assert "not exist" not in reason and "WT_" not in reason


def _k37_s40(path, all_columns=False):
    from bmcpore.align import find_reference_row
    from bmcpore.coevolution import _encode, _mi_from_codes, reference_columns
    recs = read_fasta(path)
    row = find_reference_row(recs, "P0A1C7")
    if all_columns:
        ref = recs[row][1]
        keep = [c for c, ch in enumerate(ref) if ch != "-"]
        full = _mi_from_codes(_encode([s for _, s in recs]))
        mi, apc = full[np.ix_(keep, keep)], apc_correct(full)[np.ix_(keep, keep)]
    else:
        codes, _, _ = reference_columns(recs, row)
        mi = _mi_from_codes(codes)
        apc = apc_correct(mi)
    return float(apc[36, 39]), float(mi[36, 39])


def test_k37_s40_apc_decomposition_is_pinned():
    """Raw MI is alignment-dependent; APC removes nearly all of it. Pin both so neither the estimator nor
    the column set can move the published K37-S40 number silently.

    Tolerance 1e-4: the values are deterministic float64 computations quoted to 4 decimals, so 1e-4
    admits only rounding, yet is ~500x smaller than the 0.0566 column-set effect (0.2455 vs 0.1889) it must
    detect and 50x smaller than the 0.005 alignment effect on APC.
    """
    legacy = ROOT / "inputs" / "pdua" / "aligned_legacy_pseudomsa.fasta"
    apc_pseudo, mi_pseudo = _k37_s40(legacy)
    apc_real, mi_real = _k37_s40(CANONICAL)
    assert apc_pseudo == pytest.approx(0.2505, abs=1e-4) and mi_pseudo == pytest.approx(1.3285, abs=1e-4)
    assert apc_real == pytest.approx(0.2455, abs=1e-4) and mi_real == pytest.approx(0.7672, abs=1e-4)
    # the finding: raw MI differs by 0.56 bits between alignments, APC by only 0.005
    assert abs(mi_pseudo - mi_real) > 0.5 and abs(apc_pseudo - apc_real) < 0.01
    # column-set sensitivity: same raw MI, different APC when computed over every column
    assert _k37_s40(CANONICAL, all_columns=True)[0] == pytest.approx(0.1889, abs=1e-4)
    assert _k37_s40(legacy, all_columns=True)[0] == pytest.approx(0.1971, abs=1e-4)


def test_s05_stale_dry_run_says_low_n_is_unknown_not_clean(tmp_path, caplog):
    write_align(tmp_path, thin_col=1)  # 1 thin column, but nothing has been computed yet
    with caplog.at_level(logging.WARNING, logger=s05.__name__):
        res = s05.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.meta["would_run"] is True and res.meta["low_n"].startswith("unknown")
    assert any("low_n" in m and "NOT computed" in m for m in _warnings(caplog))
    # after a real run the current dry run reports the recorded state instead (no unknown warning)
    s05.run(make_cfg(), StageIO(tmp_path))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=s05.__name__):
        s05.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert any("low_n" in m for m in _warnings(caplog)) and not any("NOT computed" in m for m in _warnings(caplog))


def _legacy_apc(codes21, lam=0.5):
    """The legacy script's compute_mi_matrix + apply_apc, replicated INCLUDING its two defects.

    Marginals are ``(count + lam/q)/(N + lam)`` and joints ``(joint + lam/q^2)/(N + lam)``; the
    diagonal is the column entropy and ``apply_apc`` takes row means as ``MI.sum(1)/(L-1)``, which
    includes that diagonal, while the grand mean is off-diagonal. Do not correct either.
    """
    q = 21
    n, L = codes21.shape
    oh = np.zeros((n, L, q))
    r, c = np.indices(codes21.shape)
    oh[r, c, codes21] = 1.0
    ps = (oh.sum(0) + lam / q) / (n + lam)
    flat = oh.reshape(n, L * q)
    mi = np.zeros((L, L))
    for i in range(L):
        joint = (oh[:, i, :].T @ flat).reshape(q, L, q)
        joint = (joint + lam / q**2) / (n + lam)
        mi[i] = (joint * np.log2(joint / (ps[i][:, None, None] * ps[None, :, :]))).sum(axis=(0, 2))
    mi[np.diag_indices(L)] = -(ps * np.log2(ps)).sum(1)
    rm = mi.sum(1) / (L - 1)
    grand = mi[~np.eye(L, dtype=bool)].mean()
    return mi - np.outer(rm, rm) / grand


def _legacy_k37_s40(path, gap_filter):
    from bmcpore.align import find_reference_row
    recs = read_fasta(path)
    lut = np.full(256, 20, dtype=np.int16)  # anything not a standard residue is the gap state
    for k, a in enumerate("ACDEFGHIKLMNPQRSTVWY"):
        lut[ord(a)] = lut[ord(a.lower())] = k
    codes = lut[np.frombuffer("".join(s for _, s in recs).encode(), np.uint8)].reshape(len(recs), -1)
    ref = recs[find_reference_row(recs, "P0A1C7")][1]
    refc = [c for c, ch in enumerate(ref) if ch != "-"]
    cols = list(np.where((codes == 20).mean(0) <= 0.5)[0]) if gap_filter else refc
    apc = _legacy_apc(codes[:, cols])
    pos = {c: k for k, c in enumerate(cols)}
    return float(apc[pos[refc[36]], pos[refc[39]]]), len(cols)


def test_legacy_estimator_reproduces_the_published_value_and_the_old_row():
    """Pins the old-estimator row and the port validation, with no import of the legacy script.

    The gap-filtered legacy pipeline on the pseudo-MSA must give the published value to four decimals
    (it gives it to six). If someone 'fixes' the legacy defects replicated in _legacy_apc this fails.
    """
    legacy = ROOT / "inputs" / "pdua" / "aligned_legacy_pseudomsa.fasta"
    published, kept = _legacy_k37_s40(legacy, gap_filter=True)
    assert kept == 96 and published == pytest.approx(0.1894, abs=1e-4)
    assert _legacy_k37_s40(legacy, gap_filter=False)[0] == pytest.approx(0.1929, abs=1e-4)
    assert _legacy_k37_s40(CANONICAL, gap_filter=False)[0] == pytest.approx(0.1672, abs=1e-4)
    # the alignment moves the old-estimator value little and in the same direction as the new one
    assert -0.05 < _legacy_k37_s40(CANONICAL, gap_filter=False)[0] - _legacy_k37_s40(legacy, gap_filter=False)[0] < 0
