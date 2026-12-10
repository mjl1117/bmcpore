"""Stages 03 (conservation table) and 04 (SSM target selection)."""
from __future__ import annotations

import dataclasses
import json
import logging
import shutil

import numpy as np
import pandas as pd
import pytest

from bmcpore.config import load_config
from bmcpore.fasta import write_fasta
from bmcpore.io import is_current
from bmcpore.stages import STAGES, StageIO, manifest_path_for
from bmcpore.stages import s03_conservation as s03
from bmcpore.stages import s04_select_targets as s04
from bmcpore.targets import VacuousFilterError

from .conftest import CONFIGS, ROOT
from .test_targets import make_df

REF = "sp|P0A1C7|PDUA_SALTY Shell protein"


def make_cfg(min_sequences=100, quantile=0.55, max_frac=0.90, gap=0.5):
    base = load_config(CONFIGS / "pdua.yaml")
    return dataclasses.replace(
        base,
        conservation=dataclasses.replace(base.conservation, min_sequences=min_sequences, gap_threshold=gap),
        targets=dataclasses.replace(base.targets, quantile=quantile, max_admitted_fraction=max_frac),
    )


def write_align(out_dir, records=None, fallback=False, aligner="muscle", meta=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    records = records or [
        ("tr|A0A111|A0A111_X one", "MKTALV"),
        ("tr|A0A222|A0A222_X two", "MKSALV"),
        (REF, "MKAALV"),
        ("tr|A0A333|A0A333_X three", "MRAGLI"),
    ]
    write_fasta(out_dir / "aligned.fasta", records)
    if meta:
        (out_dir / "align_meta.json").write_text(
            json.dumps({"aligner": aligner, "fallback_used": fallback, "aligner_version": "v"})
        )


def table(out_dir):
    return pd.read_csv(out_dir / "conservation.csv", index_col="residue_num")


# ── registry ─────────────────────────────────────────────────────────────────

def test_stages_03_and_04_are_registered_in_pipeline_order():
    assert list(STAGES)[2:4] == ["03_conservation", "04_select_targets"]
    assert STAGES["03_conservation"] is s03.run and STAGES["04_select_targets"] is s04.run
    assert s03.STAGE == "03_conservation" and s04.STAGE == "04_select_targets"


# ── stage 03 ─────────────────────────────────────────────────────────────────

def test_s03_writes_the_table_with_provenance_columns_and_a_manifest(tmp_path):
    write_align(tmp_path)
    res = s03.run(make_cfg(min_sequences=2), StageIO(tmp_path))
    out = tmp_path / "conservation.csv"
    assert res.stage == "03_conservation" and res.skipped is False and res.outputs == [out]
    assert manifest_path_for(out).exists()
    df = table(tmp_path)
    assert list(df.index) == [1, 2, 3, 4, 5, 6]
    assert {"ref_aa", "msa_col", "mutability", "conservation", "observed", "ref_standard"} <= set(df.columns)
    assert (df["aligner"] == "muscle").all()
    assert (df["fallback_used"] == False).all() and df["fallback_used"].dtype == bool  # noqa: E712
    assert df["low_n"].dtype == bool and not df["low_n"].any()
    assert df.loc[1, "ref_aa"] == "M" and df.loc[1, "mutability"] == 0.0  # invariant column, measured


def test_s03_fallback_used_travels_from_the_sidecar_into_every_row(tmp_path):
    write_align(tmp_path, fallback=True, aligner="biopython-pairwise")
    res = s03.run(make_cfg(min_sequences=2), StageIO(tmp_path))
    df = table(tmp_path)
    assert df["fallback_used"].all() and (df["aligner"] == "biopython-pairwise").all()
    assert res.meta["fallback_used"] is True


def test_s03_fallback_warns_loudly(tmp_path, caplog):
    write_align(tmp_path, fallback=True, aligner="biopython-pairwise")
    with caplog.at_level(logging.WARNING, logger=s03.__name__):
        s03.run(make_cfg(min_sequences=2), StageIO(tmp_path))
    assert any("FALLBACK" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)


def test_s03_refuses_a_sidecar_without_a_boolean_fallback_used(tmp_path):
    write_align(tmp_path)
    (tmp_path / "align_meta.json").write_text(json.dumps({"aligner": "muscle"}))
    with pytest.raises(ValueError, match="fallback_used"):
        s03.run(make_cfg(), StageIO(tmp_path))
    assert not (tmp_path / "conservation.csv").exists()


def test_s03_refuses_a_sidecar_without_an_aligner_name(tmp_path):
    write_align(tmp_path)
    (tmp_path / "align_meta.json").write_text(json.dumps({"fallback_used": False}))
    with pytest.raises(ValueError, match="aligner"):
        s03.run(make_cfg(), StageIO(tmp_path))


def test_s03_missing_inputs_are_clear_errors_naming_stage_02(tmp_path):
    with pytest.raises(FileNotFoundError, match="02_align"):
        s03.run(make_cfg(), StageIO(tmp_path))
    write_align(tmp_path, meta=False)
    with pytest.raises(FileNotFoundError, match="align_meta.json"):
        s03.run(make_cfg(), StageIO(tmp_path))


def test_s03_low_n_is_true_where_fewer_than_min_sequences_residues_are_aligned(tmp_path):
    write_align(tmp_path)  # 4 sequences in every column
    s03.run(make_cfg(min_sequences=5), StageIO(tmp_path))
    assert table(tmp_path)["low_n"].all()
    s03.run(make_cfg(min_sequences=4), StageIO(tmp_path))
    assert not table(tmp_path)["low_n"].any()  # exactly min_sequences is enough


def test_s03_low_n_is_judged_per_column_on_standard_residues(tmp_path):
    recs = [(f"tr|A{i}|A{i}_X s", "MKAALV" if i % 2 else "M-AALV") for i in range(6)]
    recs.append((REF, "MKAALV"))
    write_align(tmp_path, recs)
    s03.run(make_cfg(min_sequences=6), StageIO(tmp_path))
    df = table(tmp_path)
    assert df.loc[2, "n_sequences"] == 4 and bool(df.loc[2, "low_n"]) is True   # gapped column
    assert df.loc[1, "n_sequences"] == 7 and bool(df.loc[1, "low_n"]) is False


def test_s03_a_small_set_warns_but_still_runs(tmp_path, caplog):
    write_align(tmp_path)
    with caplog.at_level(logging.WARNING, logger=s03.__name__):
        res = s03.run(make_cfg(min_sequences=100), StageIO(tmp_path))
    assert res.skipped is False and (tmp_path / "conservation.csv").exists()
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("min_sequences" in m and "4" in m and "100" in m for m in msgs)
    assert res.meta["n_sequences"] == 4 and res.meta["low_n_rows"] == 6


def test_s03_unobserved_position_is_blank_not_zero_in_the_csv(tmp_path):
    # the reference has X over a column no other sequence populates: NaN is "no data", never 0.0
    recs = [("tr|A1|A1_X a", "MK-ALV"), ("tr|A2|A2_X b", "MK-ALV"), (REF, "MKXALV")]
    write_align(tmp_path, recs)
    s03.run(make_cfg(min_sequences=2), StageIO(tmp_path))
    raw = pd.read_csv(tmp_path / "conservation.csv", index_col="residue_num", dtype=str, keep_default_na=False)
    assert raw.loc["3", "mutability"] == "" and raw.loc["3", "conservation"] == ""
    assert raw.loc["2", "mutability"] != ""
    df = table(tmp_path)
    assert bool(df.loc[3, "observed"]) is False and np.isnan(df.loc[3, "mutability"])
    assert df.loc[3, "n_sequences"] == 0 and bool(df.loc[3, "low_n"]) is True


def test_s03_second_run_is_a_no_op_and_force_reruns(tmp_path):
    write_align(tmp_path)
    cfg = make_cfg(min_sequences=2)
    s03.run(cfg, StageIO(tmp_path))
    mtime = (tmp_path / "conservation.csv").stat().st_mtime_ns
    res = s03.run(cfg, StageIO(tmp_path))
    assert res.skipped is True and res.outputs == [tmp_path / "conservation.csv"]
    assert res.meta["fallback_used"] is False  # carried when the stage no-ops
    assert (tmp_path / "conservation.csv").stat().st_mtime_ns == mtime
    assert s03.run(cfg, StageIO(tmp_path, force=True)).skipped is False


def test_s03_no_op_and_dry_run_report_the_recorded_fallback_not_a_default(tmp_path):
    """A pseudo-MSA-derived table must not be reported clean when the stage skips."""
    write_align(tmp_path, fallback=True, aligner="biopython-pairwise")
    cfg = make_cfg(min_sequences=2)
    s03.run(cfg, StageIO(tmp_path))
    noop = s03.run(cfg, StageIO(tmp_path))
    assert noop.skipped is True
    assert noop.meta["fallback_used"] is True and noop.meta["aligner"] == "biopython-pairwise"
    dry = s03.run(cfg, StageIO(tmp_path, dry_run=True))
    assert dry.skipped is True
    assert dry.meta["fallback_used"] is True and dry.meta["aligner"] == "biopython-pairwise"


def test_s03_no_op_still_warns_about_a_fallback_table(tmp_path, caplog):
    write_align(tmp_path, fallback=True, aligner="biopython-pairwise")
    cfg = make_cfg(min_sequences=2)
    s03.run(cfg, StageIO(tmp_path))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=s03.__name__):
        res = s03.run(cfg, StageIO(tmp_path))
    assert res.skipped is True
    assert any("FALLBACK" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def test_s03_no_op_still_warns_about_low_n_rows_and_stays_quiet_when_clean(tmp_path, caplog):
    write_align(tmp_path)
    s03.run(make_cfg(min_sequences=100), StageIO(tmp_path))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=s03.__name__):
        assert s03.run(make_cfg(min_sequences=100), StageIO(tmp_path)).skipped is True
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("low_n" in m and "6 of 6" in m for m in msgs)
    s03.run(make_cfg(min_sequences=2), StageIO(tmp_path))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=s03.__name__):
        assert s03.run(make_cfg(min_sequences=2), StageIO(tmp_path)).skipped is True
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_s03_an_unreadable_stored_table_says_the_low_n_state_is_unknown(tmp_path, caplog):
    """A degradation warning that goes silent on a corrupt artifact reads as "clean"; it must not."""
    write_align(tmp_path)
    s03.run(make_cfg(min_sequences=100), StageIO(tmp_path))
    out = tmp_path / "conservation.csv"
    out.write_text("residue_num,ref_aa\n1,A\n")  # no low_n column: the state cannot be read
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=s03.__name__):
        assert s03._stored_low_n(out) == (0, 0)
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("could not be read" in m and "does not mean the alignment is deep enough" in m for m in msgs)


def test_s03_reruns_when_min_sequences_changes(tmp_path):
    write_align(tmp_path)
    s03.run(make_cfg(min_sequences=2), StageIO(tmp_path))
    assert s03.run(make_cfg(min_sequences=3), StageIO(tmp_path)).skipped is False


def test_s03_reruns_when_the_alignment_or_the_sidecar_changes(tmp_path):
    write_align(tmp_path)
    cfg = make_cfg(min_sequences=2)
    s03.run(cfg, StageIO(tmp_path))
    write_align(tmp_path, fallback=True, aligner="biopython-pairwise")  # same alignment, new sidecar
    assert s03.run(cfg, StageIO(tmp_path)).skipped is False
    assert table(tmp_path)["fallback_used"].all()
    write_align(tmp_path, [("tr|A1|A1_X a", "MKAALV"), (REF, "MKAALV")], fallback=True, aligner="biopython-pairwise")
    assert s03.run(cfg, StageIO(tmp_path)).skipped is False


def test_s03_crash_before_the_manifest_leaves_no_manifest_claiming_currency(tmp_path, monkeypatch):
    write_align(tmp_path)
    cfg = make_cfg(min_sequences=2)
    s03.run(cfg, StageIO(tmp_path))

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(s03, "write_manifest", boom)
    with pytest.raises(RuntimeError):
        s03.run(cfg, StageIO(tmp_path, force=True))
    assert not manifest_path_for(tmp_path / "conservation.csv").exists()
    monkeypatch.undo()
    assert s03.run(cfg, StageIO(tmp_path)).skipped is False


def test_s03_wrong_reference_accession_is_an_error_not_a_silent_row(tmp_path):
    write_align(tmp_path, [("tr|A1|A1_X a", "MKAALV"), ("tr|A2|A2_X b", "MKAALV")])
    from bmcpore.align import ReferenceNotFound

    with pytest.raises(ReferenceNotFound):
        s03.run(make_cfg(), StageIO(tmp_path))


def test_s03_dry_run_writes_nothing_and_reports_a_plan(tmp_path):
    write_align(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    res = s03.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert res.skipped is False and res.outputs == []
    assert res.meta["dry_run"] is True and res.meta["would_run"] is True
    assert res.meta["would_write"] == [str(tmp_path / "conservation.csv")]
    assert res.meta["rerun_reason"]


def test_s03_dry_run_on_a_current_stage_reports_skipped(tmp_path):
    write_align(tmp_path)
    s03.run(make_cfg(min_sequences=2), StageIO(tmp_path))
    res = s03.run(make_cfg(min_sequences=2), StageIO(tmp_path, dry_run=True))
    assert res.skipped is True and res.meta["would_run"] is False and res.meta["dry_run"] is True
    assert res.outputs == [tmp_path / "conservation.csv"]


def test_s03_dry_run_reports_force_and_a_changed_parameter(tmp_path):
    write_align(tmp_path)
    s03.run(make_cfg(min_sequences=2), StageIO(tmp_path))
    forced = s03.run(make_cfg(min_sequences=2), StageIO(tmp_path, dry_run=True, force=True))
    assert forced.meta["would_run"] is True and forced.meta["rerun_reason"] == "forced"
    changed = s03.run(make_cfg(min_sequences=3), StageIO(tmp_path, dry_run=True))
    assert changed.meta["would_run"] is True and "parameters" in changed.meta["rerun_reason"]


def test_s03_dry_run_never_raises_for_missing_or_invalid_inputs(tmp_path):
    res = s03.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.meta["would_run"] is False and "02_align" in res.meta["blocked_by"] and res.outputs == []
    write_align(tmp_path)
    (tmp_path / "align_meta.json").write_text("{}")
    res = s03.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.meta["would_run"] is False and "fallback_used" in res.meta["blocked_by"]


def test_s03_dry_run_does_not_compute_the_table(tmp_path, monkeypatch):
    write_align(tmp_path)

    def boom(*a, **k):
        raise AssertionError("a dry run must not compute the conservation table")

    monkeypatch.setattr(s03, "conservation_table", boom)
    assert s03.run(make_cfg(), StageIO(tmp_path, dry_run=True)).meta["would_run"] is True


# ── stage 04 ─────────────────────────────────────────────────────────────────

def write_conservation(out_dir, n=94, fallback=False, low_n=False, **kw):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = make_df(n, **kw)
    df["aligner"] = "muscle"
    df["fallback_used"] = fallback
    df["low_n"] = low_n
    df.to_csv(out_dir / "conservation.csv")
    return df


def targets(out_dir):
    return pd.read_csv(out_dir / "ssm_targets.csv")


def test_s04_writes_the_target_table_with_the_agreed_columns(tmp_path):
    write_conservation(tmp_path)
    res = s04.run(make_cfg(), StageIO(tmp_path))
    out = tmp_path / "ssm_targets.csv"
    assert res.stage == "04_select_targets" and res.skipped is False and res.outputs == [out, tmp_path / "ssm_targets_meta.json"]
    assert manifest_path_for(out).exists()
    t = targets(tmp_path)
    assert list(t.columns) == [
        "residue_num", "ref_aa", "mutability", "conservation", "n_aa_types", "gap_fraction",
        "rosetta_label", "selection_method", "aligner", "fallback_used", "low_n",
    ]
    assert len(t) == 42 and t["residue_num"].is_monotonic_increasing
    assert (t["selection_method"] == "quantile").all()
    assert (t["rosetta_label"] == t["ref_aa"] + t["residue_num"].astype(str)).all()


def test_s04_selection_metadata_is_recorded_in_a_sidecar_and_the_result(tmp_path):
    write_conservation(tmp_path)
    res = s04.run(make_cfg(), StageIO(tmp_path))
    side = json.loads((tmp_path / "ssm_targets_meta.json").read_text())
    for m in (side, res.meta):
        assert m["selection"] == "quantile" and m["quantile"] == 0.55
        assert m["n_admitted"] == 42 and m["n_total"] == 94
        assert m["admitted_fraction"] == pytest.approx(42 / 94)


def test_s04_manifest_records_the_selection_parameters_so_a_changed_quantile_reruns(tmp_path):
    write_conservation(tmp_path)
    s04.run(make_cfg(quantile=0.55), StageIO(tmp_path))
    params = json.loads(manifest_path_for(tmp_path / "ssm_targets.csv").read_text())["params"]
    assert params["selection"] == "quantile" and params["quantile"] == 0.55
    assert params["gap_threshold"] == 0.5 and params["max_admitted_fraction"] == 0.90
    assert s04.run(make_cfg(quantile=0.55), StageIO(tmp_path)).skipped is True
    res = s04.run(make_cfg(quantile=0.60), StageIO(tmp_path))
    assert res.skipped is False and res.meta["n_admitted"] == 37
    assert s04.run(make_cfg(quantile=0.60, gap=0.4), StageIO(tmp_path)).skipped is False


def test_s04_provenance_travels_into_every_target_row(tmp_path):
    write_conservation(tmp_path, fallback=True, low_n=True)
    s04.run(make_cfg(), StageIO(tmp_path))
    t = targets(tmp_path)
    assert t["fallback_used"].dtype == bool and t["fallback_used"].all()
    assert t["low_n"].all() and (t["aligner"] == "muscle").all()


def test_s04_warns_when_selected_targets_rest_on_a_degraded_table(tmp_path, caplog):
    write_conservation(tmp_path, fallback=True, low_n=True)
    with caplog.at_level(logging.WARNING, logger=s04.__name__):
        s04.run(make_cfg(), StageIO(tmp_path))
    text = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert "FALLBACK" in text and "low_n" in text


def test_s04_clean_provenance_does_not_warn(tmp_path, caplog):
    write_conservation(tmp_path)
    with caplog.at_level(logging.WARNING, logger=s04.__name__):
        s04.run(make_cfg(), StageIO(tmp_path))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("col", ["fallback_used", "low_n", "aligner", "observed", "mutability"])
def test_s04_refuses_a_conservation_csv_missing_a_required_column(tmp_path, col):
    write_conservation(tmp_path)
    df = pd.read_csv(tmp_path / "conservation.csv").drop(columns=[col])
    df.to_csv(tmp_path / "conservation.csv", index=False)
    with pytest.raises(ValueError, match=col):
        s04.run(make_cfg(), StageIO(tmp_path))
    assert not (tmp_path / "ssm_targets.csv").exists()


def test_s04_refuses_a_non_boolean_provenance_flag(tmp_path):
    write_conservation(tmp_path)
    df = pd.read_csv(tmp_path / "conservation.csv")
    df["fallback_used"] = "maybe"
    df.to_csv(tmp_path / "conservation.csv", index=False)
    with pytest.raises(ValueError, match="fallback_used"):
        s04.run(make_cfg(), StageIO(tmp_path))


def test_s04_unobserved_positions_survive_the_csv_round_trip_as_no_data_and_are_never_selected(tmp_path):
    write_conservation(tmp_path, unobserved=(7, 8, 9))
    raw = pd.read_csv(tmp_path / "conservation.csv", dtype=str, keep_default_na=False)
    assert (raw.loc[raw["residue_num"].isin(["7", "8", "9"]), "mutability"] == "").all()
    s04.run(make_cfg(quantile=0.0, max_frac=1.0), StageIO(tmp_path))
    assert not {7, 8, 9} & set(targets(tmp_path)["residue_num"])


def test_s04_vacuous_selection_raises_and_writes_nothing(tmp_path):
    write_conservation(tmp_path)
    with pytest.raises(VacuousFilterError, match="selected 0"):
        s04.run(make_cfg(quantile=1.0), StageIO(tmp_path))
    with pytest.raises(VacuousFilterError, match="limit"):
        s04.run(make_cfg(quantile=0.0), StageIO(tmp_path))
    assert not (tmp_path / "ssm_targets.csv").exists()
    assert not manifest_path_for(tmp_path / "ssm_targets.csv").exists()


def test_s04_a_failed_selection_does_not_leave_a_manifest_vouching_for_old_output(tmp_path):
    write_conservation(tmp_path)
    s04.run(make_cfg(), StageIO(tmp_path))
    with pytest.raises(VacuousFilterError):
        s04.run(make_cfg(quantile=1.0), StageIO(tmp_path))
    # the earlier, valid output may remain, but it is no longer current for the failed parameters
    assert is_current(tmp_path / "ssm_targets.csv", [tmp_path / "conservation.csv"],
                      json.loads(manifest_path_for(tmp_path / "ssm_targets.csv").read_text())["params"], {},
                      outputs=[tmp_path / "ssm_targets.csv", tmp_path / "ssm_targets_meta.json"]) is True
    assert s04.run(make_cfg(quantile=1.0, max_frac=1.0), StageIO(tmp_path, dry_run=True)).meta["would_run"] is True


def test_s04_missing_conservation_csv_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="03_conservation"):
        s04.run(make_cfg(), StageIO(tmp_path))


def test_s04_second_run_no_op_force_and_changed_input_rerun(tmp_path):
    write_conservation(tmp_path)
    cfg = make_cfg()
    s04.run(cfg, StageIO(tmp_path))
    res = s04.run(cfg, StageIO(tmp_path))
    assert res.skipped is True and res.meta["n_admitted"] == 42
    assert res.outputs == [tmp_path / "ssm_targets.csv", tmp_path / "ssm_targets_meta.json"]
    assert s04.run(cfg, StageIO(tmp_path, force=True)).skipped is False
    write_conservation(tmp_path, fallback=True)
    assert s04.run(cfg, StageIO(tmp_path)).skipped is False
    assert targets(tmp_path)["fallback_used"].all()


def test_s04_missing_sidecar_forces_a_rerun(tmp_path):
    write_conservation(tmp_path)
    s04.run(make_cfg(), StageIO(tmp_path))
    (tmp_path / "ssm_targets_meta.json").unlink()
    assert s04.run(make_cfg(), StageIO(tmp_path)).skipped is False
    assert (tmp_path / "ssm_targets_meta.json").exists()


def test_s04_dry_run_writes_nothing_and_reports_a_plan(tmp_path):
    write_conservation(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    res = s04.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert res.skipped is False and res.outputs == []
    assert res.meta["dry_run"] is True and res.meta["would_run"] is True and res.meta["rerun_reason"]
    assert res.meta["would_write"] == [str(tmp_path / "ssm_targets.csv"), str(tmp_path / "ssm_targets_meta.json")]


def test_s04_dry_run_current_and_blocked(tmp_path):
    res = s04.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.meta["would_run"] is False and "03_conservation" in res.meta["blocked_by"]
    write_conservation(tmp_path)
    s04.run(make_cfg(), StageIO(tmp_path))
    res = s04.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.skipped is True and res.meta["would_run"] is False


def test_s04_dry_run_does_not_run_the_selection(tmp_path, monkeypatch):
    write_conservation(tmp_path)

    def boom(*a, **k):
        raise AssertionError("a dry run must not select")

    monkeypatch.setattr(s04, "select_targets", boom)
    assert s04.run(make_cfg(), StageIO(tmp_path, dry_run=True)).meta["would_run"] is True


# ── the committed MUSCLE alignment, end to end ───────────────────────────────

@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("pdua")
    shutil.copy(ROOT / "inputs/pdua/aligned_muscle5.fasta", out / "aligned.fasta")
    (out / "align_meta.json").write_text(json.dumps({"aligner": "muscle", "fallback_used": False}))
    cfg = make_cfg(min_sequences=100)
    r3 = s03.run(cfg, StageIO(out))
    r4 = s04.run(cfg, StageIO(out))
    return out, cfg, r3, r4


def test_real_alignment_reproduces_the_recorded_pore_ratio(real_run):
    out, cfg, *_ = real_run
    df = table(out)
    assert len(df) == 94 and df["observed"].all()
    # The recorded 2.272 is the K37/S40 pair's, not the five-residue pore's: a literal, so it does not
    # move when the scan scope (pore_positions) does.
    pore = df.index.isin([37, 40])
    assert df.loc[~pore, "mutability"].mean() == pytest.approx(0.2271, abs=5e-4)
    assert df.loc[pore, "mutability"].mean() / df.loc[~pore, "mutability"].mean() == pytest.approx(2.272, abs=5e-3)
    assert not df["low_n"].any() and not df["fallback_used"].any()


def test_real_alignment_quantile_selects_42_of_94_including_the_pore_position(real_run):
    out, _, _, r4 = real_run
    t = targets(out)
    assert r4.meta["n_admitted"] == len(t) == 42 and r4.meta["n_total"] == 94
    assert "S40" in set(t["rosetta_label"])


def test_real_alignment_42_is_within_one_of_the_abandoned_threshold_a_coincidence_not_a_calibration(real_run):
    out, *_ = real_run
    assert int((table(out)["mutability"] >= 0.20).sum()) == 43


def test_s04_applies_the_configured_gap_threshold_not_a_built_in_one(tmp_path):
    write_conservation(tmp_path)  # every position has gap_fraction 0.1
    s04.run(make_cfg(gap=0.5), StageIO(tmp_path))
    with pytest.raises(VacuousFilterError, match="selected 0"):
        s04.run(make_cfg(gap=0.05), StageIO(tmp_path))


# ── stage 04: the no-op path must report the artifact, not an edited sidecar ──

def _tamper_sidecar(tmp_path, **changes):
    p = tmp_path / "ssm_targets_meta.json"
    d = json.loads(p.read_text())
    d.update(changes)
    p.write_text(json.dumps(d))


def test_s04_edited_sidecar_numbers_are_never_reported_as_the_result(tmp_path):
    write_conservation(tmp_path)
    s04.run(make_cfg(), StageIO(tmp_path))
    _tamper_sidecar(tmp_path, n_admitted=9999, admitted_fraction=0.01)
    res = s04.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is False and res.meta["n_admitted"] == 42
    side = json.loads((tmp_path / "ssm_targets_meta.json").read_text())
    assert side["n_admitted"] == 42 and len(targets(tmp_path)) == 42
    assert s04.run(make_cfg(), StageIO(tmp_path)).skipped is True  # settled again


def test_s04_an_edit_to_any_sidecar_field_invalidates_it(tmp_path):
    write_conservation(tmp_path)
    s04.run(make_cfg(), StageIO(tmp_path))
    _tamper_sidecar(tmp_path, admitted_fraction=0.01)  # n_admitted still agrees with the CSV
    assert s04.run(make_cfg(), StageIO(tmp_path)).skipped is False


def test_s04_a_csv_that_disagrees_with_its_sidecar_is_rebuilt_not_trusted(tmp_path):
    write_conservation(tmp_path)
    s04.run(make_cfg(), StageIO(tmp_path))
    p = tmp_path / "ssm_targets.csv"
    pd.read_csv(p).iloc[:-5].to_csv(p, index=False)  # the CSV is the edited file this time
    res = s04.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is False and len(targets(tmp_path)) == 42 == res.meta["n_admitted"]


def test_s04_dry_run_does_not_call_a_tampered_sidecar_current(tmp_path):
    write_conservation(tmp_path)
    s04.run(make_cfg(), StageIO(tmp_path))
    _tamper_sidecar(tmp_path, n_admitted=9999)
    res = s04.run(make_cfg(), StageIO(tmp_path, dry_run=True))
    assert res.skipped is False and res.meta["would_run"] is True


@pytest.mark.parametrize("junk", ["{truncated", "", "[1, 2]", "\xff\xfe"])
def test_s04_a_corrupt_sidecar_reruns_instead_of_raising(tmp_path, junk):
    write_conservation(tmp_path)
    s04.run(make_cfg(), StageIO(tmp_path))
    (tmp_path / "ssm_targets_meta.json").write_text(junk, encoding="latin-1")
    res = s04.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is False
    assert json.loads((tmp_path / "ssm_targets_meta.json").read_text())["n_admitted"] == 42


def test_s04_no_op_still_warns_about_a_degraded_table(tmp_path, caplog):
    write_conservation(tmp_path, fallback=True, low_n=True)
    s04.run(make_cfg(), StageIO(tmp_path))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=s04.__name__):
        res = s04.run(make_cfg(), StageIO(tmp_path))
    assert res.skipped is True
    text = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert "FALLBACK" in text and "low_n" in text
    assert res.meta["n_fallback_rows"] == 42 and res.meta["n_low_n_rows"] == 42


def test_s04_no_op_on_a_clean_table_is_quiet(tmp_path, caplog):
    write_conservation(tmp_path)
    s04.run(make_cfg(), StageIO(tmp_path))
    with caplog.at_level(logging.WARNING, logger=s04.__name__):
        assert s04.run(make_cfg(), StageIO(tmp_path)).skipped is True
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
