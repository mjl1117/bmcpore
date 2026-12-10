"""The pure scoring vocabulary: the protocol every scoring call is parameterised by, and the
classifiers that read a scored variant. Nothing here needs PyRosetta."""
import dataclasses
import math

import pytest

from bmcpore.config import load_config
from bmcpore.rosetta.protocol import ScoreProtocol, VariantScore, classify_clash, trial_spread, usable_trials

from .conftest import CONFIGS


def test_trial_spread_of_a_single_trial_is_nan_not_zero():
    # One trial cannot measure convergence; 0.0 would read as perfect agreement.
    assert math.isnan(trial_spread([-1198.4]))
    assert trial_spread([-1198.4, -1196.0]) == pytest.approx(2.4)


def test_classify_clash_reads_the_fa_rep_fraction_of_the_total():
    # fa_rep 60 of |total| 100 is above a 0.5 threshold; 30 of 100 is below it.
    assert classify_clash(VariantScore(total=100.0, fa_rep=60.0, trials=(100.0,)), 0.5) is True
    assert classify_clash(VariantScore(total=100.0, fa_rep=30.0, trials=(100.0,)), 0.5) is False


def test_classify_clash_measures_against_the_magnitude_of_a_negative_total():
    # Rosetta totals are negative. Without abs(), a negative total would flag every variant.
    assert classify_clash(VariantScore(total=-100.0, fa_rep=60.0, trials=(-100.0,)), 0.5) is True
    assert classify_clash(VariantScore(total=-100.0, fa_rep=30.0, trials=(-100.0,)), 0.5) is False


def test_classify_clash_is_false_when_fa_rep_is_absent_rather_than_guessing():
    absent = VariantScore(total=100.0, fa_rep=float("nan"), trials=(100.0,))
    assert classify_clash(absent, 0.5) is False


def test_protocol_carries_every_value_that_changes_a_score():
    p = ScoreProtocol.from_config(load_config(CONFIGS / "pdua.yaml"))
    assert p == ScoreProtocol(
        score_function="ref2015",
        repack_radius=10.0,
        n_trials=20,
        backbone_minimization=True,
        clash_fa_rep_fraction=0.5,
        seed=2026,
    )


def test_from_config_maps_every_field_from_the_config_not_a_default():
    # Non-default values in every field, so a field hard-coded in from_config fails here.
    cfg = load_config(CONFIGS / "pdua.yaml")
    rosetta = dataclasses.replace(
        cfg.rosetta, score_function="beta_nov16", repack_radius=6.5, n_trials=3,
        backbone_minimization=False, clash_fa_rep_fraction=0.25, seed=7,
    )
    p = ScoreProtocol.from_config(dataclasses.replace(cfg, rosetta=rosetta))
    assert p == ScoreProtocol(
        score_function="beta_nov16", repack_radius=6.5, n_trials=3,
        backbone_minimization=False, clash_fa_rep_fraction=0.25, seed=7,
    )


def test_protocol_equality_and_hash_follow_its_values():
    # The manifest hashes the protocol, so two equal protocols must hash alike and a changed
    # seed must not compare equal.
    a = ScoreProtocol.from_config(load_config(CONFIGS / "pdua.yaml"))
    b = ScoreProtocol.from_config(load_config(CONFIGS / "pdua.yaml"))
    assert a == b and hash(a) == hash(b)
    assert a != ScoreProtocol(**{**a.__dict__, "seed": a.seed + 1})


@pytest.mark.parametrize("trials", [[math.nan, 1.0, 2.0], [1.0, math.nan, 2.0], [1.0, 2.0, math.nan]])
def test_a_failed_trial_is_left_out_of_the_spread_wherever_it_sits(trials):
    # max/min keep the first element when every comparison with NaN is False, so the unfixed
    # function answered nan, 1.0 and 1.0 for these three orders; the spread of 1.0 and 2.0 is 1.0.
    assert trial_spread(trials) == 1.0
    assert usable_trials(trials) == [t for t in trials if not math.isnan(t)]


@pytest.mark.parametrize("trials", [[math.nan, math.nan], [math.nan, 5.0], [5.0, math.nan], [math.nan]])
def test_fewer_than_two_usable_trials_is_no_data_not_zero(trials):
    assert math.isnan(trial_spread(trials))
