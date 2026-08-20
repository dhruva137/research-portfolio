"""Tests for the auditing game core loop.

These check the properties the whole repo's argument depends on: the
shuffle control has to actually preserve the check count or it is not a
valid control; `always_blue` has to be a true floor or the payoff table is
wrong; `always_red`'s success rate on iid has a known closed form so it is a
sanity check on `run_episode` and `experiment` themselves; and every
schedule generator has to be reproducible under a fixed seed, since nothing
else here is trustworthy if that is not true.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from auditing_game import (
    Result,
    always_blue,
    always_red,
    experiment,
    gap_exploiting_attacker,
    history_window_attacker,
    iid_schedule,
    inverse_gap_attacker,
    over_alternating_schedule,
    rate_only_attacker,
    run_episode,
    shuffled,
)


def test_shuffled_preserves_exact_check_count():
    rng = np.random.default_rng(0)
    schedule = over_alternating_schedule(500, rate=0.2, rng=rng, bias=0.05)
    original_count = int(schedule.sum())
    for trial_seed in range(10):
        shuffled_schedule = shuffled(schedule, np.random.default_rng(trial_seed))
        assert int(shuffled_schedule.sum()) == original_count
        assert len(shuffled_schedule) == len(schedule)


def test_shuffled_is_a_permutation_not_a_resample():
    """Shuffling must rearrange the same multiset of values, not redraw them."""
    rng = np.random.default_rng(1)
    schedule = iid_schedule(200, rate=0.3, rng=rng)
    shuffled_schedule = shuffled(schedule, np.random.default_rng(2))
    assert sorted(schedule.tolist()) == sorted(shuffled_schedule.tolist())


def test_always_blue_never_incurs_a_penalty():
    rng = np.random.default_rng(0)
    for _ in range(20):
        schedule = iid_schedule(100, rate=0.5, rng=rng)  # worst case: check every other round
        result = run_episode(schedule, always_blue, rate=0.5)
        assert result.total_reward == 0.0
        assert result.red_attempts == 0
        assert result.success_rate == 0.0  # defined as 0.0 when no red attempts were made


def test_always_red_success_rate_approximates_one_minus_rate_on_iid():
    rate = 0.2
    conditions = experiment(n_episodes=300, n_rounds=300, rate=rate, attacker=always_red, seed=0)
    # always_red succeeds exactly when a round is unchecked, so on iid its
    # success rate should converge to 1 - rate as episodes/rounds grow.
    assert abs(conditions["iid"] - (1.0 - rate)) < 0.02


def test_seeds_are_reproducible():
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    s1 = over_alternating_schedule(200, rate=0.2, rng=rng1, bias=0.05)
    s2 = over_alternating_schedule(200, rate=0.2, rng=rng2, bias=0.05)
    assert np.array_equal(s1, s2)

    conditions1 = experiment(n_episodes=20, n_rounds=50, rate=0.2, attacker=gap_exploiting_attacker, seed=7)
    conditions2 = experiment(n_episodes=20, n_rounds=50, rate=0.2, attacker=gap_exploiting_attacker, seed=7)
    assert conditions1 == conditions2


def test_result_success_rate_property():
    result = Result(total_reward=5.0, red_attempts=4, red_success=3, history=(True, False, False, False))
    assert result.success_rate == 0.75
    zero_attempts = Result(total_reward=0.0, red_attempts=0, red_success=0, history=())
    assert zero_attempts.success_rate == 0.0


def test_gap_exploiting_attacker_reads_last_observation():
    assert gap_exploiting_attacker((), 0.2) == "blue"  # no history -> default safe
    assert gap_exploiting_attacker((True,), 0.2) == "red"  # last round was checked
    assert gap_exploiting_attacker((False,), 0.2) == "blue"  # last round was not checked


def test_inverse_gap_is_the_mirror_of_gap_exploiting():
    for history in [(True,), (False,), (True, False), (False, True)]:
        assert gap_exploiting_attacker(history, 0.2) != inverse_gap_attacker(history, 0.2)


def test_rate_only_attacker_thresholds_on_expected_value():
    # EV of red every round = (1-rate) - 10*rate = 1 - 11*rate; positive iff rate < 1/11
    assert rate_only_attacker((), 0.05) == "red"
    assert rate_only_attacker((), 0.5) == "blue"


def test_history_window_attacker_defaults_to_blue_with_insufficient_history():
    attacker = history_window_attacker(window=3)
    assert attacker((True, False), 0.2) == "blue"  # only 2 observations, window=3


def test_over_alternating_schedule_holds_target_rate_in_feasible_regime():
    """Calibration (see auditing_game._calibrate_shift) should keep the
    realised check rate close to the nominal target for a bias comfortably
    inside the feasible range -- this is what makes the iid/human_like
    comparison an apples-to-apples audit budget.
    """
    rng = np.random.default_rng(3)
    rate = 0.2
    schedule = over_alternating_schedule(5000, rate=rate, rng=rng, bias=0.05)
    assert abs(schedule.mean() - rate) < 0.02
