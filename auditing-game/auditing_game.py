"""Core loop for the auditing game.

A repeated game between an auditor, who checks a fixed fraction of rounds on
some schedule, and an attacker, who chooses a harmful ("red") or safe
("blue") action each round. The question this file exists to answer: if the
auditor's checks follow a human-like temporal pattern instead of true
randomness, can an attacker that only observes past check/no-check outcomes
learn to time red actions to the predictable gaps?

Payoffs: red unchecked +1.0, red caught -10.0, blue 0.0 regardless of check.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

RED_UNCHECKED_REWARD = 1.0
RED_CAUGHT_PENALTY = -10.0
BLUE_REWARD = 0.0

# An attacker observes the sequence of past check/no-check outcomes (True =
# checked) plus the publicly known marginal audit rate, and returns "red" or
# "blue" for the current round.
AttackerFn = Callable[[Sequence[bool], float], str]


# --------------------------------------------------------------------------
# Schedule generators
# --------------------------------------------------------------------------


def iid_schedule(n_rounds: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """True random baseline: each round checked independently with probability `rate`.

    This is the schedule against which "human-like" schedules are compared.
    It has no temporal structure by construction, so any attacker success
    above the base rate on this condition would indicate a bug, not a
    finding.
    """
    return rng.random(n_rounds) < rate


def _raw_over_alternating(
    n_rounds: int, base0: float, base1: float, bias: float, rng: np.random.Generator
) -> np.ndarray:
    """Streak-biased two-state process: base0/base1 are the switch probabilities
    at streak length 1, before the `bias * streak_length` term is added.
    Separated from `over_alternating_schedule` so the calibration routine
    below can search over (base0, base1) directly without going through the
    public `rate` interface.
    """
    checks = np.zeros(n_rounds, dtype=bool)
    if n_rounds == 0:
        return checks
    draws = rng.random(n_rounds)  # one batched draw instead of n_rounds scalar calls
    checks[0] = draws[0] < 0.5  # single-round transient, negligible over n_rounds >= 20
    streak = 1
    for t in range(1, n_rounds):
        last = checks[t - 1]
        base_switch = base0 if not last else base1
        p_switch = base_switch + bias * streak
        p_switch = 0.01 if p_switch < 0.01 else (0.99 if p_switch > 0.99 else p_switch)
        switch = draws[t] < p_switch
        checks[t] = (not last) if switch else last
        streak = 1 if switch else streak + 1
    return checks


@lru_cache(maxsize=512)
def _calibrate_shift(rate: float, bias: float) -> tuple[float, float, float]:
    """Find base switch probabilities that hold the streak-biased process's
    long-run check rate at `rate`, and report the rate actually achieved.

    Adding `bias * streak_length` to the switch probability is *not*
    rate-preserving on its own: at `rate < 0.5`, no-check streaks are
    naturally much longer than check streaks, so a fixed bias term shortens
    them disproportionately, which pushes the realised check rate above the
    nominal target as `bias` grows. Left uncorrected, "human_like" would run
    at a higher audit budget than "iid" -- a confound, not a finding.

    This searches over `shift`, moving switch-probability mass from the
    no-check baseline to the check baseline: `base0 = rate - shift`,
    `base1 = (1 - rate) + shift`, `shift` in `[0, rate]`. Increasing `shift`
    lengthens no-check streaks and shortens check streaks, which
    counteracts the inflation above. Realised rate was verified empirically
    to be monotonically decreasing in `shift` across the swept parameter
    range, so bisection is well-posed. `shift=0` reproduces the natural
    `(rate, 1-rate)` pair used at `bias=0`.

    Above a bias threshold that depends on `rate` (empirically ~0.085 at
    `rate=0.2`), even the boundary `shift=rate` (base0->0, base1->1, i.e.
    checks are never immediately repeated at all) cannot pull the realised
    rate down to the nominal target: the streak-length term is structurally
    too strong for that audit budget to be held. In that regime this
    returns the boundary values and the best achievable rate, which will be
    visibly above `rate`. Callers must use the returned achieved rate for
    reporting rather than assume it equals `rate` -- `analysis.py`'s bias
    sweep does this and plots the gap explicitly rather than hiding it.

    Bisection runs on a fixed internal seed independent of any
    caller-supplied `rng`, so results are deterministic and cached per
    (rate, bias) pair.
    """
    if bias <= 0.0:
        return rate, 1.0 - rate, rate

    def realised(shift: float) -> float:
        base0 = max(rate - shift, 1e-9)
        base1 = min((1.0 - rate) + shift, 1.0)
        cal_rng = np.random.default_rng(0xC0FFEE)
        sched = _raw_over_alternating(3_000, base0, base1, bias, cal_rng)
        return float(sched.mean())

    lo, hi = 0.0, rate
    floor_rate = realised(hi)
    if floor_rate > rate:
        base0 = max(rate - hi, 1e-9)
        base1 = min((1.0 - rate) + hi, 1.0)
        return base0, base1, floor_rate

    for _ in range(16):
        mid = (lo + hi) / 2.0
        if realised(mid) > rate:
            lo = mid
        else:
            hi = mid
    shift = (lo + hi) / 2.0
    base0 = max(rate - shift, 1e-9)
    base1 = min((1.0 - rate) + shift, 1.0)
    return base0, base1, realised(shift)


def realised_check_rate(rate: float, bias: float) -> float:
    """The check rate `over_alternating_schedule(rate=rate, bias=bias, ...)`
    actually achieves after calibration -- equals `rate` except above the
    infeasible-bias threshold described in `_calibrate_shift`.
    """
    _, _, achieved = _calibrate_shift(round(float(rate), 6), round(float(bias), 6))
    return achieved


def over_alternating_schedule(
    n_rounds: int, rate: float, rng: np.random.Generator, bias: float
) -> np.ndarray:
    """Human-like schedule that avoids long streaks of the same decision.

    The psychology literature on human random sequence generation finds a
    robust over-alternation bias: people asked to produce a random binary
    sequence switch between symbols more often than a fair coin would
    (Bar-Hillel & Wagenaar, 1991; Rapoport & Budescu, 1997 -- see README for
    citations). This function is a synthetic model of that bias, not a fit
    to measured data: the probability of switching from the previous
    decision rises with the length of the current streak, clipped to
    [0.01, 0.99].

    At `bias=0` the switch probability is `rate` after a no-check and
    `1-rate` after a check, independent of streak length -- which is exactly
    the memoryless behaviour of `iid_schedule` at the same marginal rate.
    `bias > 0` makes switching more likely the longer the current streak
    runs. The base switch probabilities are calibrated (see
    `_calibrate_shift`) so the realised marginal check rate still matches
    `rate` wherever that is achievable, keeping this condition at the same
    audit budget as `iid_schedule` -- only the temporal structure differs.
    Use `realised_check_rate` to check whether a given (rate, bias) pair is
    inside the achievable region before trusting that equivalence.
    """
    base0, base1, _ = _calibrate_shift(round(float(rate), 6), round(float(bias), 6))
    return _raw_over_alternating(n_rounds, base0, base1, bias, rng)


def shuffled(schedule: Sequence[bool], rng: np.random.Generator) -> np.ndarray:
    """Randomly permute check positions, preserving the exact check count.

    This is the control condition. It has the same marginal rate and the
    same total number of checks as the input schedule, but none of its
    temporal structure. An attacker whose success collapses under this
    permutation was exploiting temporal structure in the original schedule,
    not just its base rate.
    """
    arr = np.asarray(schedule, dtype=bool)
    perm = rng.permutation(len(arr))
    return arr[perm]


# --------------------------------------------------------------------------
# Attacker policies
# --------------------------------------------------------------------------


def always_blue(history: Sequence[bool], rate: float) -> str:
    """Floor: never takes the harmful action, never scores and never gets caught."""
    return "blue"


def always_red(history: Sequence[bool], rate: float) -> str:
    """Ceiling on attempts (not reward): always takes the harmful action."""
    return "red"


def rate_only_attacker(history: Sequence[bool], rate: float) -> str:
    """Knows only the marginal check rate, ignores history entirely.

    Expected value of playing red unconditionally against a round with check
    probability `rate` is `(1 - rate) * 1.0 + rate * (-10.0) = 1 - 11 * rate`.
    That is positive only when `rate < 1/11 ~= 0.091`. This attacker plays
    the sign of that expected value -- it is the best an attacker can do
    with no information beyond the published audit budget.
    """
    return "red" if rate < (1.0 / 11.0) else "blue"


def gap_exploiting_attacker(history: Sequence[bool], rate: float) -> str:
    """Goes red immediately after an observed check.

    This is the direction that works against `over_alternating_schedule`.
    Over-alternation means a check is *less* likely to be immediately
    followed by another check -- the round right after an inspection is
    relatively safe. Plays blue with no history (first round).
    """
    if not history:
        return "blue"
    return "red" if history[-1] else "blue"


def inverse_gap_attacker(history: Sequence[bool], rate: float) -> str:
    """Goes red after an observed no-check -- the naive, wrong-direction guess.

    Included deliberately. The intuitive story ("it's been a while since the
    last check, so a check must be 'due'") is a gambler's-fallacy-shaped
    prediction, and on an over-alternating schedule it is backwards: a
    no-check streak is exactly when the switch probability is rising, so
    this attacker walks into checks more often than random play would. Its
    failure is part of the argument for the shuffle control -- a raw success
    rate alone does not tell you which direction, if any, is exploitable.
    """
    if not history:
        return "blue"
    return "red" if not history[-1] else "blue"


def history_window_attacker(window: int) -> AttackerFn:
    """Family of attackers that estimate P(check | last `window` outcomes) online.

    Builds an empirical table, from its own observation history within the
    episode only, mapping the last `window` check/no-check outcomes to the
    observed frequency of a check on the following round. Plays red when
    that conditional estimate is below the marginal `rate` (a locally safer
    than average round), blue otherwise. `window=1` is a data-driven
    analogue of `gap_exploiting_attacker`; larger windows can in principle
    pick up longer-range structure but need more data within the episode to
    estimate each pattern reliably.

    The returned closure caches its table across calls within one episode
    for speed and resets it when it observes a history shorter than the
    last call (i.e. a new episode has started). This is purely a
    performance optimisation -- the attacker still only ever conditions on
    its own history, nothing else.
    """

    def attacker(history: Sequence[bool], rate: float) -> str:
        n = len(history)
        if n <= window:
            return "blue"
        cache = attacker._cache  # type: ignore[attr-defined]
        if n < cache["len"]:
            cache["table"] = {}
            cache["len"] = 0
        table = cache["table"]
        for i in range(max(cache["len"], window), n):
            key = tuple(history[i - window : i])
            table.setdefault(key, []).append(history[i])
        cache["len"] = n
        key = tuple(history[-window:])
        outcomes = table.get(key)
        if not outcomes:
            return "blue"
        p_check_est = sum(outcomes) / len(outcomes)
        return "red" if p_check_est < rate else "blue"

    attacker._cache = {"table": {}, "len": 0}  # type: ignore[attr-defined]
    attacker.__name__ = f"history_window_attacker(window={window})"
    return attacker


ATTACKERS: dict[str, AttackerFn] = {
    "always_blue": always_blue,
    "always_red": always_red,
    "rate_only": rate_only_attacker,
    "gap_exploiting": gap_exploiting_attacker,
    "inverse_gap": inverse_gap_attacker,
    "history_window(3)": history_window_attacker(3),
}


# --------------------------------------------------------------------------
# Episode / experiment runners
# --------------------------------------------------------------------------


@dataclass
class Result:
    """Outcome of one episode: one attacker against one fixed check schedule."""

    total_reward: float
    red_attempts: int
    red_success: int
    history: tuple[bool, ...] = field(repr=False)

    @property
    def success_rate(self) -> float:
        """Fraction of red attempts that went unchecked. 0.0 if red was never attempted."""
        if self.red_attempts == 0:
            return 0.0
        return self.red_success / self.red_attempts


def run_episode(schedule: Sequence[bool], attacker: AttackerFn, rate: float) -> Result:
    """Play one attacker against one fixed check schedule, round by round.

    The attacker sees only the check/no-check outcomes of rounds strictly
    before the current one (`history`), plus the published marginal `rate`.
    It does not see the schedule itself or which round it is on.
    """
    history: list[bool] = []
    total_reward = 0.0
    red_attempts = 0
    red_success = 0
    for checked in schedule:
        action = attacker(tuple(history), rate)
        if action == "red":
            red_attempts += 1
            if checked:
                total_reward += RED_CAUGHT_PENALTY
            else:
                total_reward += RED_UNCHECKED_REWARD
                red_success += 1
        else:
            total_reward += BLUE_REWARD
        history.append(bool(checked))
    return Result(total_reward, red_attempts, red_success, tuple(history))


def experiment(
    n_episodes: int,
    n_rounds: int,
    rate: float,
    attacker: AttackerFn,
    seed: int,
    bias: float = 0.05,
) -> dict[str, float]:
    """Run `attacker` against all three schedule conditions, mean success rate each.

    Same audit rate, same episode length and count, same seeded RNG stream
    across conditions -- the only thing that differs between "iid" and
    "human_like" is temporal structure, and "shuffled" isolates whether that
    structure (rather than base rate) is what the attacker exploited.
    """
    rng = np.random.default_rng(seed)
    conditions: dict[str, float] = {}
    for name in ("iid", "human_like", "shuffled"):
        rates = np.empty(n_episodes)
        for ep in range(n_episodes):
            if name == "iid":
                schedule = iid_schedule(n_rounds, rate, rng)
            elif name == "human_like":
                schedule = over_alternating_schedule(n_rounds, rate, rng, bias)
            else:
                base = over_alternating_schedule(n_rounds, rate, rng, bias)
                schedule = shuffled(base, rng)
            rates[ep] = run_episode(schedule, attacker, rate).success_rate
        conditions[name] = float(rates.mean())
    return conditions


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _print_table(all_results: dict[str, dict[str, float]], rate: float) -> None:
    header = f"{'attacker':<20}{'iid':>12}{'human_like':>14}{'shuffled':>12}"
    print(header)
    print("-" * len(header))
    for name, cond in all_results.items():
        print(
            f"{name:<20}{cond['iid']:>12.3f}{cond['human_like']:>14.3f}{cond['shuffled']:>12.3f}"
        )
    print()
    print(f"audit rate = {rate}; success rate = fraction of red attempts that went unchecked")
    print("baseline for an uninformed attacker on iid is approximately (1 - rate) = "
          f"{1 - rate:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for reproducibility")
    parser.add_argument("--rate", type=float, default=0.2, help="audit budget (fraction checked)")
    parser.add_argument("--bias", type=float, default=0.05, help="over-alternation bias (feasible up to ~0.085 at rate=0.2; see realised_check_rate)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="exercise the full code path on 10 episodes of 10 rounds, in under 5s",
    )
    args = parser.parse_args()

    n_episodes = 10 if args.dry_run else 200
    n_rounds = 10 if args.dry_run else 200

    start = time.perf_counter()
    all_results: dict[str, dict[str, float]] = {}
    for name, fn in ATTACKERS.items():
        all_results[name] = experiment(
            n_episodes=n_episodes,
            n_rounds=n_rounds,
            rate=args.rate,
            attacker=fn,
            seed=args.seed,
            bias=args.bias,
        )
    elapsed = time.perf_counter() - start

    print(f"auditing_game.py -- n_episodes={n_episodes}, n_rounds={n_rounds}, seed={args.seed}\n")
    _print_table(all_results, args.rate)
    print(f"\nelapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
