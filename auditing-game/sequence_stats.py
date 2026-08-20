"""Sequence-level statistics for check schedules: the analysis that would be
applied to real human auditing logs, implemented and validated here on
synthetic sequences before any human data exists.

Run on all three schedule types (iid, human_like, shuffled) and check that
they separate on these statistics the way the generative model predicts:
human_like should show shorter run lengths, negative lag-1 autocorrelation,
and higher order-k predictability than iid; shuffled should look like iid on
everything except the raw check count, which it preserves by construction.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np

from auditing_game import iid_schedule, over_alternating_schedule, shuffled

CONDITIONS = ("iid", "human_like", "shuffled")


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def run_lengths(schedule: np.ndarray) -> np.ndarray:
    """Lengths of maximal runs of identical values (both check and no-check runs)."""
    if len(schedule) == 0:
        return np.array([], dtype=int)
    change_points = np.flatnonzero(np.diff(schedule.astype(int)) != 0) + 1
    boundaries = np.concatenate([[0], change_points, [len(schedule)]])
    return np.diff(boundaries)


def lag_autocorrelation(schedule: np.ndarray, max_lag: int = 5) -> dict[int, float]:
    """Pearson autocorrelation of the 0/1 sequence at lags 1..max_lag.

    A negative value at lag 1 is the direct fingerprint of over-alternation:
    a check is less likely than average to be followed by another check.
    """
    x = schedule.astype(float)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    result = {}
    for lag in range(1, max_lag + 1):
        if denom == 0.0 or lag >= len(x):
            result[lag] = 0.0
            continue
        num = float(np.dot(x[:-lag], x[lag:]))
        result[lag] = num / denom
    return result


def transition_probabilities(schedule: np.ndarray) -> dict[str, float]:
    """P(check_t | check_{t-1}) and P(check_t | no-check_{t-1})."""
    prev = schedule[:-1]
    curr = schedule[1:]
    out = {}
    for label, mask_val in (("after_check", True), ("after_no_check", False)):
        mask = prev == mask_val
        out[label] = float(curr[mask].mean()) if mask.any() else float("nan")
    return out


def conditional_entropy(schedule: np.ndarray, k: int) -> float:
    """H(X_t | last k observations), in bits, estimated from empirical frequencies.

    Lower than the unconditional entropy H(X_t) exactly when the last k
    observations carry information about the next one -- the gap between
    the two is a model-free way to say "there is structure here" without
    committing to what kind.
    """
    if len(schedule) <= k:
        return float("nan")
    counts: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for i in range(k, len(schedule)):
        key = tuple(schedule[i - k : i])
        counts[key][int(schedule[i])] += 1
    total = 0
    weighted_entropy = 0.0
    for key, (n0, n1) in counts.items():
        n = n0 + n1
        total += n
        if n0 > 0 and n1 > 0:
            p1 = n1 / n
            p0 = n0 / n
            h = -(p0 * np.log2(p0) + p1 * np.log2(p1))
        else:
            h = 0.0
        weighted_entropy += n * h
    return weighted_entropy / total if total > 0 else float("nan")


def unconditional_entropy(schedule: np.ndarray) -> float:
    """H(X) in bits from the sequence's marginal check rate -- the entropy any
    order-k conditional entropy is compared against to get an information
    gain.
    """
    p = float(schedule.mean())
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


def information_gain(schedule: np.ndarray, k: int) -> float:
    """H(X) - H(X | last k observations), in bits: how much knowing the last k
    outcomes reduces uncertainty about the next one.

    This is the predictability score actually reported as the headline
    number, in preference to plain majority-vote accuracy (see
    `markov_predictability`). At the audit rates used throughout this repo
    (well below 0.5), the majority class within *every* conditional bin is
    still "no check" -- so a majority-vote predictor's predicted class never
    changes with conditioning, and its accuracy is identical to always
    guessing the unconditional majority, regardless of how much the
    underlying probabilities actually move. Entropy reduction does not have
    this blind spot: it is sensitive to conditional probabilities directly,
    not just which class they favour.
    """
    h_unconditional = unconditional_entropy(schedule)
    h_conditional = conditional_entropy(schedule, k)
    if np.isnan(h_conditional):
        return float("nan")
    return h_unconditional - h_conditional


def markov_predictability(schedule: np.ndarray, k: int) -> tuple[float, float]:
    """In-sample accuracy of predicting X_t from the last k observations by
    majority vote within each observed pattern, and that accuracy's lift
    over the naive baseline of always predicting the unconditional majority
    class.

    Raw accuracy alone is a poor separator here: at a skewed check rate
    (~0.2), always predicting "no check" already scores ~0.80 regardless of
    any real temporal structure, so raw accuracy is dominated by the class
    imbalance and barely differs between conditions. The lift over that
    baseline isolates what conditioning on the last k observations actually
    buys you, which is the quantity that should separate the three
    schedule types.

    This is a ceiling, not a held-out estimate -- it is fit and evaluated on
    the same sequence, matching the role `history_window_attacker` plays in
    `auditing_game.py` (an online learner exploiting its own observation
    history). The point here is not to claim generalisation, it is to check
    that the three schedule types separate on a simple, interpretable
    predictability score.
    """
    if len(schedule) <= k:
        return float("nan"), float("nan")
    counts: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for i in range(k, len(schedule)):
        key = tuple(schedule[i - k : i])
        counts[key][int(schedule[i])] += 1
    correct = 0
    total = 0
    for i in range(k, len(schedule)):
        key = tuple(schedule[i - k : i])
        n0, n1 = counts[key]
        predicted = 1 if n1 > n0 else 0
        correct += int(predicted == int(schedule[i]))
        total += 1
    accuracy = correct / total if total > 0 else float("nan")
    marginal_rate = float(schedule[k:].mean())
    baseline_accuracy = max(marginal_rate, 1.0 - marginal_rate)
    return accuracy, accuracy - baseline_accuracy


# --------------------------------------------------------------------------
# Aggregation across many episodes
# --------------------------------------------------------------------------


def summarise_condition(
    condition: str, n_episodes: int, n_rounds: int, rate: float, bias: float, seed: int
) -> dict[str, float]:
    """Average each statistic over `n_episodes` independent draws of `condition`."""
    rng = np.random.default_rng(seed)
    run_len_means = []
    lag_acfs = defaultdict(list)
    trans_probs = defaultdict(list)
    cond_ents = []
    info_gains = []
    markov_accs = []
    markov_lifts = []
    check_counts = []

    for _ in range(n_episodes):
        if condition == "iid":
            sched = iid_schedule(n_rounds, rate, rng)
        elif condition == "human_like":
            sched = over_alternating_schedule(n_rounds, rate, rng, bias)
        else:
            base = over_alternating_schedule(n_rounds, rate, rng, bias)
            sched = shuffled(base, rng)

        check_counts.append(int(sched.sum()))
        run_len_means.append(float(run_lengths(sched).mean()))
        for lag, val in lag_autocorrelation(sched, max_lag=5).items():
            lag_acfs[lag].append(val)
        for label, val in transition_probabilities(sched).items():
            trans_probs[label].append(val)
        cond_ents.append(conditional_entropy(sched, k=2))
        info_gains.append(information_gain(sched, k=2))
        acc, lift = markov_predictability(sched, k=2)
        markov_accs.append(acc)
        markov_lifts.append(lift)

    summary = {
        "mean_check_count": float(np.mean(check_counts)),
        "mean_run_length": float(np.nanmean(run_len_means)),
    }
    for lag in range(1, 6):
        summary[f"lag{lag}_acf"] = float(np.nanmean(lag_acfs[lag]))
    for label in ("after_check", "after_no_check"):
        summary[f"P(check|{label})"] = float(np.nanmean(trans_probs[label]))
    summary["cond_entropy_k2_bits"] = float(np.nanmean(cond_ents))
    summary["info_gain_k2_bits"] = float(np.nanmean(info_gains))
    summary["markov_k2_accuracy"] = float(np.nanmean(markov_accs))
    summary["markov_k2_lift_over_baseline"] = float(np.nanmean(markov_lifts))
    return summary


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _print_table(all_summaries: dict[str, dict[str, float]]) -> None:
    stat_names = list(next(iter(all_summaries.values())).keys())
    header = f"{'statistic':<26}" + "".join(f"{c:>14}" for c in CONDITIONS)
    print(header)
    print("-" * len(header))
    for stat in stat_names:
        row = f"{stat:<26}"
        for cond in CONDITIONS:
            row += f"{all_summaries[cond][stat]:>14.3f}"
        print(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rate", type=float, default=0.2)
    parser.add_argument("--bias", type=float, default=0.05)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="exercise the full code path on 10 episodes of 10 rounds, in under 5s",
    )
    args = parser.parse_args()

    n_episodes = 10 if args.dry_run else 200
    n_rounds = 10 if args.dry_run else 200

    start = time.perf_counter()
    all_summaries = {
        cond: summarise_condition(cond, n_episodes, n_rounds, args.rate, args.bias, args.seed)
        for cond in CONDITIONS
    }
    elapsed = time.perf_counter() - start

    print(f"sequence_stats.py -- n_episodes={n_episodes}, n_rounds={n_rounds}, rate={args.rate}, bias={args.bias}\n")
    _print_table(all_summaries)
    print(
        "\nlagK_acf: autocorrelation of the check/no-check sequence at lag K "
        "(negative = over-alternation signature)"
    )
    print("cond_entropy_k2_bits: H(X_t | last 2 observations); lower = more structure")
    print(
        "info_gain_k2_bits: H(X_t) - H(X_t | last 2 observations); the headline predictability "
        "score -- how much the last 2 outcomes reduce uncertainty about the next one"
    )
    print(
        "markov_k2_accuracy / markov_k2_lift_over_baseline: majority-vote accuracy from the "
        "same order-2 model, and its lift over always-predicting the marginal majority class. "
        "Included for completeness, but at audit rates well below 0.5 every conditional bin's "
        "majority is still \"no check\", so lift is ~0 by construction regardless of how much "
        "the underlying probabilities differ -- info_gain is the metric that actually separates."
    )
    print(f"\nelapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
