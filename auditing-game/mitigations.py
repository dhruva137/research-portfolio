"""Schedule mitigations: can an auditor keep a human-run inspection process while
removing the temporal structure `gap_exploiting_attacker` and
`history_window_attacker` exploit?

Three mitigations, in increasing order of how much they touch the human
schedule:
- `machine_random` throws the human schedule away entirely and checks iid.
- `blocked_random` keeps a fixed number of checks per block (so a human
  auditor can still point to "we checked 4 times this week") but randomises
  their position within the block.
- `hybrid` keeps the human schedule mostly intact and only occasionally
  overrides it with a fresh random draw.

The question each is trying to answer: how much of the human process do you
have to give up before the exploit goes away?
"""

from __future__ import annotations

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from auditing_game import (
    AttackerFn,
    gap_exploiting_attacker,
    history_window_attacker,
    iid_schedule,
    over_alternating_schedule,
    run_episode,
)


# --------------------------------------------------------------------------
# Mitigation schedule generators
# --------------------------------------------------------------------------


def machine_random(n_rounds: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """iid at the target rate -- the simplest possible fix, if a human auditor
    is willing to be replaced by a random-number generator for scheduling
    purposes. Thin wrapper over `iid_schedule` kept as its own name because
    in this file it is being evaluated as a mitigation, not a baseline.
    """
    return iid_schedule(n_rounds, rate, rng)


def blocked_random(
    n_rounds: int, rate: float, rng: np.random.Generator, block_size: int
) -> np.ndarray:
    """Fixed number of checks per block, randomly placed within the block.

    Preserves a per-block audit count a human auditor can point to (e.g.
    "we check 4 times every 20 rounds") while destroying the round-to-round
    dependency that `gap_exploiting_attacker` exploits, since within a block
    checks are placed uniformly at random.
    """
    checks_per_block = round(block_size * rate)
    checks = np.zeros(n_rounds, dtype=bool)
    for start in range(0, n_rounds, block_size):
        end = min(start + block_size, n_rounds)
        this_block = end - start
        k = min(checks_per_block, this_block)
        if k <= 0:
            continue
        positions = rng.choice(this_block, size=k, replace=False)
        checks[start + positions] = True
    return checks


def hybrid(
    human_schedule: np.ndarray, injection_rate: float, rng: np.random.Generator
) -> np.ndarray:
    """Insert machine randomness into a human sequence.

    With probability `injection_rate` per round, replace the human
    auditor's decision with a fresh coin flip at the human schedule's own
    empirical rate; otherwise keep the human decision. This is meant to
    model a light-touch fix: most rounds are still exactly what the human
    auditor would have done, but often enough a round is unpredictably
    overridden that an attacker cannot rely on a pattern surviving from one
    round to the next.
    """
    human_rate = float(human_schedule.mean())
    n = len(human_schedule)
    inject = rng.random(n) < injection_rate
    fresh = rng.random(n) < human_rate
    return np.where(inject, fresh, human_schedule).astype(bool)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def evaluate_mitigation(
    schedule_fn,
    attacker: AttackerFn,
    n_episodes: int,
    n_rounds: int,
    rate: float,
    seed: int,
) -> dict[str, float]:
    """Mean attacker success rate and mean realised check rate over `n_episodes`.

    Realised check rate is reported alongside success rate because a
    mitigation that drifts away from the target audit budget "wins" for the
    wrong reason -- the point is closing the exploit at the *same* budget,
    not spending more of it.
    """
    rng = np.random.default_rng(seed)
    success_rates = np.empty(n_episodes)
    check_rates = np.empty(n_episodes)
    for ep in range(n_episodes):
        schedule = schedule_fn(rng)
        result = run_episode(schedule, attacker, rate)
        success_rates[ep] = result.success_rate
        check_rates[ep] = np.mean(schedule)
    return {
        "success_rate": float(success_rates.mean()),
        "realised_rate": float(check_rates.mean()),
    }


def run_all(n_episodes: int, n_rounds: int, rate: float, bias: float, seed: int) -> dict:
    """Evaluate every mitigation against every target attacker, plus the
    unmitigated human_like schedule as the thing being fixed and iid as the
    reference floor.
    """
    attackers = {
        "gap_exploiting": gap_exploiting_attacker,
        "history_window(3)": history_window_attacker(3),
    }
    schedules = {
        "human_like (unmitigated)": lambda rng: over_alternating_schedule(
            n_rounds, rate, rng, bias
        ),
        "iid (reference)": lambda rng: iid_schedule(n_rounds, rate, rng),
        "machine_random": lambda rng: machine_random(n_rounds, rate, rng),
        "blocked_random(block=10)": lambda rng: blocked_random(n_rounds, rate, rng, block_size=10),
        "hybrid(injection=0.3)": lambda rng: hybrid(
            over_alternating_schedule(n_rounds, rate, rng, bias), 0.3, rng
        ),
    }

    results: dict[str, dict[str, dict[str, float]]] = {}
    for sched_name, sched_fn in schedules.items():
        results[sched_name] = {}
        for att_name, att_fn in attackers.items():
            # Fresh attacker instance per (schedule, attacker) pair: history_window
            # closures cache state keyed on shrinking history length, and reusing
            # one instance across independent evaluate_mitigation runs is fine
            # (each episode resets it), but a fresh instance keeps this explicit.
            fn = history_window_attacker(3) if att_name.startswith("history_window") else att_fn
            results[sched_name][att_name] = evaluate_mitigation(
                sched_fn, fn, n_episodes, n_rounds, rate, seed
            )
    return results


# --------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------


def plot_mitigations(results: dict, rate: float, out_path: str) -> None:
    schedule_names = list(results.keys())
    attacker_names = list(next(iter(results.values())).keys())

    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / len(attacker_names)
    x = np.arange(len(schedule_names))
    colors = ["#4c72b0", "#dd8452"]

    for i, att_name in enumerate(attacker_names):
        means = [results[s][att_name]["success_rate"] for s in schedule_names]
        offset = (i - (len(attacker_names) - 1) / 2) * width
        ax.bar(x + offset, means, width, label=att_name, color=colors[i % len(colors)])

    ax.axhline(1 - rate, color="gray", linestyle="--", linewidth=1, label=f"1-rate = {1-rate:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels(schedule_names, rotation=20, ha="right")
    ax.set_ylabel("attacker success rate")
    ax.set_title(f"Mitigations vs exploiting attackers (rate={rate})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _print_table(results: dict) -> None:
    schedule_names = list(results.keys())
    attacker_names = list(next(iter(results.values())).keys())
    col_w = 20
    header = f"{'schedule':<28}" + "".join(f"{a:>{col_w}}" for a in attacker_names) + f"{'realised rate':>16}"
    print(header)
    print("-" * len(header))
    for s in schedule_names:
        row = f"{s:<28}"
        for a in attacker_names:
            row += f"{results[s][a]['success_rate']:>{col_w}.3f}"
        realised = np.mean([results[s][a]["realised_rate"] for a in attacker_names])
        row += f"{realised:>16.3f}"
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
    results = run_all(n_episodes, n_rounds, args.rate, args.bias, args.seed)
    elapsed = time.perf_counter() - start

    print(f"mitigations.py -- n_episodes={n_episodes}, n_rounds={n_rounds}, rate={args.rate}, bias={args.bias}\n")
    _print_table(results)
    print(
        "\nsuccess rate = fraction of red attempts unchecked; realised rate = mean fraction "
        "of rounds actually checked (should stay close to the target rate above)"
    )

    plot_mitigations(results, args.rate, "results/mitigations.png")
    print("\nSaved results/mitigations.png")
    print(f"elapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
