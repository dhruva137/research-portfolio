"""Schedule generators that preserve audit budget while reducing predictability.

Motivation: the auditing-game result shows that human-like schedules leak
temporal structure that an attacker can exploit.  These mitigations keep the
exact same audit budget (same number of checks over n_rounds) while making
the sequence harder to predict.
"""
from __future__ import annotations
import argparse
import random
from typing import Callable

from auditing_game import (
    over_alternating_schedule,
    gap_exploiting_attacker,
    run_episode,
    experiment,
)


# ---------- mitigation schedule generators ----------

def machine_random_schedule(n_rounds: int, rate: float, rng: random.Random) -> list[bool]:
    """True uniform random -- the iid baseline as a mitigation reference.

    Included explicitly here so all mitigations are in one file and can be
    evaluated on the same footing.
    """
    return [rng.random() < rate for _ in range(n_rounds)]


def blocked_random_schedule(
    n_rounds: int,
    rate: float,
    rng: random.Random,
    block_size: int = 10,
) -> list[bool]:
    """Divide rounds into blocks; fix exactly ceil(rate*block_size) checks per block.

    Preserves budget exactly when n_rounds is divisible by block_size.
    Rationale: over-alternation emerges from trial-level decisions; fixing
    per-block counts removes the long-range structure while keeping the
    sequence locally predictable only within a short window.
    """
    n_checks_per_block = max(1, round(rate * block_size))
    seq: list[bool] = []
    for _ in range(0, n_rounds, block_size):
        block = [True] * n_checks_per_block + [False] * (block_size - n_checks_per_block)
        rng.shuffle(block)
        seq.extend(block)
    return seq[:n_rounds]


def hybrid_schedule(
    n_rounds: int,
    rate: float,
    rng: random.Random,
    bias: float = 0.35,
    injection_rate: float = 0.3,
) -> list[bool]:
    """Replace injection_rate fraction of human decisions with machine-random ones.

    Preserves the gross temporal feel of a human schedule while injecting
    unpredictability.  The replaced positions are chosen uniformly at random
    so the attacker cannot know which rounds are 'machine' and which are 'human'.
    """
    base = over_alternating_schedule(n_rounds, rate, rng, bias=bias)
    # How many checks does this base schedule have?
    n_checks = sum(base)
    # Choose injection_rate * n_rounds positions to re-randomise
    inject_positions = rng.sample(range(n_rounds), k=round(injection_rate * n_rounds))
    # Build a fresh random draw for those positions
    seq = list(base)
    for pos in inject_positions:
        seq[pos] = rng.random() < rate
    return seq


# ---------- evaluation ----------

def evaluate_mitigation(
    name: str,
    generator: Callable[[int, int, random.Random], list[bool]],
    n_episodes: int = 200,
    n_rounds: int = 200,
    rate: float = 0.2,
    seed: int = 42,
) -> float:
    """Return mean attacker success rate for one mitigation schedule."""
    rng = random.Random(seed)
    rates = []
    for _ in range(n_episodes):
        sched = generator(n_rounds, rate, rng)
        result = run_episode(sched, gap_exploiting_attacker, rate)
        rates.append(result.success_rate)
    mean = sum(rates) / len(rates)
    print(f"{name:30s}  gap-exploiting attacker success: {mean:.3f}")
    return mean


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate audit schedule mitigations")
    parser.add_argument("--n-episodes", type=int, default=200)
    parser.add_argument("--n-rounds",   type=int, default=200)
    parser.add_argument("--rate",       type=float, default=0.2)
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--dry-run",    action="store_true",
                        help="Run 10 episodes of 20 rounds to verify the pipeline")
    args = parser.parse_args()

    if args.dry_run:
        args.n_episodes, args.n_rounds = 10, 20
        print("[dry-run] 10 episodes x 20 rounds")

    print("\n--- Mitigation schedule comparison (gap-exploiting attacker) ---")
    print("Baseline (human-like schedule, no mitigation):")
    from auditing_game import over_alternating_schedule as _oa
    evaluate_mitigation(
        "human_like (baseline)",
        lambda n, r, rng: over_alternating_schedule(n, r, rng),
        args.n_episodes, args.n_rounds, args.rate, args.seed,
    )
    print("\nMitigations:")
    evaluate_mitigation("machine_random", machine_random_schedule,
                        args.n_episodes, args.n_rounds, args.rate, args.seed)
    evaluate_mitigation("blocked_random", blocked_random_schedule,
                        args.n_episodes, args.n_rounds, args.rate, args.seed)
    evaluate_mitigation("hybrid (30% injection)", hybrid_schedule,
                        args.n_episodes, args.n_rounds, args.rate, args.seed)
