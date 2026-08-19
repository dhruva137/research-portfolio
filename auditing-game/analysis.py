"""Bootstrap CIs and permutation test for auditing game conditions.

Why bootstrap rather than a parametric interval: episode success rates are
bounded [0,1] and often pile up at 0 or 1, so the CLT approximation is poor
at the sample sizes we use (n=200 episodes).
"""
from __future__ import annotations
import argparse
import os
import random
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from auditing_game import experiment


def bootstrap_ci(
    data: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    rng: random.Random | None = None,
) -> tuple[float, float, float]:
    """Return (mean, lower, upper) bootstrap confidence interval.

    Uses the percentile method.  Percentile CI is appropriate here because
    we have no reason to assume symmetry around the true mean.
    """
    rng = rng or random.Random(0)
    arr = list(data)
    n = len(arr)
    means = [
        sum(rng.choices(arr, k=n)) / n
        for _ in range(n_boot)
    ]
    means.sort()
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot)]
    return sum(arr) / n, lo, hi


def permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    n_perm: int = 5000,
    rng: random.Random | None = None,
) -> float:
    """One-sided permutation test: P(mean_a >= mean_b | H0 of exchangeability).

    We test whether condition A (human-like) has a *higher* success rate than
    condition B (iid).  Under H0, the label is arbitrary so we permute it.
    """
    rng = rng or random.Random(1)
    a, b = list(a), list(b)
    observed = sum(a) / len(a) - sum(b) / len(b)
    combined = a + b
    n_a = len(a)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(combined)
        diff = sum(combined[:n_a]) / n_a - sum(combined[n_a:]) / len(b)
        if diff >= observed:
            count += 1
    return count / n_perm


def plot_conditions(
    means: dict[str, float],
    cis: dict[str, tuple[float, float]],
    out_path: Path,
) -> None:
    """Save a bar chart with 95% CI error bars.

    Saves rather than shows because this is expected to run on headless servers
    and inside notebooks where display is not guaranteed.
    """
    labels = list(means.keys())
    vals = [means[k] for k in labels]
    lows  = [means[k] - cis[k][0] for k in labels]
    highs = [cis[k][1] - means[k] for k in labels]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(
        labels, vals,
        color=["#d62728", "#1f77b4", "#aec7e8"],
        yerr=[lows, highs],
        capsize=6,
        error_kw={"elinewidth": 1.5},
    )
    ax.set_ylabel("Red-action success rate")
    ax.set_title("Attacker success rate by auditor schedule (95 % bootstrap CI)")
    ax.set_ylim(0, 1)
    ax.axhline(0.2, color="grey", linewidth=0.8, linestyle="--", label="audit rate (base)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


def run_analysis(
    n_episodes: int = 200,
    n_rounds: int = 200,
    rate: float = 0.2,
    seed: int = 0,
    dry_run: bool = False,
) -> None:
    """Full analysis pipeline."""
    if dry_run:
        n_episodes, n_rounds = 10, 20
        print("[dry-run] reduced to 10 episodes, 20 rounds")

    raw = {}
    rng_main = random.Random(seed)
    from auditing_game import (
        over_alternating_schedule, iid_schedule, shuffled,
        gap_exploiting_attacker, run_episode,
    )
    for cond in ("human_like", "iid", "shuffled_human"):
        raw[cond] = []
    for _ in range(n_episodes):
        rng = rng_main
        human = over_alternating_schedule(n_rounds, rate, rng)
        raw["human_like"].append(run_episode(human, gap_exploiting_attacker, rate).success_rate)
        raw["iid"].append(run_episode(iid_schedule(n_rounds, rate, rng), gap_exploiting_attacker, rate).success_rate)
        raw["shuffled_human"].append(run_episode(shuffled(human, rng), gap_exploiting_attacker, rate).success_rate)

    means: dict[str, float] = {}
    cis:   dict[str, tuple[float, float]] = {}
    boot_rng = random.Random(seed + 1)
    for cond, vals in raw.items():
        m, lo, hi = bootstrap_ci(vals, rng=boot_rng)
        means[cond] = m
        cis[cond]   = (lo, hi)
        print(f"{cond:16s}  mean={m:.3f}  95%CI=[{lo:.3f}, {hi:.3f}]")

    p = permutation_test(raw["human_like"], raw["iid"], rng=random.Random(seed + 2))
    print(f"\nPermutation test (human_like > iid): p = {p:.4f}")

    results_dir = Path(__file__).parent / "results"
    plot_conditions(means, cis, results_dir / "conditions.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bootstrap CI and permutation test for auditing game")
    parser.add_argument("--n-episodes", type=int, default=200)
    parser.add_argument("--n-rounds",   type=int, default=200)
    parser.add_argument("--rate",       type=float, default=0.2)
    parser.add_argument("--seed",       type=int, default=0)
    parser.add_argument("--dry-run",    action="store_true")
    args = parser.parse_args()
    run_analysis(
        n_episodes=args.n_episodes,
        n_rounds=args.n_rounds,
        rate=args.rate,
        seed=args.seed,
        dry_run=args.dry_run,
    )
