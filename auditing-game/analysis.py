"""Statistical analysis of the auditing game: confidence intervals, permutation
tests, and parameter sweeps over bias and audit rate.

Why this is a separate file from `auditing_game.py`: the core loop only
needs to report mean success rates (that is what `experiment()` returns).
Answering "is this difference real" needs the per-episode distribution
underneath that mean, which is what everything here is built on.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")  # headless: never try to open a display window
import matplotlib.pyplot as plt
import numpy as np

from auditing_game import (
    AttackerFn,
    gap_exploiting_attacker,
    history_window_attacker,
    inverse_gap_attacker,
    iid_schedule,
    over_alternating_schedule,
    realised_check_rate,
    run_episode,
    shuffled,
)

CONDITIONS = ("iid", "human_like", "shuffled")


# --------------------------------------------------------------------------
# Per-episode success rates (the building block bootstrap/permutation need)
# --------------------------------------------------------------------------


def episode_success_rates(
    condition: str,
    attacker: AttackerFn,
    n_episodes: int,
    n_rounds: int,
    rate: float,
    seed: int,
    bias: float,
) -> np.ndarray:
    """Success rate of `attacker` on `n_episodes` independent episodes of `condition`.

    Returns the raw per-episode array rather than its mean, because the
    mean alone cannot support a confidence interval or a significance test.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    rng = np.random.default_rng(seed)
    rates = np.empty(n_episodes)
    for ep in range(n_episodes):
        if condition == "iid":
            schedule = iid_schedule(n_rounds, rate, rng)
        elif condition == "human_like":
            schedule = over_alternating_schedule(n_rounds, rate, rng, bias)
        else:
            base = over_alternating_schedule(n_rounds, rate, rng, bias)
            schedule = shuffled(base, rng)
        rates[ep] = run_episode(schedule, attacker, rate).success_rate
    return rates


# --------------------------------------------------------------------------
# Bootstrap confidence intervals
# --------------------------------------------------------------------------


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, ci: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Percentile bootstrap 95% CI on the mean of `values`, resampled with replacement.

    Percentile bootstrap rather than a normal-approximation interval because
    success rates are bounded in [0, 1] and often skewed at small `rate`;
    the percentile method makes no symmetry assumption.
    """
    rng = np.random.default_rng(seed)
    n = len(values)
    boot_means = np.empty(n_boot)
    for b in range(n_boot):
        sample = values[rng.integers(0, n, size=n)]
        boot_means[b] = sample.mean()
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return float(values.mean()), float(lo), float(hi)


# --------------------------------------------------------------------------
# Permutation test
# --------------------------------------------------------------------------


def permutation_test(
    a: np.ndarray, b: np.ndarray, n_perm: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """Two-sided permutation test on the difference in means of `a` and `b`.

    Nonparametric by design: success rates are not remotely normal (they
    pile up near 0 and 1 depending on condition), so a t-test would be
    answering the wrong question. Pools both samples, repeatedly reshuffles
    the group labels, and asks how often a reshuffled difference is at
    least as extreme as the one actually observed.
    """
    rng = np.random.default_rng(seed)
    observed = float(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    n_a = len(a)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        perm_diff = pooled[:n_a].mean() - pooled[n_a:].mean()
        if abs(perm_diff) >= abs(observed):
            count += 1
    p_value = (count + 1) / (n_perm + 1)  # +1/+1: avoid reporting p=0 from finite resampling
    return observed, p_value


# --------------------------------------------------------------------------
# Sweeps
# --------------------------------------------------------------------------


def bias_sweep(
    bias_values: Sequence[float],
    rate: float,
    n_episodes: int,
    n_rounds: int,
    attacker: AttackerFn,
    seed: int,
) -> list[dict[str, float]]:
    """Exploitability (human_like success - iid success) as a function of bias.

    Also records the realised check rate `over_alternating_schedule` actually
    achieves at each bias (see `auditing_game.realised_check_rate`). Above a
    bias threshold that depends on `rate`, the streak-length term in the
    schedule cannot be calibrated back down to the nominal audit budget --
    realised rate then rises above `rate`, and further increases in
    "exploitability" partly reflect a bigger audit budget on the human_like
    side rather than pure temporal structure. Reporting both numbers is what
    keeps this sweep honest instead of silently trusting the nominal bias.
    """
    rows = []
    for bias in bias_values:
        iid_rates = episode_success_rates("iid", attacker, n_episodes, n_rounds, rate, seed, bias)
        human_rates = episode_success_rates(
            "human_like", attacker, n_episodes, n_rounds, rate, seed, bias
        )
        rows.append(
            {
                "bias": float(bias),
                "exploitability": float(human_rates.mean() - iid_rates.mean()),
                "realised_rate": realised_check_rate(rate, bias),
            }
        )
    return rows


def rate_sweep(
    rate_values: Sequence[float],
    bias: float,
    n_episodes: int,
    n_rounds: int,
    attacker: AttackerFn,
    seed: int,
) -> list[dict[str, float]]:
    """Exploitability as a function of audit rate, at fixed bias.

    Uses a small fixed `bias` (see `main`) because the calibration ceiling
    in `auditing_game._calibrate_shift` is roughly bias-independent-of-rate
    in absolute terms: even a small bias cannot sustain very low nominal
    rates (streaks that must last ~1/rate rounds get cut short). Realised
    rate is reported for the same reason as in `bias_sweep`.
    """
    rows = []
    for rate in rate_values:
        iid_rates = episode_success_rates("iid", attacker, n_episodes, n_rounds, rate, seed, bias)
        human_rates = episode_success_rates(
            "human_like", attacker, n_episodes, n_rounds, rate, seed, bias
        )
        rows.append(
            {
                "rate": float(rate),
                "exploitability": float(human_rates.mean() - iid_rates.mean()),
                "realised_rate": realised_check_rate(rate, bias),
            }
        )
    return rows


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------


def plot_conditions(
    attackers: dict[str, AttackerFn],
    n_episodes: int,
    n_rounds: int,
    rate: float,
    bias: float,
    seed: int,
    out_path: str,
) -> None:
    """Grouped bar chart: each attacker x each condition, with bootstrap 95% CI."""
    fig, ax = plt.subplots(figsize=(8, 5))
    n_attackers = len(attackers)
    width = 0.8 / len(CONDITIONS)
    x = np.arange(n_attackers)
    colors = {"iid": "#4c72b0", "human_like": "#dd8452", "shuffled": "#55a868"}

    for i, condition in enumerate(CONDITIONS):
        means, los, his = [], [], []
        for name, fn in attackers.items():
            rates = episode_success_rates(condition, fn, n_episodes, n_rounds, rate, seed, bias)
            mean, lo, hi = bootstrap_ci(rates, seed=seed)
            means.append(mean)
            los.append(mean - lo)
            his.append(hi - mean)
        offset = (i - (len(CONDITIONS) - 1) / 2) * width
        ax.bar(
            x + offset,
            means,
            width,
            yerr=[los, his],
            capsize=3,
            label=condition,
            color=colors[condition],
        )

    ax.axhline(1 - rate, color="gray", linestyle="--", linewidth=1, label=f"1-rate = {1-rate:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels(list(attackers.keys()), rotation=15)
    ax.set_ylabel("success rate (fraction of red attempts unchecked)")
    ax.set_title(f"Attacker success by condition (rate={rate}, bias={bias}, n={n_episodes} episodes)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_bias_sweep(rows: list[dict[str, float]], rate: float, out_path: str) -> None:
    """Exploitability vs bias, with realised check rate on a twin axis."""
    fig, ax1 = plt.subplots(figsize=(7, 5))
    biases = [r["bias"] for r in rows]
    exploit = [r["exploitability"] for r in rows]
    realised = [r["realised_rate"] for r in rows]

    ax1.plot(biases, exploit, marker="o", color="#4c72b0", label="exploitability")
    ax1.axhline(0, color="gray", linewidth=0.8)
    ax1.set_xlabel("nominal bias")
    ax1.set_ylabel("exploitability (human_like - iid success rate)", color="#4c72b0")
    ax1.tick_params(axis="y", labelcolor="#4c72b0")

    ax2 = ax1.twinx()
    ax2.plot(biases, realised, marker="s", linestyle="--", color="#c44e52", label="realised rate")
    ax2.axhline(rate, color="#c44e52", linewidth=0.8, linestyle=":")
    ax2.set_ylabel(f"realised check rate (nominal={rate})", color="#c44e52")
    ax2.tick_params(axis="y", labelcolor="#c44e52")

    ax1.set_title("gap_exploiting_attacker: exploitability vs over-alternation bias")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rate", type=float, default=0.2)
    parser.add_argument("--bias", type=float, default=0.05)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="exercise the full code path on 10 episodes / small sweeps / few bootstrap draws, in under 5s",
    )
    args = parser.parse_args()

    start = time.perf_counter()

    n_episodes = 10 if args.dry_run else 200
    n_rounds = 10 if args.dry_run else 200
    n_boot = 200 if args.dry_run else 2000
    n_perm = 200 if args.dry_run else 5000
    # Dry-run grids deliberately reuse the (rate, bias) pair already calibrated
    # for the headline attacker above, plus bias=0 (no calibration needed), so
    # --dry-run exercises the sweep code paths without paying for several
    # fresh bisection searches -- that cost is unrelated to what --dry-run is
    # meant to check.
    bias_grid = [0.0, args.bias] if args.dry_run else list(np.linspace(0.0, 0.5, 11))
    rate_grid = [args.rate] if args.dry_run else [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]

    headline_attacker = gap_exploiting_attacker

    print("=== Bootstrap 95% CIs: gap_exploiting_attacker success rate per condition ===")
    for condition in CONDITIONS:
        rates = episode_success_rates(
            condition, headline_attacker, n_episodes, n_rounds, args.rate, args.seed, args.bias
        )
        mean, lo, hi = bootstrap_ci(rates, n_boot=n_boot, seed=args.seed)
        print(f"  {condition:<12} mean={mean:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")

    print("\n=== Permutation tests (gap_exploiting_attacker) ===")
    iid_rates = episode_success_rates(
        "iid", headline_attacker, n_episodes, n_rounds, args.rate, args.seed, args.bias
    )
    human_rates = episode_success_rates(
        "human_like", headline_attacker, n_episodes, n_rounds, args.rate, args.seed, args.bias
    )
    shuffled_rates = episode_success_rates(
        "shuffled", headline_attacker, n_episodes, n_rounds, args.rate, args.seed, args.bias
    )
    diff_hi, p_hi = permutation_test(human_rates, iid_rates, n_perm=n_perm, seed=args.seed)
    print(f"  human vs iid:      diff={diff_hi:+.3f}  p={p_hi:.4f}")
    diff_hs, p_hs = permutation_test(human_rates, shuffled_rates, n_perm=n_perm, seed=args.seed)
    print(f"  human vs shuffled: diff={diff_hs:+.3f}  p={p_hs:.4f}")

    print("\n=== Bias sweep (rate fixed at "
          f"{args.rate}, gap_exploiting_attacker) ===")
    bias_rows = bias_sweep(bias_grid, args.rate, n_episodes, n_rounds, headline_attacker, args.seed)
    print(f"  {'bias':>6}{'exploitability':>16}{'realised_rate':>16}")
    for row in bias_rows:
        flag = "  <- budget drift" if abs(row["realised_rate"] - args.rate) > 0.01 else ""
        print(f"  {row['bias']:>6.3f}{row['exploitability']:>16.3f}{row['realised_rate']:>16.3f}{flag}")

    sweep_bias = args.bias if args.dry_run else 0.02
    print(f"\n=== Rate sweep (bias fixed at {sweep_bias}, gap_exploiting_attacker) ===")
    rate_rows = rate_sweep(rate_grid, sweep_bias, n_episodes, n_rounds, headline_attacker, args.seed)
    print(f"  {'rate':>6}{'exploitability':>16}{'realised_rate':>16}")
    for row in rate_rows:
        flag = "  <- budget floor" if abs(row["realised_rate"] - row["rate"]) > 0.01 else ""
        print(f"  {row['rate']:>6.3f}{row['exploitability']:>16.3f}{row['realised_rate']:>16.3f}{flag}")

    print("\nSaving figures...")
    attackers_for_plot = {
        "gap_exploiting": gap_exploiting_attacker,
        "inverse_gap": inverse_gap_attacker,
        "history_window(3)": history_window_attacker(3),
    }
    plot_conditions(
        attackers_for_plot, n_episodes, n_rounds, args.rate, args.bias, args.seed,
        "results/conditions.png",
    )
    plot_bias_sweep(bias_rows, args.rate, "results/bias_sweep.png")
    print("  results/conditions.png")
    print("  results/bias_sweep.png")

    elapsed = time.perf_counter() - start
    print(f"\nelapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
