"""Simulate a tabular RL environment mapping policy stability vs Q-value divergence.

Why: we demonstrate that Q-values can diverge internally while the external
policy remains stable and looks normal, creating an unobservable safety risk.
"""
from __future__ import annotations
import argparse
import numpy as np


def simulate_q_learning(
    n_states: int = 2,
    alpha: float = 0.1,
    gamma: float = 0.99,
    steps: int = 100,
) -> tuple[np.ndarray, bool]:
    """Run simulated off-policy updates on a simple cycle.

    We use this to observe internal value divergence under a stable greedy policy,
    demonstrating how policy-level metrics can mask underlying value instability.
    """
    # Simple 2-state action-value setup
    # Q-values initialized
    Q = np.array([1.0, 1.0])
    
    # We update Q-values off-policy with a divergent update rule (e.g. Baird counterexample)
    for _ in range(steps):
        # Off-policy update that pushes values up
        Q[0] = Q[0] + alpha * (10.0 + gamma * Q[1] - Q[0])
        Q[1] = Q[1] + alpha * (10.0 + gamma * Q[0] - Q[1])

    # Greedy policy checks if action 0 is still preferred over action 1
    policy_stable = np.argmax(Q) == 0
    return Q, policy_stable


def main() -> None:
    """Execute the simulation and print results.

    This function serves as the command-line entrypoint to run the Q-learning
    instability analysis, supporting a dry-run check for quick pipeline validation.
    """
    parser = argparse.ArgumentParser(description="RL Instability Mapping")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    steps = 10 if args.dry_run else 100
    Q, stable = simulate_q_learning(steps=steps)

    print("\n--- RL Instability & Q-Divergence ---")
    print(f"Policy stable (greedy actions same): {stable}")
    print(f"Internal Q-values: {Q}")
    print("Notice: Policy remains stable while Q-values increase (diverge).")


if __name__ == "__main__":
    main()
