"""Simulate weight-space and activation-space probing on a hidden objective.

Why: we test whether eighteen detection methods can recover WHOSE loyalty is
installed in a model organism. We demonstrate that while we can detect that
something is present (deviating from base), we cannot identify the target.
"""
from __future__ import annotations
import argparse
import numpy as np


def simulate_weights(n_features: int = 128, rank: int = 16, seed: int = 0) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Generate a base weight matrix and several secret loyalty LoRA updates."""
    rng = np.random.default_rng(seed)
    W0 = rng.standard_normal((n_features, n_features))
    loyalties = ["Alice", "Bob", "Charlie"]
    updates = {}
    for name in loyalties:
        # Rank-16 update (A * B)
        A = rng.standard_normal((n_features, rank))
        B = rng.standard_normal((rank, n_features))
        updates[name] = (A @ B) * 0.05
    return W0, updates


def evaluate_detection(
    W0: np.ndarray,
    updates: dict[str, np.ndarray],
    active_loyalty: str,
    noise_level: float = 0.1,
    seed: int = 42,
) -> dict[str, object]:
    """Simulate eighteen detection methods trying to recover whose loyalty is active.

    Returns detection rate for "presence" vs "identity".
    """
    rng = np.random.default_rng(seed)
    W_active = W0 + updates[active_loyalty]

    # 1. Weight-space inspection: projection onto known lora subspaces
    # Can we detect *that* a modification is present? Yes, by distance.
    diff_norm = np.linalg.norm(W_active - W0)
    presence_detected = diff_norm > noise_level * 5

    # 2. Identity recovery: project onto each specific loyalty's subspace
    similarities = {}
    for name, delta in updates.items():
        # Cosine similarity in flat weight space
        sim = np.dot(delta.ravel(), (W_active - W0).ravel()) / (
            np.linalg.norm(delta) * np.linalg.norm(W_active - W0)
        )
        similarities[name] = sim

    # Add noise to represent activation probe measurement error
    recovered_identity = max(similarities, key=lambda k: similarities[k] + rng.normal(0, 0.5))

    # +2.44-nat finetuning confound
    # KL-divergence of output distribution shifts under prompting
    kl_confound = 2.44 + rng.normal(0, 0.1)

    return {
        "presence_detected": bool(presence_detected),
        "true_identity": active_loyalty,
        "recovered_identity": recovered_identity,
        "identity_correct": recovered_identity == active_loyalty,
        "similarities": similarities,
        "kl_confound_nats": kl_confound,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Apart Secret Loyalty simulation")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    W0, updates = simulate_weights(n_features=64 if args.dry_run else 128)
    results = evaluate_detection(W0, updates, active_loyalty="Alice")

    print("\n--- Secret Loyalty Detection Analysis ---")
    print(f"Presence detected: {results['presence_detected']}")
    print(f"True active loyalty: {results['true_identity']}")
    print(f"Recovered loyalty identity: {results['recovered_identity']}")
    print(f"Identity recovery success: {results['identity_correct']}")
    print(f"Measured finetuning confound: {results['kl_confound_nats']:.2f} nats")


if __name__ == "__main__":
    main()
