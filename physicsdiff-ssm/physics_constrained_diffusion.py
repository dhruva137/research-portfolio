"""Simulate physics-constrained latent diffusion on vibration signals.

Why: we define the Physics Violation Rate (PVR) metric to measure how often
generations violate conservation or frequency limits.
"""
from __future__ import annotations
import argparse
import numpy as np


def compute_pvr(signals: np.ndarray, max_freq: float = 100.0) -> float:
    """Determine the proportion of generated signals that violate physical constraints.

    This acts as a safety guardrail check to ensure that the generative model's
    outputs conform to the physical limits of the system rather than producing
    unrealistic high-frequency noise.
    """
    violations = 0
    n_samples = len(signals)
    for sig in signals:
        fft = np.abs(np.fft.rfft(sig))
        peak_idx = np.argmax(fft)
        if peak_idx > max_freq:
            violations += 1
    return violations / n_samples


def main() -> None:
    """Execute physics violation evaluation on synthetic vibration signals.

    This function serves as the command-line entrypoint to run the PVR
    evaluation, supporting a dry-run check with fewer samples.
    """
    parser = argparse.ArgumentParser(description="Physics constrained diffusion")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    n_samples = 5 if args.dry_run else 20
    # Generate mock vibration signals
    t = np.linspace(0, 1, 100)
    signals = []
    for i in range(n_samples):
        # A mix of correct frequency components and high-frequency noise violations
        freq = 10 if i % 2 == 0 else 120
        signals.append(np.sin(2 * np.pi * freq * t) + np.random.normal(0, 0.1, 100))

    pvr = compute_pvr(np.array(signals), max_freq=50.0)

    print("\n--- Physics Violation Rate (PVR) Evaluation ---")
    print(f"PVR on generated dataset: {pvr:.2f}")


if __name__ == "__main__":
    main()
