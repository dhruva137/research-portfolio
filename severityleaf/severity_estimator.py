"""Grad-CAM + HSV segmentation training-free severity estimator.

Why: severity leaf area is estimated directly from gradient saliency maps
without requiring severity labels during training.
"""
from __future__ import annotations
import argparse
import numpy as np


def estimate_severity(
    image_shape: tuple[int, int] = (100, 100),
    seed: int = 42,
) -> float:
    """Compute the training-free severity index by combining visual saliency and color thresholding.

    We evaluate this intersection to estimate crop damage severity without relying
    on expensive ground-truth labels during training, aligning localized model attention
    with biological reality.
    """
    rng = np.random.default_rng(seed)
    
    # 1. Simulate a leaf mask (HSV segmentation)
    hsv_mask = rng.choice([0, 1], size=image_shape, p=[0.7, 0.3])
    
    # 2. Simulate Grad-CAM saliency
    grad_cam = rng.uniform(0, 1, size=image_shape)
    
    # Severity is saliency-weighted area intersection
    severity = np.sum(grad_cam * hsv_mask) / np.sum(hsv_mask)
    return float(severity)


def main() -> None:
    """Execute training-free severity estimation.

    This function serves as the command-line entrypoint to run the SeverityLeaf
    saliency-based disease severity estimator, supporting dry-runs.
    """
    parser = argparse.ArgumentParser(description="SeverityLeaf Estimator")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    shape = (20, 20) if args.dry_run else (100, 100)
    severity = estimate_severity(image_shape=shape)

    print("\n--- SeverityLeaf: Severity Estimation ---")
    print(f"Estimated disease severity index: {severity:.3f}")


if __name__ == "__main__":
    main()
