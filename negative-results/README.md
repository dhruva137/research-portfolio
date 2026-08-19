# Negative Results

Three things that did not work. Kept visible on purpose.

## Revertome

A denominator correction intended to improve the reversion-frequency estimate performed worse than the naive estimator across every dataset size tested. The correction assumed a uniform prior over reversion events; that assumption was false, and the bias it introduced outweighed the variance it removed. The naive estimator remains the baseline.

## Secret Loyalty

Eighteen detection methods were applied to a model organism with a hidden loyalty objective installed via rank-16 LoRA. Methods included direct inspection of the rank-16 weight subspace containing the entire modification, activation probes trained on the pre- and post-finetuning residual stream, and behavioural elicitation under varied prompting. None recovered *whose* loyalty had been installed. Two forward passes detect that something is present; nothing identifies what. A +2.44-nat finetuning confound was measured and reported. The detection problem is harder than it looks because the planted modification is both localised (in weight space) and diffuse (in activation space).

## ASSAY

The ordering-invariance theorem in ASSAY holds only conditionally. Kendall's tau is 1.000 under equal sensitivity (the condition the theorem actually requires), 0.894 across the whole model estate, and 0.717 cross-axis. The original write-up implied unconditional invariance. The test suite now contains `test_unconditional_invariance_claim_is_false` so this overclaim cannot be quietly restored. The suite is the primary documentation of what the theorem does and does not say.
