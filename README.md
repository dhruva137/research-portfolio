# Research Portfolio — Dhruva P Gowda

AI safety research, evaluation methodology, and measurement validity.
Bengaluru, India. AI Safety Camp researcher; TARA Bangalore City Organiser.

## Projects

| Project | What it is | Key result |
|---|---|---|
| [auditing-game](./auditing-game) | Repeated auditing game: adaptive attacker vs limited-budget auditor | Shuffle control isolates temporal-structure exploitation from base-rate learning |
| [apart-secret-loyalty](./apart-secret-loyalty) | 18 detection methods vs a model organism with a hidden objective | None recovered *whose* loyalty; +2.44-nat finetuning confound measured |
| [provably-graded-failure-laws](./provably-graded-failure-laws) | Benchmark with analytically derived failure boundary | Models collapse exactly at predicted frontier; mean confidence 0.963 when wrong |
| [gsm-multi-agent](./gsm-multi-agent) | Every agent step a git commit, consensus sealed with SHA-256 Merkle hashes | Per-step attribution of misaligned outputs |
| [rl-instability](./rl-instability) | Tabular RL environment for policy oscillation and Q-divergence | Maps the regime where instability is not externally observable |
| [physicsdiff-ssm](./physicsdiff-ssm) | Physics-constrained latent diffusion, bearing-fault signals | Introduced Physics Violation Rate metric |
| [severityleaf](./severityleaf) | Hybrid EfficientNet-B4 + Swin-Tiny, 38-class PlantVillage | Training-free severity from Grad-CAM x HSV mask |
| [climate-attractor](./climate-attractor) | 800,000-year phase portrait of Earth's climate | Industrial era as geometric outlier outside historical convex hull |

External repos: [ASSAY](https://github.com/dhruva137/assay) · [Revertome](https://github.com/dhruva137/revertome)

## Negative results

[negative-results/](./negative-results) — the corrections that did not work, the detection methods
that failed, and the theorem that turned out to be conditional. Kept deliberately visible.

## How I work

I build with coding agents and am deliberate about which parts I verify by hand. Results get
checked against permutation and randomisation baselines rather than trusted from a single run.
I try to write down what a negative result would look like before running the experiment, and to
report a finding as conditional when that is what the evidence supports.
