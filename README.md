# research-portfolio

AI safety research, evaluation methodology, and measurement validity. Bengaluru, India.
AI Safety Camp researcher; TARA Bangalore City Organiser.

Most folders here are summaries of work that lives elsewhere or isn't ready to publish. One folder,
[auditing-game](./auditing-game), is fully implemented and runs.

## Projects

| Project | What it is | Key result |
|---|---|---|
| [auditing-game](./auditing-game) | Repeated auditing game: adaptive attacker vs limited-budget auditor | Shuffle control separates temporal-structure exploitation from base-rate learning. Code runs. |
| [apart-secret-loyalty](./apart-secret-loyalty) | 18 detection methods vs a model organism with a hidden objective | None recovered *whose* loyalty; +2.44-nat finetuning confound measured |
| [provably-graded-failure-laws](./provably-graded-failure-laws) | Benchmark with an analytically derived failure boundary | Models collapse at the predicted frontier; mean confidence 0.963 when wrong |
| [gsm-multi-agent](./gsm-multi-agent) | Every agent step a git commit, consensus sealed with SHA-256 Merkle hashes | Per-step attribution of misaligned outputs |
| [rl-instability](./rl-instability) | Tabular RL environment for policy oscillation and Q-divergence | Maps the regime where instability isn't externally observable |
| [physicsdiff-ssm](./physicsdiff-ssm) | Physics-constrained latent diffusion, bearing-fault signals | Introduced a Physics Violation Rate metric |
| [severityleaf](./severityleaf) | Hybrid EfficientNet-B4 + Swin-Tiny, 38-class PlantVillage | Training-free severity from Grad-CAM × HSV mask |
| [climate-attractor](./climate-attractor) | 800,000-year phase portrait of Earth's climate | Industrial era as a geometric outlier outside the historical convex hull |

Related repos: [nsg-intervention-profile](https://github.com/dhruva137/nsg-intervention-profile) ·
[nsg-stealth-pilot](https://github.com/dhruva137/nsg-stealth-pilot) ·
[welfare-probe-detectability](https://github.com/dhruva137/welfare-probe-detectability) ·
[activation-monitor-surface-scrub](https://github.com/dhruva137/activation-monitor-surface-scrub) ·
[ASSAY](https://github.com/dhruva137/assay) · [Revertome](https://github.com/dhruva137/revertome)

Folders other than `auditing-game` and `negative-results` are descriptions only — code to be added.

## Negative results

[negative-results/](./negative-results) — the corrections that didn't work, the detection methods
that failed, and the theorem that turned out to be conditional. Kept visible deliberately.

## How I work

I build with coding agents and I'm deliberate about which parts I verify by hand. Results get
checked against permutation and randomisation baselines rather than trusted from a single run. I try
to write down what a negative result would look like before running anything, and to report a
finding as conditional when that's what the evidence supports.

Where something is true by construction rather than discovered, I say so in the README instead of
letting the number speak for itself.
