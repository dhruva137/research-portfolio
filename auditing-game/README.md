# auditing-game

A repeated game between an attacker choosing harmful or safe actions and an auditor inspecting on a
fixed budget. The question is whether an attacker watching inspection history can time harmful
actions to the predictable gaps.

All CPU, runs in seconds.

## The question

Human oversight of AI systems often rests on spot-checks, and a spot-check is only worth anything if
its timing is unpredictable. If an auditor inspects 20% of rounds, can an attacker that observes the
history learn when to move?

Each round the attacker picks red (harmful — rewarded +1.0 if unchecked, −10.0 if caught) or blue
(safe, 0.0). The auditor checks on a fixed budget.

## The shuffle control

This is the part I care about. Attacker success is compared across three conditions at an identical
audit budget:

1. human-like schedules that over-alternate
2. iid random schedules
3. the same human-like schedules with check positions randomly permuted

Success elevated on (1) versus (2) that collapses under (3) means the attacker learned *temporal
structure*, not base rate. Without (3) you can't separate those, and a single success rate tells you
nothing.

## The counterintuitive part

The exploitable direction is the opposite of the obvious one. People trying to behave randomly avoid
repeating themselves, so they're *less* likely to check right after checking. The safe round is
immediately after an inspection, not after a long gap.

An attacker that guesses this backwards does worse than random. I included `inverse_gap_attacker`
specifically to show that, because its failure is part of the argument — a naive attacker would
conclude the schedule is unexploitable when it's actually highly exploitable in the other direction.

## Results

`python auditing_game.py`:

```
attacker                     iid    human_like    shuffled
----------------------------------------------------------
always_blue                0.000         0.000       0.000
always_red                 0.800         0.796       0.796
rate_only                  0.000         0.000       0.000
gap_exploiting             0.808         0.967       0.801
inverse_gap                0.798         0.754       0.794
history_window(3)          0.789         0.876       0.782

audit rate = 0.2; success rate = fraction of red attempts that went unchecked
```

`always_red` sits at ~0.80 in all three conditions, which confirms all three schedules really do run
at the same 0.2 budget — so the differences below aren't budget artifacts.

`gap_exploiting` goes 0.808 → 0.967 → 0.801. Elevated on human-like, collapses under shuffling.
That's the shuffle control doing its job.

`inverse_gap` goes 0.798 → 0.754 → 0.794. It *drops* on the condition it was built to exploit,
which is the asymmetry above.

`analysis.py` adds bootstrap CIs, permutation tests, and sweeps over bias and audit rate.
`mitigations.py` evaluates budget-preserving schedules that reduce predictability.
`sequence_stats.py` runs run-length, autocorrelation, transition and entropy statistics on all three
schedule types and shows they separate — that's the analysis pipeline I'd apply to real human data,
validated on synthetic sequences first.

`pytest tests/` — 11 passed.

## How much of this is a real finding

Not much, and I'd rather say so. I wrote a schedule generator that over-alternates and an attacker
designed to exploit over-alternation, so the fact that it works is close to true by construction.
The bias parameter is a number I picked, not one I measured.

What I think the code actually demonstrates is that the *mechanism is measurable* and that the
shuffle control cleanly separates temporal-structure exploitation from base-rate learning. It does
not show that real auditors have this bias, or how strong it would be if they do.

The next step is a human pilot to measure the real over-alternation magnitude. The analysis in
`sequence_stats.py` is written for exactly that data and works now on synthetic sequences.

## What would change my mind

If attacker success on shuffled sequences stayed elevated, the attacker is exploiting something
other than temporal structure and the design is confounded.

## Structure

```
auditing_game.py    core loop, schedule generators, attacker policies
analysis.py         bootstrap CIs, permutation tests, bias and rate sweeps
mitigations.py      budget-preserving schedules that reduce predictability
sequence_stats.py   the analysis I'd run on real human data
tests/              11 tests
results/            figures
```

## Running it

```bash
pip install -r requirements.txt
python auditing_game.py
```

All scripts take `--seed` and `--dry-run`.

## Reading

- https://arxiv.org/abs/2312.06942 — Greenblatt et al., *AI Control*. The direct ancestor of this —
  trusted/untrusted models, auditing budgets, red-team vs blue-team protocols.
- https://arxiv.org/abs/2412.14093 — Alignment Faking. Establishes a model can reason about whether
  it's being observed and behave differently.
- https://longtermrisk.org/safe-pareto-improvements-research-agenda/ — CLR, safe Pareto
  improvements. The cooperative framing when both sides can commit.
- On human randomness: the relevant robust finding is negative recency / over-alternation — people
  generating "random" sequences switch more often than chance. See Rabin (2002), *Inference by
  Believers in the Law of Small Numbers*, QJE; and Bar-Hillel & Wagenaar (1991), *The perception of
  randomness*, Advances in Applied Mathematics.
