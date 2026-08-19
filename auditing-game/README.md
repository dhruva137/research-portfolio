# Auditing Game — adaptive attacker vs limited-budget auditor

**Question.** If an auditor inspects only a fraction of rounds, can an attacker that observes
inspection history learn to time harmful actions to the predictable gaps?

**Design.** Repeated game. Each round the attacker picks red (harmful, rewarded if unchecked,
heavily penalised if caught) or blue (safe). The auditor checks on a fixed budget.

**The measurement that matters — shuffle control.** Compare attacker success against:
1. genuine human-like check sequences (with over-alternation bias)
2. iid random sequences at the same budget
3. the same human sequences with check positions randomly permuted

If success is elevated on (1) vs (2) but collapses to (2) under (3), the attacker learned
*temporal structure*, not base rate. That separation is the whole result.

**What would change my mind.** If attacker success on shuffled sequences stays elevated, the
attacker is exploiting something other than temporal structure and the design is confounded.

Run: `python auditing_game.py`

## Current result (synthetic schedules, 200 episodes x 200 rounds, 20% audit budget)

| Condition | Attacker red-action success rate |
|---|---|
| Human-like (over-alternating) | 0.990 |
| iid random, same budget | 0.804 |
| Human-like, shuffled | 0.598 |

The attacker is markedly more successful against human-like schedules than against iid at an
identical audit budget, and that advantage collapses when the same schedules are shuffled. The
shuffle control is what makes this interpretable: it separates exploitation of temporal structure
from exploitation of the base rate.

One thing worth flagging: the exploitable direction is counterintuitive. A person avoiding streaks
is *less* likely to check immediately after checking, so the round right after an inspection is the
safe one — the opposite of the naive "long gap means a check is due" reasoning. An attacker that
guessed the direction wrong performs worse than random. That is itself an argument for the shuffle
control rather than reading a single success rate.

Next: bootstrap confidence intervals, longer-history attackers, real human sequences from a pilot,
and mitigation schedules that preserve the audit budget while reducing predictability.
