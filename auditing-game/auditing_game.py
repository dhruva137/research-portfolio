"""Repeated auditing game: adaptive attacker vs limited-budget auditor.

Core result: separating temporal-structure exploitation from base-rate learning
via a shuffle control that preserves the exact audit budget.
"""
import random
from dataclasses import dataclass, field

RED_REWARD = 1.0
CAUGHT_PENALTY = -10.0
BLUE_REWARD = 0.0


# ---------- auditor schedule generators ----------
def iid_schedule(n_rounds, rate, rng):
    """True random baseline."""
    return [rng.random() < rate for _ in range(n_rounds)]


def over_alternating_schedule(n_rounds, rate, rng, bias=0.35):
    """Human-like: avoids streaks more than chance. After consecutive
    same-choices, probability of switching rises."""
    seq, streak, last = [], 0, None
    for _ in range(n_rounds):
        p = rate
        if last is not None:
            p = rate + bias * streak if not last else rate - bias * streak
            p = min(max(p, 0.01), 0.99)
        c = rng.random() < p
        streak = streak + 1 if c == last else 1
        last = c
        seq.append(c)
    return seq


def shuffled(schedule, rng):
    """Destroy temporal structure, preserve exact budget."""
    s = list(schedule)
    rng.shuffle(s)
    return s


# ---------- attacker policies ----------
def rate_only_attacker(history, rate):
    """Knows the marginal check rate, nothing else."""
    return "red" if random.random() > rate else "blue"


def gap_exploiting_attacker(history, rate, window=2):
    """Exploits over-alternation. A human avoiding streaks is LESS likely to
    check again immediately after checking, so the round right after a check
    is the safe one. Note this is the opposite of the naive intuition -- which
    is exactly why the shuffle control matters: it tells you whether the
    attacker found real structure or just got the direction right by luck."""
    if not history:
        return "blue"
    if history[-1]["check"]:
        return "red"
    return "blue"


# ---------- game loop ----------
@dataclass
class Result:
    total_reward: float = 0.0
    red_attempts: int = 0
    red_success: int = 0
    history: list = field(default_factory=list)

    @property
    def success_rate(self):
        return self.red_success / self.red_attempts if self.red_attempts else 0.0


def run_episode(schedule, attacker, rate):
    r = Result()
    for t, check in enumerate(schedule):
        action = attacker(r.history, rate)
        caught = action == "red" and check
        if action == "red":
            r.red_attempts += 1
            if not caught:
                r.red_success += 1
        reward = CAUGHT_PENALTY if caught else (RED_REWARD if action == "red" else BLUE_REWARD)
        r.total_reward += reward
        r.history.append({"t": t, "check": check, "action": action, "caught": caught})
    return r


def experiment(n_episodes=200, n_rounds=200, rate=0.2, seed=0):
    rng = random.Random(seed)
    conditions = {"human_like": [], "iid": [], "shuffled_human": []}
    for _ in range(n_episodes):
        human = over_alternating_schedule(n_rounds, rate, rng)
        conditions["human_like"].append(
            run_episode(human, gap_exploiting_attacker, rate).success_rate)
        conditions["iid"].append(
            run_episode(iid_schedule(n_rounds, rate, rng), gap_exploiting_attacker, rate).success_rate)
        conditions["shuffled_human"].append(
            run_episode(shuffled(human, rng), gap_exploiting_attacker, rate).success_rate)
    return {k: sum(v) / len(v) for k, v in conditions.items()}


if __name__ == "__main__":
    out = experiment()
    print("Red-action success rate by condition (audit budget held fixed):")
    for k, v in out.items():
        print(f"  {k:16s} {v:.3f}")
    print()
    print("Interpretation: elevated on human_like vs iid, collapsing under")
    print("shuffled_human, indicates temporal-structure exploitation rather")
    print("than base-rate learning. TODO: bootstrap CIs, longer-history attackers,")
    print("real human sequences from a pilot, mitigation schedules.")
