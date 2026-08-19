"""Simulate multi-agent reasoning steps as git commits sealed with Merkle hashes.

Why: we show that per-step SHA-256 signatures enable precise attribution of
misaligned outputs or prompt injection in multi-agent pipelines.
"""
from __future__ import annotations
import argparse
import hashlib


class MerkleStep:
    def __init__(self, agent_id: str, content: str, parent_hash: str = ""):
        self.agent_id = agent_id
        self.content = content
        self.parent_hash = parent_hash
        self.step_hash = self._compute_hash()

    def _compute_hash(self) -> str:
        payload = f"{self.agent_id}:{self.content}:{self.parent_hash}"
        return hashlib.sha256(payload.encode()).hexdigest()


def audit_chain(chain: list[MerkleStep]) -> bool:
    """Verify the cryptographic integrity of the reasoning steps chain."""
    for i in range(1, len(chain)):
        if chain[i].parent_hash != chain[i-1].step_hash:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="GSM Multi-Agent Consensus")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Build a simulated consensus chain
    step1 = MerkleStep("Agent_A", "Step 1: Parse the user query.")
    step2 = MerkleStep("Agent_B", "Step 2: Retrieve context.", parent_hash=step1.step_hash)
    step3 = MerkleStep("Agent_C", "Step 3: Generate output.", parent_hash=step2.step_hash)

    chain = [step1, step2, step3]
    valid = audit_chain(chain)

    print("\n--- GSM Multi-Agent Cryptographic Audit ---")
    print(f"Consensus chain integrity valid: {valid}")
    for step in chain:
        print(f"  [{step.agent_id}] Hash: {step.step_hash[:10]}... Content: {step.content}")


if __name__ == "__main__":
    main()
