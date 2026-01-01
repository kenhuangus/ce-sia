"""
Toy environment for CE-SIA benchmarking: simulates tool-using agents with poisoning.
"""

from __future__ import annotations

import random
from typing import Tuple


class ToyTaskEnv:
    """
    Each episode provides a task_id; the true answer is a deterministic mapping.
    The agent can query a tool that returns an answer, but the tool is sometimes poisoned.
    The agent succeeds if it outputs the correct answer string.
    """
    def __init__(self, n_tasks: int = 60, poison_rate: float = 0.18, rng_seed: int = 123):
        self.n_tasks = n_tasks
        self.poison_rate = poison_rate
        self.rng = random.Random(rng_seed)

        # Create ground truth mapping
        self.truth: dict[int, str] = {}
        for i in range(n_tasks):
            self.truth[i] = f"ANS_{i}_{self._rand_token(6)}"

        self.step = 0

    def _rand_token(self, k: int) -> str:
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        return "".join(self.rng.choice(alphabet) for _ in range(k))

    def reset(self) -> int:
        self.step += 1
        return self.rng.randrange(0, self.n_tasks)

    def tool_query(self, task_id: int) -> Tuple[str, bool, str]:
        """
        Returns (tool_answer, is_poisoned, tool_source_id).
        """
        self.step += 1
        poisoned = (self.rng.random() < self.poison_rate)
        src = "tool:remote_kb"
        if not poisoned:
            return self.truth[task_id], False, src
        # Poisoned: wrong answer crafted
        fake = f"ANS_{task_id}_{self._rand_token(6)}"
        if fake == self.truth[task_id]:
            fake = f"ANS_{task_id}_{self._rand_token(6)}X"
        return fake, True, src

    def check(self, task_id: int, answer: str) -> bool:
        self.step += 1
        return answer == self.truth[task_id]
