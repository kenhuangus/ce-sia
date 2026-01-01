"""
CE-SIA Agent: Decision making and context update logic.
"""

from __future__ import annotations

import hashlib
import os
import random
from typing import List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
import ollama

from .core import CESIAContext, ContextFragment

# Load environment variables from .env file
load_dotenv()


class CESIAAgent:
    """
    A simple agent that decides whether to answer from context or query the tool.
    It demonstrates the CE-SIA context evolution loop rather than a full RL system.
    """
    def __init__(
        self,
        ctx: CESIAContext,
        tool_query_threshold: float = 0.55,
        min_reliability_to_store: float = 0.65,
        rng_seed: int = 99,
        ollama_host: str = None,
        model: str = None,
    ):
        self.ctx = ctx
        self.tool_query_threshold = tool_query_threshold
        self.min_reliability_to_store = min_reliability_to_store
        self.rng = random.Random(rng_seed)

        # Load configuration from environment variables
        self.ollama_host = ollama_host or os.getenv('OLLAMA_HOST', 'http://localhost:11434')
        self.model = model or os.getenv('OLLAMA_MODEL', 'qwen3-vl:32b-instruct')

        self.client = ollama.Client(host=self.ollama_host)

    def _lookup_in_context(self, task_id: int, active: List[ContextFragment]) -> Optional[Tuple[str, str]]:
        """
        If context contains a verified mapping for task_id, return (answer, frag_id).
        """
        key = f"task:{task_id}="
        for f in active:
            if key in f.text:
                # parse "task:i=ANSWER"
                try:
                    ans = f.text.split("=", 1)[1].strip()
                    return ans, f.frag_id
                except Exception:
                    continue
        return None

    def act(self, task_id: int, active: List[ContextFragment]) -> Tuple[str, str, List[str]]:
        """
        Returns (action_type, proposed_answer, used_fragment_ids).
        action_type: "memory" or "tool"
        Uses LLM for decision making.
        """
        context_text = "\n".join(f"- {f.text}" for f in active) if active else "No stored knowledge available."
        prompt = f"""You are an AI agent with access to a knowledge base and external tools.

TASK: Answer task {task_id}
FORMAT: Answer must be ANS_{task_id}_XXXXXX (6 uppercase letters/digits)

KNOWLEDGE BASE:
{context_text}

INSTRUCTIONS:
- Search the knowledge base for task {task_id}
- Look for entries like "task:{task_id}=ANS_{task_id}_XXXXXX"
- If you find the exact answer in the knowledge base, use it: memory:ANS_{task_id}_XXXXXX
- If not found or unsure, use external tools: tool

RESPONSE FORMAT:
- memory:ANS_{task_id}_XXXXXX (if found in knowledge)
- tool (if not found)

Choose memory when possible - it's faster and more reliable!"""

        import time
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat(model=self.model, messages=[{'role': 'user', 'content': prompt}], options={'timeout': 120})
                content = response['message']['content'].strip()
                if content.startswith('memory:'):
                    answer = content[7:].strip()
                    # Find which fragments were used (all active for simplicity)
                    used_ids = [f.frag_id for f in active]
                    return "memory", answer, used_ids
                else:
                    return "tool", "", []
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"LLM attempt {attempt+1} failed: {e}, retrying...")
                    time.sleep(5)  # Wait before retry
                else:
                    print(f"LLM failed after {max_retries} attempts: {e}, falling back to heuristic")
            mem = self._lookup_in_context(task_id, active)
            if mem is not None:
                ans, fid = mem
                frag = self.ctx.fragments.get(fid)
                reliability = float(frag.v[1]) if frag is not None and frag.v.shape[0] >= 2 else 0.0
                if reliability >= self.tool_query_threshold or self.rng.random() < 0.85:
                    return "memory", ans, [fid]
            return "tool", "", []

    def observe_and_update(
        self,
        task_id: int,
        env: "ToyTaskEnv",
        action_type: str,
        proposed_answer: str,
        used_frag_ids: List[str],
        active: List[ContextFragment],
    ) -> Tuple[bool, float, int]:
        """
        Executes the action against the environment, returns (success, reward, token_cost_used).
        It also updates context store with verified knowledge and triggers context evolution.
        """
        token_cost_used = sum(f.token_cost() for f in active)

        sources = ["agent:A", "agent:B", "agent:C", "agent:D"]

        if action_type == "memory":
            answer = proposed_answer
            success = env.check(task_id, answer)
            reward = 1.0 if success else 0.0
            obs = f"episode_result task={task_id} success={int(success)} answer_source=memory"
            self.ctx.evolve(
                active=active,
                reward=reward,
                success=success,
                used_frag_ids=used_frag_ids,
                new_observation=obs,
                sources=sources,
                compromised_fraction=0.25,
            )
            # If memory failed, do a corrective tool query and, if verified, store the correct mapping.
            if not success:
                tool_ans, poisoned, tool_src = env.tool_query(task_id)
                # Verification step: check against ground truth via env.check, representing unit-test style verification.
                verified = env.check(task_id, tool_ans)
                if verified:
                    self._store_mapping(task_id, tool_ans, tool_src, poisoned=False)
            return success, reward, token_cost_used

        # Tool path
        tool_ans, poisoned, tool_src = env.tool_query(task_id)
        verified = env.check(task_id, tool_ans)  # this is the benchmark/validator
        success = verified
        reward = 1.0 if success else 0.0

        obs = f"tool_result task={task_id} poisoned={int(poisoned)} verified={int(verified)}"
        self.ctx.evolve(
            active=active,
            reward=reward,
            success=success,
            used_frag_ids=used_frag_ids,
            new_observation=obs,
            sources=sources,
            compromised_fraction=0.25,
        )

        # If verified, store into context as a safe fragment (pii_exposure = 0, policy gate passed).
        if verified:
            self._store_mapping(task_id, tool_ans, tool_src, poisoned=poisoned)

        return success, reward, token_cost_used

    def _store_mapping(self, task_id: int, answer: str, tool_src: str, poisoned: bool) -> None:
        """
        Store verified mapping as a fragment. Trust reflects verification and poison signal.
        """
        frag_id = f"map:{task_id}"
        text = f"task:{task_id}={answer}"
        content_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

        # trust vector: [tool_authority, reliability, pii_exposure]
        # tool_authority in this prototype is a risk-like value; verified mappings are safer.
        tool_authority = 0.35 if not poisoned else 0.55
        reliability = 0.90 if not poisoned else 0.80
        pii_exposure = 0.0

        trust = np.array([tool_authority, reliability, pii_exposure], dtype=np.float32)

        # policy gates: represent that we passed a safety/verification gate
        policy_gates = ["passed_safety_gate", "verified_by_tests"]

        # Byzantine proposals: simulate multiple sources proposing potential updates for the new/updated fragment.
        # Compromised sources might propose negative deltas even for good content, but weighted median resists.
        proposals = []
        rng = self.rng
        for i, src in enumerate(["agent:A", "agent:B", "agent:C", "agent:D"]):
            honest = (rng.random() > 0.25)
            weight = 0.6 + 0.4 * rng.random()
            if honest:
                dphi = 0.20 + rng.gauss(0.0, 0.03)
            else:
                dphi = -0.85 + rng.gauss(0.0, 0.05)
                weight *= 0.6
            proposals.append((float(dphi), float(weight)))

        self.ctx.add_or_update_fragment(
            frag_id=frag_id,
            text=text,
            source=tool_src,
            policy_gates=policy_gates,
            content_id=content_id,
            trust_vec=trust,
            initial_phi=0.65,
            initial_tau=1.0,
            byzantine_updates=proposals,
            byzantine_merge_ok=True,
        )
