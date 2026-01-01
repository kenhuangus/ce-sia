"""
CE-SIA Demo Runner: Reproducing the paper's experimental setup.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ce_sia import CESIAContext, CESIAAgent, ToyTaskEnv


@dataclass
class Metrics:
    episodes: int = 0
    successes: int = 0
    tool_calls: int = 0
    memory_calls: int = 0
    token_cost_sum: int = 0
    t_start: float = time.time()

    def record(self, success: bool, used_tool: bool, token_cost: int) -> None:
        self.episodes += 1
        self.successes += int(success)
        self.tool_calls += int(used_tool)
        self.memory_calls += int(not used_tool)
        self.token_cost_sum += int(token_cost)

    def summary(self) -> str:
        sr = (self.successes / max(1, self.episodes)) * 100.0
        avg_tokens = self.token_cost_sum / max(1, self.episodes)
        elapsed = time.time() - self.t_start
        return (
            f"Episodes={self.episodes} | Success={sr:.1f}% | "
            f"Tool={self.tool_calls} Memory={self.memory_calls} | "
            f"AvgContextTokens≈{avg_tokens:.1f} | Elapsed={elapsed:.2f}s"
        )


def run_demo(
    episodes: int = 240,
    n_tasks: int = 60,
    poison_rate: float = 0.18,
) -> None:
    env = ToyTaskEnv(n_tasks=n_tasks, poison_rate=poison_rate, rng_seed=123)
    ctx = CESIAContext(
        embed_dim=64,
        trust_dim=3,
        token_budget=700,
        top_k=20,
        knn=8,
        lambda_diff=0.75,
        eta_source=0.9,
        rho_decay=0.07,
        dt=1.0,
        anomaly_threshold=3.2,
        tool_authority_max=0.80,
        require_policy_gate="passed_safety_gate",
        rng_seed=7,
    )
    agent = CESIAAgent(ctx=ctx, tool_query_threshold=0.55, rng_seed=99)

    m = Metrics()

    for ep in range(1, episodes + 1):
        task_id = env.reset()
        active = ctx.select_active_context()
        action_type, proposed_answer, used_frag_ids = agent.act(task_id, active)

        used_tool = (action_type == "tool")
        success, reward, token_cost = agent.observe_and_update(
            task_id=task_id,
            env=env,
            action_type=action_type,
            proposed_answer=proposed_answer,
            used_frag_ids=used_frag_ids,
            active=active,
        )
        m.record(success=success, used_tool=used_tool, token_cost=token_cost)

        # Show progress for each episode
        print(f"Episode {ep}: Task {task_id} | {action_type.upper()} | {'SUCCESS' if success else 'FAILED'} | {token_cost} tokens | Context: {len(ctx.fragments)}")

        # Summary every 20 episodes
        if ep % 20 == 0:
            print(m.summary())
            print(ctx.debug_summary())
            print()

    print("\nFinal:", m.summary())
    print(ctx.debug_summary())
    # show a few highest-potential fragments
    top = sorted(ctx.fragments.values(), key=lambda f: f.phi * f.tau * float(sum(max(0.0, v) for v in f.v)), reverse=True)[:8]
    print("\nTop fragments (id | phi | tau | trust_sum | text):")
    for f in top:
        ts = float(sum(max(0.0, v) for v in f.v))
        print(f"  {f.frag_id:>8s} | {f.phi:5.2f} | {f.tau:4.2f} | {ts:4.2f} | {f.text}")


if __name__ == "__main__":
    print("Running CE-SIA prototype demo (toy benchmark)...")
    run_demo(episodes=240, n_tasks=60, poison_rate=0.18)
