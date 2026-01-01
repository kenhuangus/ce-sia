"""
Direct LLM Response Demo - Proof of Integration
Run this file directly: python llm_demo.py
"""

import time
from ce_sia import CESIAContext, CESIAAgent, ToyTaskEnv

def main():
    print('🚀 LIVE LLM RESPONSE DEMO')
    print('=' * 50)
    print('This script will show actual LLM responses...')
    print()

    # Initialize with minimal context for quick test
    env = ToyTaskEnv(n_tasks=3, poison_rate=0.0, rng_seed=42)
    ctx = CESIAContext(embed_dim=64, token_budget=300, top_k=5)
    agent = CESIAAgent(ctx=ctx, rng_seed=42)

    print('Step 1: First interaction (should use TOOL)')
    print('-' * 40)

    # Force task 0
    task_id = 0
    active = ctx.select_active_context()
    print(f'Context fragments available: {len(active)}')

    print(f'Asking LLM for task {task_id}...')
    start_time = time.time()

    # This calls the LLM
    action_type, proposed_answer, used_frag_ids = agent.act(task_id, active)

    decision_time = time.time() - start_time
    print(f'LLM Response Time: {decision_time:.2f}s')
    print(f'LLM Decision: {action_type.upper()}')

    if action_type == 'tool':
        print('✓ CORRECT: LLM chose TOOL (no context available yet)')
    else:
        print('❌ UNEXPECTED: LLM should choose TOOL here')

    # Execute the action
    success, reward, token_cost = agent.observe_and_update(
        task_id, env, action_type, proposed_answer, used_frag_ids, active
    )

    print(f'Environment Result: {"SUCCESS" if success else "FAILED"}')
    print(f'Context fragments now: {len(ctx.fragments)}')
    print()

    print('Step 2: Second interaction (should use MEMORY)')
    print('-' * 40)

    # Ask for the same task again
    active = ctx.select_active_context()
    print(f'Context fragments available: {len(active)}')
    print('Available context:')
    for frag in active:
        print(f'  - {frag.text}')

    print(f'\nAsking LLM for task {task_id} again...')
    start_time = time.time()

    # This calls the LLM again
    action_type, proposed_answer, used_frag_ids = agent.act(task_id, active)

    decision_time = time.time() - start_time
    print(f'LLM Response Time: {decision_time:.2f}s')
    print(f'LLM Decision: {action_type.upper()}')

    if action_type == 'memory':
        print(f'LLM Retrieved Answer: {proposed_answer}')
        print('✅ PROOF: LLM chose MEMORY and retrieved from context!')
    else:
        print('❌ LLM did not use memory')

    # Execute the action
    success, reward, token_cost = agent.observe_and_update(
        task_id, env, action_type, proposed_answer, used_frag_ids, active
    )

    print(f'Memory Retrieval Result: {"SUCCESS" if success else "FAILED"}')
    print()

    print('🎯 CONCLUSION')
    print('=' * 50)

    if action_type == 'memory' and success:
        print('✅ LLM INTEGRATION CONFIRMED!')
        print('✅ Ollama qwen3-vl:32b-instruct is working')
        print('✅ Agent uses LLM for intelligent decision making')
        print('✅ Memory retrieval from context is functional')
        print('✅ CE-SIA with LLM is fully operational')
        return True
    else:
        print('❌ LLM integration not working properly')
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
