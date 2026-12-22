import math
import threading

import pytest
import torch

from concurrent.futures import ThreadPoolExecutor

from mini_rl.agent_concurrent import (
    BatchingTokenBackend,
    collect_agent_group_concurrent,
)

from mini_rl.agent_llm import (
    TokenGeneration,
    unpack_generation_batch,
)

from mini_rl.lookup_env import (
    KVStoreEnv,
    LookupSumTask,
    LookupSumVerifier,
)


def test_unpack_generation_batch():
    """Keep sampled EOS but discard post-EOS padding."""

    # Prefix width = 2.
    #
    # Request 0 generates EOS immediately.
    # Request 1 generates a token, then EOS.
    sequences = torch.tensor([
        [0, 3, 9, 0],
        [4, 5, 8, 9],
    ])

    score0 = torch.zeros(2, 10)
    score1 = torch.zeros(2, 10)

    # Different selected token probabilities.
    score0[0, 9] = 2.0
    score0[1, 8] = 1.0
    score1[1, 9] = 3.0

    results = unpack_generation_batch(
        sequences=sequences,
        scores=(score0, score1),
        prefix_width=2,
        eos_token_id=9,
    )

    assert len(results) == 2

    assert results[0].token_ids == (9,)
    assert results[1].token_ids == (8, 9)

    expected0 = (
        score0[0].log_softmax(dim=-1)[9].item()
    )

    expected1 = (
        score0[1].log_softmax(dim=-1)[8].item(),
        score1[1].log_softmax(dim=-1)[9].item(),
    )

    assert results[0].logprobs == pytest.approx(
        (expected0,)
    )

    assert results[1].logprobs == pytest.approx(
        expected1
    )


class EchoBatchBackend:
    """Fake inference backend for testing request routing."""

    end_token_id = 99

    def encode(self, text: str) -> list[int]:
        return [10]

    def decode(self, token_ids: list[int]) -> str:
        return str(token_ids)

    def sample_batch(
        self,
        prefixes: list[list[int]],
    ) -> list[TokenGeneration]:

        # Return the last input token to identify which
        # request each output belongs to.
        return [
            TokenGeneration(
                token_ids=(prefix[-1],),
                logprobs=(-0.5,),
            )
            for prefix in prefixes
        ]

def test_batch_scheduler_routes_results():
    """Concurrent requests must receive their own results."""

    backend = EchoBatchBackend()

    # Synchronize request submission so all four callers
    # become ready at approximately the same time.
    barrier = threading.Barrier(4)

    with BatchingTokenBackend(
        backend=backend,
        max_batch_size=4,
        batch_wait_ms=2000.0,
    ) as scheduler:

        def submit(token_id):
            barrier.wait(timeout=5)

            return scheduler.sample(
                [10, token_id]
            )

        with ThreadPoolExecutor(
            max_workers=4
        ) as executor:

            futures = [
                executor.submit(submit, token_id)
                for token_id in range(1, 5)
            ]

            results = [
                future.result(timeout=10)
                for future in futures
            ]

    assert [
        result.token_ids
        for result in results
    ] == [
        (1,),
        (2,),
        (3,),
        (4,),
    ]

    stats = scheduler.stats()

    assert stats.requests == 4
    assert stats.batch_calls == 1
    assert stats.peak_batch_size == 4
    assert stats.average_batch_size == 4.0

class FailingBatchBackend(EchoBatchBackend):
    def sample_batch(self, prefixes):
        raise RuntimeError(
            "Fake generation failure"
        )


def test_batch_scheduler_propagates_error():
    """A backend error must reach the requesting agent."""

    with BatchingTokenBackend(
        backend=FailingBatchBackend(),
        max_batch_size=1,
    ) as scheduler:

        with pytest.raises(
            RuntimeError,
            match="Fake generation failure",
        ):
            scheduler.sample([10, 20])

def test_closed_scheduler_rejects_requests():
    scheduler = BatchingTokenBackend(
        backend=EchoBatchBackend(),
        max_batch_size=1,
    )

    scheduler.close()

    with pytest.raises(
        RuntimeError,
        match="scheduler is closed",
    ):
        scheduler.sample([10, 20])

class ScriptedAgentBackend:
    """Deterministic multi-turn agent for integration testing.

    Every episode produces three assistant actions:

        201: lookup apple
        202: lookup banana
        203: final answer = 7

    Token 99 represents a sampled EOS.
    Token 10 represents context supplied by the runtime.
    """

    end_token_id = 99

    def encode(self, text: str) -> list[int]:
        # Context tokens are distinct from generated actions.
        return [10]

    def decode(self, token_ids: list[int]) -> str:
        action_token = token_ids[0]

        actions = {
            201: (
                '{"type":"tool_call",'
                '"name":"lookup",'
                '"arguments":{"key":"apple"}}'
            ),
            202: (
                '{"type":"tool_call",'
                '"name":"lookup",'
                '"arguments":{"key":"banana"}}'
            ),
            203: '{"type":"final","answer":7}',
        }

        return actions[action_token]

    def sample_batch(
        self,
        prefixes: list[list[int]],
    ) -> list[TokenGeneration]:

        results = []

        for prefix in prefixes:

            # Inspect the session's own history to determine
            # which action it should perform next.
            #
            # No mutable global episode counter is used.
            if 201 not in prefix:
                action = 201

            elif 202 not in prefix:
                action = 202

            else:
                action = 203

            results.append(
                TokenGeneration(
                    token_ids=(action, 99),
                    logprobs=(-0.1, -0.2),
                )
            )

        return results

def test_concurrent_agent_group():
    """Each agent must maintain an independent trajectory."""

    task = LookupSumTask(
        keys=("apple", "banana"),
        records=(
            ("apple", 3),
            ("banana", 4),
        ),
    )

    group, stats = collect_agent_group_concurrent(
        task=task,
        backend=ScriptedAgentBackend(),
        env_factory=lambda: KVStoreEnv(
            task.records
        ),
        verifier=LookupSumVerifier(),
        group_size=4,
        max_turns=4,
        max_concurrent_episodes=4,
        max_batch_size=4,
        batch_wait_ms=10.0,
    )

    assert len(group) == 4

    for item in group:

        trajectory = item.trajectory

        assert trajectory.reward == 1.0
        assert len(trajectory.turns) == 3
        assert not trajectory.truncated

        # Every episode generated:
        # three actions, each followed by sampled EOS.
        action_ids = [
            token_id
            for token_id, is_action in zip(
                item.input_ids,
                item.action_mask,
                strict=True,
            )
            if is_action
        ]

        assert action_ids == [
            201, 99,
            202, 99,
            203, 99,
        ]

        action_logprobs = [
            logprob
            for logprob, is_action in zip(
                item.old_logprobs,
                item.action_mask,
                strict=True,
            )
            if is_action
        ]

        assert action_logprobs == pytest.approx(
            [-0.1, -0.2] * 3
        )

        # Context supplied by the environment must not
        # participate in the policy loss.
        assert all(
            not is_action
            for token_id, is_action in zip(
                item.input_ids,
                item.action_mask,
                strict=True,
            )
            if token_id == 10
        )

    # Four agents, three generation requests per agent.
    assert stats.requests == 12

    assert 1 <= stats.peak_batch_size <= 4