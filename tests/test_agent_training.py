import math

import pytest
import torch

from mini_rl.agent_llm import (
    TokenGeneration,
    RecordingPolicy,
    collect_agent_group,
)

from mini_rl.agent import rollout_episode

from mini_rl.agent_training import (
    AgentRolloutBatch,
    collate_agent_group,
    action_logprobs,
    agent_grpo_loss,
)

from mini_rl.lookup_env import (
    KVStoreEnv,
    LookupSumTask,
    LookupSumVerifier,
)


LOOKUP_APPLE = (
    '{"type":"tool_call","name":"lookup",'
    '"arguments":{"key":"apple"}}'
)

LOOKUP_BANANA = (
    '{"type":"tool_call","name":"lookup",'
    '"arguments":{"key":"banana"}}'
)

FINAL = '{"type":"final","answer":42}'


def make_task():
    return LookupSumTask(
        keys=("apple", "banana"),
        records=(
            ("apple", 17),
            ("banana", 25),
        ),
    )


class FakeTokenBackend:
    """Deterministic backend for testing token provenance.

    Each encode call produces a unique synthetic token.

    Sample calls return predefined tokens, logprobs
    and decoded responses.

    Prefixes are recorded to verify that generated
    tokens are preserved exactly across turns.
    """

    end_token_id = 99

    def __init__(self, outputs):
        self.outputs = iter(outputs)

        self.encoded = []
        self.prefixes = []

        self.decoded = {}

    def encode(self, text):
        self.encoded.append(text)

        return [
            100 + len(self.encoded)
        ]

    def decode(self, token_ids):
        return self.decoded[
            tuple(token_ids)
        ]

    def sample(self, prefix):
        self.prefixes.append(tuple(prefix))

        token_ids, logprobs, text = next(
            self.outputs
        )

        self.decoded[tuple(token_ids)] = text

        return TokenGeneration(
            token_ids=tuple(token_ids),
            logprobs=tuple(logprobs),
        )


def test_token_native_multi_turn_rollout():
    task = make_task()

    backend = FakeTokenBackend([
        (
            [21, 99],
            [-0.2, -0.1],
            LOOKUP_APPLE,
        ),
        (
            [22],
            [-0.3],
            LOOKUP_BANANA,
        ),
        (
            [23, 99],
            [-0.4, -0.2],
            FINAL,
        ),
    ])

    policy = RecordingPolicy(backend)

    trajectory = rollout_episode(
        task=task,
        policy=policy,
        env=KVStoreEnv(task.records),
        verifier=LookupSumVerifier(),
    )

    trace = policy.finish(trajectory)

    assert trajectory.reward == 1.0

    assert trace.input_ids == (
        101,
        21, 99,
        102,
        22,
        99,       # Harness-injected delimiter.
        103,
        23, 99,
    )

    assert trace.action_mask == (
        False,
        True, True,
        False,
        True,
        False,    # This EOS was not sampled.
        False,
        True, True,
    )

    assert trace.old_logprobs == (
        0.0,
        -0.2, -0.1,
        0.0,
        -0.3,
        0.0,
        0.0,
        -0.4, -0.2,
    )

    # Every later generation must reuse the exact
    # tokens generated in previous calls.
    assert backend.prefixes == [
        (101,),
        (101, 21, 99, 102),
        (101, 21, 99, 102, 22, 99, 103),
    ]

    # One initial prompt and two observations.
    assert len(backend.encoded) == 3

    assert LOOKUP_APPLE not in backend.encoded[1]
    assert LOOKUP_BANANA not in backend.encoded[2]


def test_agent_group_and_collation():
    task = make_task()

    backend = FakeTokenBackend([
        (
            [21, 99],
            [-0.2, -0.1],
            LOOKUP_APPLE,
        ),
        (
            [22, 99],
            [-0.3, -0.2],
            LOOKUP_BANANA,
        ),
        (
            [23, 99],
            [-0.4, -0.2],
            FINAL,
        ),
        (
            [24, 99],
            [-0.5, -0.1],
            '{"type":"final","answer":17}',
        ),
    ])

    trajectories = collect_agent_group(
        task=task,
        backend=backend,
        env_factory=lambda: KVStoreEnv(
            task.records
        ),
        verifier=LookupSumVerifier(),
        group_size=2,
    )

    batch = collate_agent_group(
        trajectories,
        pad_token_id=0,
    )

    assert batch.rewards.tolist() == [
        1.0,
        0.0,
    ]

    assert batch.input_ids.shape[0] == 2

    assert (
        len(trajectories[0].input_ids)
        > len(trajectories[1].input_ids)
    )

    assert batch.action_mask.sum(
        dim=1
    ).tolist() == [6, 2]

    # No padding token contributes to the action loss.
    assert not torch.any(
        batch.action_mask
        & ~batch.attention_mask
    )

    # The second trajectory starts a fresh prefix.
    assert len(backend.prefixes[3]) == 1


def make_training_batch():
    vocab_size = 5

    uniform_logprob = -math.log(vocab_size)

    return AgentRolloutBatch(
        input_ids=torch.tensor([
            [1, 2, 3, 4, 0],
            [1, 3, 0, 0, 0],
        ]),
        attention_mask=torch.tensor([
            [1, 1, 1, 1, 0],
            [1, 1, 0, 0, 0],
        ], dtype=torch.bool),
        action_mask=torch.tensor([
            [0, 1, 0, 1, 0],
            [0, 1, 0, 0, 0],
        ], dtype=torch.bool),
        old_logprobs=torch.tensor([
            [
                0,
                uniform_logprob,
                0,
                uniform_logprob,
                0,
            ],
            [
                0,
                uniform_logprob,
                0,
                0,
                0,
            ],
        ]),
        rewards=torch.tensor([
            1.0,
            0.0,
        ]),
    )


def test_action_logprobs_shift():
    batch = make_training_batch()

    logits = torch.zeros(
        (2, 5, 5),
        requires_grad=True,
    )

    logprobs, mask = action_logprobs(
        logits,
        batch,
    )

    assert mask.tolist() == [
        [True, False, True, False],
        [True, False, False, False],
    ]

    assert logprobs.shape == (3,)

    assert torch.allclose(
        logprobs,
        torch.full(
            (3,),
            -math.log(5),
        ),
    )


def test_agent_grpo_gradient_mask():
    batch = make_training_batch()

    logits = torch.zeros(
        (2, 5, 5),
        requires_grad=True,
    )

    loss, ratios = agent_grpo_loss(
        logits,
        batch,
    )

    # Behavior policy and current policy are identical.
    assert torch.allclose(
        ratios,
        torch.ones_like(ratios),
    )

    # Centered advantages make the initial mean loss
    # approximately zero.
    assert loss.item() == pytest.approx(
        0.0,
        abs=1e-6,
    )

    loss.backward()

    # Good action: increase sampled token probability.
    assert logits.grad[0, 0, 2] < 0

    # Bad action: decrease sampled token probability.
    assert logits.grad[1, 0, 3] > 0

    # Logits predicting an observation have no
    # direct policy loss gradient.
    assert torch.count_nonzero(
        logits.grad[0, 1]
    ).item() == 0

    # Padding and unused final logits are masked.
    assert torch.count_nonzero(
        logits.grad[0, 3:]
    ).item() == 0

    assert torch.count_nonzero(
        logits.grad[1, 1:]
    ).item() == 0


