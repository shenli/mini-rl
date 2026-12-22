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
    normalize_group_rewards,
    plan_micro_batches,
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


def test_plan_micro_batches():
    plans = plan_micro_batches(
        group_size=5,
        micro_batch_size=2,
    )

    assert len(plans) == 3

    assert [
        (p.start, p.stop)
        for p in plans
    ] == [
        (0, 2),
        (2, 4),
        (4, 5),
    ]

    assert [
        p.size for p in plans
    ] == [2, 2, 1]

    assert [
        p.loss_weight for p in plans
    ] == pytest.approx([
        0.4,
        0.4,
        0.2,
    ])

    assert sum(
        p.loss_weight for p in plans
    ) == pytest.approx(1.0)

def test_micro_batch_larger_than_group():
    plans = plan_micro_batches(
        group_size=3,
        micro_batch_size=8,
    )

    assert len(plans) == 1
    assert plans[0].size == 3
    assert plans[0].loss_weight == 1.0


@pytest.mark.parametrize(
    "group_size,micro_batch_size",
    [
        (0, 1),
        (4, 0),
        (4, -1),
    ],
)
def test_invalid_micro_batch_size(
    group_size,
    micro_batch_size,
):
    with pytest.raises(ValueError):
        plan_micro_batches(
            group_size,
            micro_batch_size,
        )

def test_normalize_group_rewards():
    rewards = torch.tensor([
        0.0, 0.0, 0.0, 1.0
    ])

    advantages = normalize_group_rewards(rewards)

    expected = torch.tensor([
        -0.577350,
        -0.577350,
        -0.577350,
         1.732051,
    ])

    torch.testing.assert_close(
        advantages,
        expected,
        atol=1e-5,
        rtol=1e-5,
    )

    equal_rewards = torch.ones(4)

    torch.testing.assert_close(
        normalize_group_rewards(equal_rewards),
        torch.zeros(4),
    )


@pytest.mark.parametrize(
    "micro_batch_size",
    [1, 2, 3, 5, 8],
)
def test_micro_batch_gradient_equivalence(
    micro_batch_size,
):
    """Verify that micro-batching preserves GRPO gradients.

    This test uses:
    - different trajectory lengths
    - different action token counts
    - a complete group containing five trajectories
    - uneven micro-batch sizes

    The accumulated gradient must match the gradient
    produced by training the complete group at once.
    """
    torch.manual_seed(42)

    group_size = 5
    seq_len = 4
    vocab_size = 7

    logits = torch.randn(
        group_size,
        seq_len,
        vocab_size,
        requires_grad=True,
    )

    input_ids = torch.tensor([
        [0, 1, 2, 3],
        [0, 2, 3, 0],
        [0, 4, 0, 0],
        [0, 2, 3, 4],
        [0, 1, 4, 0],
    ])

    attention_mask = torch.tensor([
        [True, True, True, True],
        [True, True, True, False],
        [True, True, False, False],
        [True, True, True, True],
        [True, True, True, False],
    ])

    # Some valid context tokens do not belong
    # to the model-generated actions.
    action_mask = torch.tensor([
        [False, True, True, True],
        [False, True, True, False],
        [False, True, False, False],
        [False, True, False, True],
        [False, False, True, False],
    ])

    rewards = torch.tensor([
        0.0, 1.0, 0.0, 1.0, 1.0
    ])

    old_logprobs = torch.zeros(
        group_size,
        seq_len,
    )

    with torch.no_grad():
        old_logprobs[:, 1:] = (
            logits[:, :-1, :]
            .log_softmax(dim=-1)
            .gather(
                dim=-1,
                index=input_ids[:, 1:].unsqueeze(-1),
            )
            .squeeze(-1)
        )

        # Introduce different importance ratios,
        # including some outside the clipping range.
        old_logprobs[:, 1:] += torch.tensor([
            0.1, -0.25, 0.0
        ])

    batch = AgentRolloutBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        action_mask=action_mask,
        old_logprobs=old_logprobs,
        rewards=rewards,
    )

    advantages = normalize_group_rewards(rewards)

    # ----------------------------------------
    # Method 1: train the complete group.
    # ----------------------------------------
    full_loss, _ = agent_grpo_loss(
        logits,
        batch,
        advantages=advantages,
    )

    full_loss_value = full_loss.detach()

    full_grad = torch.autograd.grad(
        full_loss,
        logits,
    )[0]

    # ----------------------------------------
    # Method 2: accumulate micro-batch gradients.
    # ----------------------------------------
    plans = plan_micro_batches(
        group_size,
        micro_batch_size,
    )

    accumulated_loss = torch.zeros(())

    for plan in plans:

        indices = plan.indices

        # Mimic dynamic padding: trim each micro-batch
        # to its longest actual trajectory.
        width = int(
            attention_mask[indices]
            .sum(dim=1)
            .max()
            .item()
        )

        micro_batch = AgentRolloutBatch(
            input_ids=input_ids[indices, :width],
            attention_mask=attention_mask[indices, :width],
            action_mask=action_mask[indices, :width],
            old_logprobs=old_logprobs[indices, :width],
            rewards=rewards[indices],
        )

        micro_loss, _ = agent_grpo_loss(
            logits[indices, :width, :],
            micro_batch,
            advantages=advantages[indices],
        )

        scaled_loss = (
            micro_loss * plan.loss_weight
        )

        accumulated_loss += scaled_loss.detach()

        scaled_loss.backward()

    # The loss values must be equivalent.
    torch.testing.assert_close(
        accumulated_loss,
        full_loss_value,
        atol=1e-6,
        rtol=1e-5,
    )

    # The gradients must be equivalent.
    torch.testing.assert_close(
        logits.grad,
        full_grad,
        atol=1e-6,
        rtol=1e-5,
    )

    # Ensure the test actually produces learning gradients.
    assert full_grad.abs().sum().item() > 0