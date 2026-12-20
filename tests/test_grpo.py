import torch

from mini_rl.advantages import (
    group_relative_advantages,
)
from mini_rl.grpo import train_grpo
from mini_rl.losses import grpo_loss
from mini_rl.sequence import (
    PrefixPolicy,
    SequenceEnv,
    action_logprobs,
    rollout,
)


def test_group_relative_advantages():
    rewards = torch.tensor([
        [1.0, 0.0, 1.0, 0.0],
        [3.0, 3.0, 3.0, 3.0],
    ])

    actual = group_relative_advantages(
        rewards
    )

    expected = torch.tensor([
        [1.0, -1.0, 1.0, -1.0],
        [0.0, 0.0, 0.0, 0.0],
    ])

    torch.testing.assert_close(
        actual,
        expected,
    )

def test_grpo_clipping():
    old_logprobs = torch.full(
        (2, 2),
        -2.0,
    )

    ratios = torch.tensor([
        [1.5, 0.5],
        [1.5, 0.5],
    ])

    new_logprobs = (
        old_logprobs + ratios.log()
    ).requires_grad_()

    advantages = torch.tensor([
        1.0,
        -1.0,
    ])

    loss = grpo_loss(
        new_logprobs,
        old_logprobs,
        advantages,
    )

    torch.testing.assert_close(
        loss,
        torch.tensor(0.15),
    )

    loss.backward()

    expected_grad = torch.tensor([
        [0.0, -0.125],
        [0.375, 0.0],
    ])

    torch.testing.assert_close(
        new_logprobs.grad,
        expected_grad,
    )

def test_old_logprobs_detached():
    old_logprobs = torch.tensor(
        [[-1.0]],
        requires_grad=True,
    )

    new_logprobs = torch.tensor(
        [[-1.0]],
        requires_grad=True,
    )

    advantages = torch.tensor([1.0])

    loss = grpo_loss(
        new_logprobs,
        old_logprobs,
        advantages,
    )

    loss.backward()

    assert old_logprobs.grad is None

    torch.testing.assert_close(
        new_logprobs.grad,
        torch.tensor([[-1.0]]),
    )

def test_rollout_logprob_alignment():
    torch.manual_seed(42)

    env = SequenceEnv([1, 0, 1])
    policy = PrefixPolicy(3)

    batch = rollout(
        policy,
        env,
        batch_size=8,
    )

    new_logprobs = action_logprobs(
        policy,
        batch,
    )

    assert batch.old_logprobs is not None
    assert not batch.old_logprobs.requires_grad
    assert new_logprobs.requires_grad

    torch.testing.assert_close(
        new_logprobs,
        batch.old_logprobs,
    )

def test_grpo_loss_mask():
    old_logprobs = torch.full(
        (2, 2),
        -1.0,
    )

    new_logprobs = (
        old_logprobs.clone()
        .requires_grad_()
    )

    advantages = torch.tensor([
        1.0, -1.0
    ])

    mask = torch.tensor([
        [True, False],
        [True, True],
    ])

    loss = grpo_loss(
        new_logprobs,
        old_logprobs,
        advantages,
        loss_mask=mask,
    )

    loss.backward()

    expected = torch.tensor([
        [-0.5, 0.0],
        [0.25, 0.25],
    ])

    torch.testing.assert_close(
        new_logprobs.grad,
        expected,
    )

def test_grpo_training():
    torch.manual_seed(42)

    env = SequenceEnv([1, 0, 1])

    policy, _ = train_grpo(env)

    probs = policy.logits.detach().softmax(
        dim=-1,
    )

    success_probability = (
        probs[0, 1]
        * probs[2, 0]
        * probs[5, 1]
    )

    assert success_probability.item() > 0.9