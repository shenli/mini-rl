import pytest
import torch

from mini_rl.advantages import (
    centered_advantages,
    leave_one_out_advantages,
)
from mini_rl.bandit import Bandit, train_bandit


def test_centered_advantages():
    rewards = torch.tensor([
        1.0, 0.0, 1.0, 0.0
    ])

    actual = centered_advantages(rewards)

    expected = torch.tensor([
        0.5, -0.5, 0.5, -0.5
    ])

    torch.testing.assert_close(
        actual,
        expected,
    )


def test_leave_one_out_advantages():
    rewards = torch.tensor([
        1.0, 0.0, 1.0, 0.0
    ])

    actual = leave_one_out_advantages(rewards)

    expected = torch.tensor([
        2 / 3, -2 / 3, 2 / 3, -2 / 3
    ])

    torch.testing.assert_close(
        actual,
        expected,
    )


def test_equal_rewards():
    rewards = torch.ones(8)

    torch.testing.assert_close(
        centered_advantages(rewards),
        torch.zeros(8),
    )

    torch.testing.assert_close(
        leave_one_out_advantages(rewards),
        torch.zeros(8),
    )


def test_single_sample():
    rewards = torch.tensor([1.0])

    with pytest.raises(ValueError):
        leave_one_out_advantages(rewards)


def test_detached_advantages():
    rewards = torch.tensor(
        [1.0, 0.0],
        requires_grad=True,
    )

    advantages = leave_one_out_advantages(
        rewards
    )

    assert not advantages.requires_grad


def test_bandit_with_baseline():
    torch.manual_seed(42)

    env = Bandit([0.0, 0.0, 1.0])

    policy, _ = train_bandit(
        env,
        use_baseline=True,
    )

    probs = policy().detach().softmax(dim=-1)

    assert probs[2].item() > 0.9


def test_equal_reward_policy_unchanged():
    torch.manual_seed(42)

    env = Bandit([1.0, 1.0, 1.0])

    policy, _ = train_bandit(
        env,
        use_baseline=True,
    )

    torch.testing.assert_close(
        policy.logits.detach(),
        torch.zeros(3),
    )