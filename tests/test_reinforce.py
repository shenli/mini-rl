import torch
from torch.distributions import Categorical

from mini_rl.bandit import Bandit, train_bandit
from mini_rl.losses import reinforce_loss


def test_positive_reward_gradient():
    logits = torch.zeros(
        3,
        requires_grad=True,
    )

    dist = Categorical(logits=logits)

    action = torch.tensor([2])
    reward = torch.tensor([1.0])

    log_probs = dist.log_prob(action)

    loss = reinforce_loss(
        log_probs,
        reward,
    )

    loss.backward()

    expected = torch.tensor([
        1 / 3,
        1 / 3,
        -2 / 3,
    ])

    torch.testing.assert_close(
        logits.grad,
        expected,
    )


def test_negative_reward_gradient():
    logits = torch.zeros(
        3,
        requires_grad=True,
    )

    dist = Categorical(logits=logits)

    action = torch.tensor([2])
    reward = torch.tensor([-1.0])

    loss = reinforce_loss(
        dist.log_prob(action),
        reward,
    )

    loss.backward()

    expected = torch.tensor([
        -1 / 3,
        -1 / 3,
        2 / 3,
    ])

    torch.testing.assert_close(
        logits.grad,
        expected,
    )

def test_zero_reward_gradient():
    logits = torch.zeros(
        3,
        requires_grad=True,
    )

    dist = Categorical(logits=logits)

    loss = reinforce_loss(
        dist.log_prob(torch.tensor([2])),
        torch.tensor([0.0]),
    )

    loss.backward()

    torch.testing.assert_close(
        logits.grad,
        torch.zeros(3),
    )


def test_bandit_training():
    torch.manual_seed(42)

    env = Bandit([0.0, 0.0, 1.0])

    policy, _ = train_bandit(env)

    with torch.no_grad():
        probs = torch.softmax(
            policy(),
            dim=-1,
        )

    assert probs.argmax().item() == 2
    assert probs[2].item() > 0.9