import torch
from torch import nn
from torch.distributions import Categorical

from mini_rl.losses import reinforce_loss
from mini_rl.advantages import leave_one_out_advantages



class Bandit:
    def __init__(self, rewards: list[float]):
        self.rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
        )

    @property
    def num_actions(self) -> int:
        return len(self.rewards)

    def step(
        self,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        return self.rewards[actions]


class BanditPolicy(nn.Module):
    def __init__(self, num_actions: int):
        super().__init__()

        self.logits = nn.Parameter(
            torch.zeros(num_actions)
        )

    def forward(self) -> torch.Tensor:
        return self.logits


def train_bandit(
    env: Bandit,
    steps: int = 200,
    batch_size: int = 32,
    lr: float = 0.2,
    use_baseline: bool = False,
) -> tuple[BanditPolicy, list[float]]:
    policy = BanditPolicy(env.num_actions)

    optimizer = torch.optim.SGD(
        policy.parameters(),
        lr=lr,
    )

    reward_history: list[float] = []

    for _ in range(steps):
        optimizer.zero_grad()

        # 1. Construct policy distribution.
        dist = Categorical(logits=policy())

        # 2. Rollout: sample actions.
        actions = dist.sample((batch_size,))

        # 3. Environment returns rewards.
        rewards = env.step(actions)

        # 4. Compute sampled action log probabilities.
        log_probs = dist.log_prob(actions)

        # 5. Compute policy gradient loss.
        if use_baseline:
            advantages = leave_one_out_advantages(
                rewards
            )
        else:
            advantages = rewards

        loss = reinforce_loss(
            log_probs,
            advantages,
        )

        # 6. Update policy parameters.
        loss.backward()
        optimizer.step()

        reward_history.append(
            rewards.mean().item()
        )

    return policy, reward_history