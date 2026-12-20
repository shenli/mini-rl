from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical

from mini_rl.advantages import leave_one_out_advantages
from mini_rl.losses import reinforce_loss


class SequenceEnv:
    def __init__(self, target: list[int]):
        self.target = torch.tensor(
            target,
            dtype=torch.long,
        )

        self.horizon = len(target)

    def reward(
        self,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        actions: [B, T]
        returns: [B]
        """
        correct = actions == self.target

        return correct.all(dim=-1).float()


class PrefixPolicy(nn.Module):
    def __init__(self, horizon: int):
        super().__init__()

        num_states = 2 ** horizon - 1

        self.logits = nn.Parameter(
            torch.zeros(num_states, 2)
        )

    def forward(
        self,
        states: torch.Tensor,
    ) -> torch.Tensor:
        return self.logits[states]

@dataclass
class TrajectoryBatch:
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor

    old_logprobs: torch.Tensor | None = None

@torch.no_grad()
def rollout(
    policy: PrefixPolicy,
    env: SequenceEnv,
    batch_size: int,
) -> TrajectoryBatch:
    states = torch.zeros(
        batch_size,
        dtype=torch.long,
    )

    state_history = []
    action_history = []
    logprob_history = []

    for _ in range(env.horizon):
        logits = policy(states)

        dist = Categorical(logits=logits)

        actions = dist.sample()

        log_probs = dist.log_prob(actions)

        state_history.append(states)
        action_history.append(actions)
        logprob_history.append(log_probs)

        states = 2 * states + 1 + actions

    all_states = torch.stack(
        state_history,
        dim=1,
    )

    all_actions = torch.stack(
        action_history,
        dim=1,
    )

    old_logprobs = torch.stack(
        logprob_history,
        dim=1,
    )

    rewards = env.reward(all_actions)

    return TrajectoryBatch(
        states=all_states,
        actions=all_actions,
        rewards=rewards,
        old_logprobs=old_logprobs,
    )


def trajectory_logprobs(
    policy: PrefixPolicy,
    batch: TrajectoryBatch,
) -> torch.Tensor:
    return action_logprobs(
        policy,
        batch,
    ).sum(dim=-1)


def train_sequence(
    env: SequenceEnv,
    steps: int = 300,
    batch_size: int = 64,
    lr: float = 0.3,
) -> tuple[PrefixPolicy, list[float]]:
    policy = PrefixPolicy(env.horizon)

    optimizer = torch.optim.SGD(
        policy.parameters(),
        lr=lr,
    )

    reward_history: list[float] = []

    for _ in range(steps):
        # 1. Rollout without gradients.
        batch = rollout(
            policy,
            env,
            batch_size,
        )

        # 2. Compute advantage.
        advantages = leave_one_out_advantages(
            batch.rewards
        )

        # 3. Recompute log probabilities.
        log_probs = trajectory_logprobs(
            policy,
            batch,
        )

        # 4. Compute REINFORCE loss.
        loss = reinforce_loss(
            log_probs,
            advantages,
        )

        # 5. Update policy.
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        reward_history.append(
            batch.rewards.mean().item()
        )

    return policy, reward_history


def action_logprobs(
    policy: PrefixPolicy,
    batch: TrajectoryBatch,
) -> torch.Tensor:
    """
    Returns:
        Log probabilities: [B, T]
    """
    logits = policy(batch.states)

    dist = Categorical(logits=logits)

    return dist.log_prob(batch.actions)