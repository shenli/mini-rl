import torch

from mini_rl.advantages import (
    group_relative_advantages,
)
from mini_rl.losses import grpo_loss
from mini_rl.sequence import (
    PrefixPolicy,
    SequenceEnv,
    action_logprobs,
    rollout,
)


def train_grpo(
    env: SequenceEnv,
    steps: int = 300,
    group_size: int = 64,
    update_epochs: int = 4,
    lr: float = 0.2,
    clip_eps: float = 0.2,
) -> tuple[PrefixPolicy, list[float]]:
    policy = PrefixPolicy(env.horizon)

    optimizer = torch.optim.SGD(
        policy.parameters(),
        lr=lr,
    )

    reward_history: list[float] = []

    for _ in range(steps):

        # 1. Generate a group of trajectories.
        batch = rollout(
            policy,
            env,
            batch_size=group_size,
        )

        # 2. Compute group-relative advantages.
        advantages = group_relative_advantages(
            batch.rewards
        )

        old_logprobs = batch.old_logprobs

        assert old_logprobs is not None

        # 3. Reuse rollout data for multiple updates.
        for _ in range(update_epochs):
            new_logprobs = action_logprobs(
                policy,
                batch,
            )

            loss = grpo_loss(
                new_logprobs=new_logprobs,
                old_logprobs=old_logprobs,
                advantages=advantages,
                clip_eps=clip_eps,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        reward_history.append(
            batch.rewards.mean().item()
        )

    return policy, reward_history