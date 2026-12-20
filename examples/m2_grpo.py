import torch

from mini_rl.grpo import train_grpo
from mini_rl.sequence import (
    SequenceEnv,
    rollout,
)


def main():
    torch.manual_seed(42)

    env = SequenceEnv([1, 0, 1])

    policy, history = train_grpo(env)

    for step in range(0, len(history), 30):
        print(
            f"rollout_step={step:3d}, "
            f"reward={history[step]:.4f}"
        )

    probs = policy.logits.detach().softmax(
        dim=-1
    )

    success_probability = (
        probs[0, 1]
        * probs[2, 0]
        * probs[5, 1]
    )

    print(
        "Success probability:",
        success_probability.item(),
    )

    batch = rollout(
        policy,
        env,
        batch_size=10,
    )

    print("Generated sequences:")
    print(batch.actions)

    print("Rewards:")
    print(batch.rewards)


if __name__ == "__main__":
    main()