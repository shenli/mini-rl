"""Synchronous GRPO training with separate model instances.

Training iteration:
    1. Rollout worker samples multiple responses.
    2. Environment evaluates each response.
    3. Trainer computes group-relative advantages.
    4. Trainer reuses the rollout for multiple optimizer steps.
    5. Trainer publishes an updated weight snapshot.
    6. Rollout worker installs the new policy version.

Rollout performs autoregressive generation with sampling
and without gradients.

Training performs teacher-forced forward passes without
sampling, followed by backward propagation and optimization.

The rollout policy remains frozen during training.
The training policy changes after each optimizer step.
Both policies are synchronized before the next rollout.
"""
import argparse
import random

import torch

from mini_rl.llm import load_policy
from mini_rl.math_env import MathProblem
from mini_rl.workers import (
    RolloutWorker,
    Trainer,
)


def get_device() -> str:
    """Select an available local compute device."""
    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def sync_policy(trainer: Trainer, worker: RolloutWorker):
    """Publish trainer weights to the rollout worker."""
    snapshot = trainer.snapshot()

    worker.sync_weights(snapshot)

    print(
        f"Weight sync: "
        f"version={snapshot.version}, "
        f"size={snapshot.nbytes / 1024**2:.2f} MiB"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rollout-device",
        default=get_device(),
    )
    parser.add_argument(
        "--train-device",
        default=get_device(),
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--update-epochs",
        type=int,
        default=2,
    )

    args = parser.parse_args()

    torch.manual_seed(42)
    rng = random.Random(42)

    # Two independent model instances.
    train_model, _ = load_policy(
        args.train_device
    )

    rollout_model, tokenizer = load_policy(
        args.rollout_device
    )

    trainer = Trainer(
        train_model,
        update_epochs=args.update_epochs,
    )

    worker = RolloutWorker(
        rollout_model,
        tokenizer,
    )

    # Initial policy synchronization.
    sync_policy(trainer, worker)

    for step in range(args.steps):
        problem = MathProblem(
            a=rng.randint(10, 99),
            b=rng.randint(10, 99),
        )

        # 1. Generate trajectories.
        rollout = worker.collect(
            problem.prompt,
            group_size=args.group_size,
        )

        # 2. Evaluate responses.
        rewards = [
            problem.reward(response)
            for response in rollout.batch.responses
        ]

        print(
            f"\nstep={step} "
            f"rollout_version={rollout.policy_version} "
            f"mean_reward={sum(rewards) / len(rewards):.2f}"
        )

        for response, reward in zip(
            rollout.batch.responses,
            rewards,
        ):
            print(f"  {response!r}: {reward}")

        # 3. Update the training policy.
        losses = trainer.update(
            rollout,
            rewards,
        )

        if not losses:
            print("No learning signal, skip update")
            continue

        print(
            f"Training completed: "
            f"version={trainer.policy_version}, "
            f"losses={losses}"
        )

        # 4. Publish the updated policy.
        sync_policy(trainer, worker)


if __name__ == "__main__":
    main()