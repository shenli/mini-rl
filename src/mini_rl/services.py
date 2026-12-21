import os

from dataclasses import dataclass

import torch

from mini_rl.llm import load_policy
from mini_rl.weights import WeightSnapshot
from mini_rl.workers import (
    RolloutWorker,
    Trainer,
    VersionedRollout,
)


@dataclass
class UpdateResult:
    """Result of one complete trainer update.

    The policy version is incremented once after all
    optimization epochs have completed.
    """

    policy_version: int
    losses: list[float]


def make_rollout_service(
    device: str,
    seed: int = 42,
) -> dict:
    """Initialize an inference-only worker in a child process.

    The model and tokenizer are owned exclusively by
    this worker process.
    """
    torch.manual_seed(seed)

    model, tokenizer = load_policy(device)

    worker = RolloutWorker(
        model,
        tokenizer,
    )

    def sync_weights(
        snapshot: WeightSnapshot,
    ) -> int:
        """Install a policy snapshot and return its version."""
        worker.sync_weights(snapshot)

        return worker.policy_version

    return {
        "pid": os.getpid,
        "collect": worker.collect,
        "sync_weights": sync_weights,
    }

def make_trainer_service(
    device: str,
    update_epochs: int = 2,
    seed: int = 42,
) -> dict:
    """Initialize a trainable policy in a child process.

    The model, gradients, and optimizer states are owned
    exclusively by the trainer process.
    """
    torch.manual_seed(seed)

    model, _ = load_policy(device)

    trainer = Trainer(
        model,
        update_epochs=update_epochs,
    )

    def update(
        rollout: VersionedRollout,
        rewards: list[float],
    ) -> UpdateResult:
        """Execute all optimization epochs for one rollout."""
        losses = trainer.update(
            rollout,
            rewards,
        )

        return UpdateResult(
            policy_version=trainer.policy_version,
            losses=losses,
        )

    def update_groups(
        rollouts: list[VersionedRollout],
        group_rewards: list[list[float]],
    ) -> UpdateResult:
        """Train on multiple prompt groups in one RPC."""
        losses = trainer.update_groups(
            rollouts,
            group_rewards,
        )

        return UpdateResult(
            policy_version=trainer.policy_version,
            losses=losses,
        )

    return {
        "pid": os.getpid,
        "update": update,
        "update_groups": update_groups,
        "snapshot": trainer.snapshot,
    }