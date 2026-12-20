from dataclasses import dataclass, replace

import torch

from mini_rl.advantages import group_relative_advantages
from mini_rl.llm import (
    RolloutBatch,
    response_logprobs,
    rollout_group,
)
from mini_rl.losses import grpo_loss
from mini_rl.weights import (
    WeightSnapshot,
    export_weights,
    install_weights,
)


@dataclass
class VersionedRollout:
    """A rollout batch tagged with its generating policy version."""

    policy_version: int
    batch: RolloutBatch


def move_batch(
    batch: RolloutBatch,
    device: str | torch.device,
) -> RolloutBatch:
    """Copy rollout tensors to the destination device.

    Tensor shapes and non-tensor metadata are preserved.
    No computation graph is transferred.
    """
    return replace(
        batch,
        input_ids=batch.input_ids.detach().to(
            device, copy=True
        ),
        attention_mask=batch.attention_mask.detach().to(
            device, copy=True
        ),
        response_mask=batch.response_mask.detach().to(
            device, copy=True
        ),
        old_logprobs=batch.old_logprobs.detach().to(
            device, copy=True
        ),
        responses=list(batch.responses),
    )


class RolloutWorker:
    """Owns an inference-only model and generates rollouts.

    Model weights are updated only by installing
    explicit weight snapshots.
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

        self.policy_version = -1

        self.model.requires_grad_(False)
        self.model.eval()

    def sync_weights(
        self,
        snapshot: WeightSnapshot,
    ) -> None:
        """Install a strictly newer policy snapshot."""
        if snapshot.version <= self.policy_version:
            raise ValueError(
                "Cannot install an older or equal policy version"
            )

        install_weights(
            self.model,
            snapshot,
        )

        # Publish the version only after installation succeeds.
        self.policy_version = snapshot.version

    def collect(
        self,
        prompt: str,
        group_size: int = 4,
        max_new_tokens: int = 12,
    ) -> VersionedRollout:
        """Sample a group from the currently installed policy.

        Returns a CPU batch that can be sent to the trainer.
        """
        if self.policy_version < 0:
            raise RuntimeError(
                "Rollout worker has not received initial weights"
            )

        batch = rollout_group(
            self.model,
            self.tokenizer,
            prompt,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
        )

        return VersionedRollout(
            policy_version=self.policy_version,
            batch=move_batch(batch, "cpu"),
        )


class Trainer:
    """Owns the trainable policy and optimizer state.

    Each successful training update publishes a new
    policy version.
    """

    def __init__(
        self,
        model,
        lr: float = 1e-4,
        update_epochs: int = 2,
    ):
        self.model = model
        self.model.eval()

        self.device = next(model.parameters()).device
        self.policy_version = 0
        self.update_epochs = update_epochs

        parameters = [
            p for p in model.parameters()
            if p.requires_grad
        ]

        self.optimizer = torch.optim.AdamW(
            parameters,
            lr=lr,
        )

    def snapshot(self) -> WeightSnapshot:
        """Export the current published policy weights."""
        return export_weights(
            self.model,
            self.policy_version,
        )

    def update(
        self,
        rollout: VersionedRollout,
        rewards: list[float],
    ) -> list[float]:
        """Train on a rollout from the current policy version.

        Reuse the rollout for multiple optimization epochs.
        Returns one loss value per optimizer step.

        If all advantages are zero, skip the update without
        incrementing the policy version.
        """
        if rollout.policy_version != self.policy_version:
            raise ValueError(
                f"Policy version mismatch: "
                f"rollout={rollout.policy_version}, "
                f"trainer={self.policy_version}"
            )

        batch = move_batch(
            rollout.batch,
            self.device,
        )

        if len(rewards) != batch.input_ids.size(0):
            raise ValueError(
                "Reward count does not match batch size"
            )

        reward_tensor = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device,
        )

        advantages = group_relative_advantages(
            reward_tensor
        )

        # Check that both model instances evaluate the
        # sampled actions consistently before any update.
        with torch.no_grad():
            current_logprobs = response_logprobs(
                self.model, batch
            )

        mask = batch.response_mask

        torch.testing.assert_close(
            current_logprobs[mask],
            batch.old_logprobs[mask],
            atol=0.03,
            rtol=0.0,
        )

        if torch.all(advantages == 0):
            return []

        losses = []

        # Reuse the same rollout for multiple optimization epochs.
        #
        # Fixed throughout this loop:
        #   - Input token IDs and sampled actions
        #   - Old log probabilities
        #   - Rewards and advantages
        #
        # Recomputed at every iteration:
        #   - New log probabilities
        #   - Probability ratios
        #   - Loss and gradients
        #
        # Before the first optimizer step:
        #   current policy == rollout policy
        #   ratio ~= 1
        #
        # After the first optimizer step:
        #   current policy may differ from rollout policy
        for _ in range(self.update_epochs):
            new_logprobs = response_logprobs(
                self.model,
                batch,
            )

            loss = grpo_loss(
                new_logprobs=new_logprobs,
                old_logprobs=batch.old_logprobs,
                advantages=advantages,
                clip_eps=0.2,
                loss_mask=batch.response_mask,
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            losses.append(loss.item())

        if losses:
            self.policy_version += 1

        return losses