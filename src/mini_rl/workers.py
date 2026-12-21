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
        max_policy_lag: int = 0, # allow staled policy rollout
    ):
        self.model = model
        self.model.eval()

        self.device = next(model.parameters()).device
        self.policy_version = 0
        self.update_epochs = update_epochs

        if max_policy_lag < 0:
            raise ValueError(
                "max_policy_lag must be non-negative"
            )

        # Maximum allowed distance between the current
        # training policy and the behavior policy.
        #
        # 0: synchronous RL
        # 1: one published policy version behind
        self.max_policy_lag = max_policy_lag

        parameters = [
            p for p in model.parameters()
            if p.requires_grad
        ]

        self.optimizer = torch.optim.AdamW(
            parameters,
            lr=lr,
        )

    def _validate_policy_version(
        self,
        rollout: VersionedRollout,
    ) -> int:
        """Validate the behavior policy version.

        Returns:
            Policy lag measured in published policy versions.

        Raises:
            ValueError: If the rollout comes from a future
                policy or exceeds the allowed staleness.

        A published policy version may represent multiple
        optimizer steps.
        """
        lag = (
            self.policy_version
            - rollout.policy_version
        )

        if (
            rollout.policy_version < 0
            or lag < 0
            or lag > self.max_policy_lag
        ):
            raise ValueError(
                f"Policy version mismatch: "
                f"rollout={rollout.policy_version}, "
                f"trainer={self.policy_version}, "
                f"lag={lag}, "
                f"max_lag={self.max_policy_lag}"
            )

        return lag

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
        """Train on a single prompt group.

        Keep the previous single-group interface for
        backward compatibility.
        """
        return self.update_groups(
            [rollout],
            [rewards],
        )


    def update_groups(
        self,
        rollouts: list[VersionedRollout],
        group_rewards: list[list[float]],
    ) -> list[float]:
        """Perform one training update over multiple prompt groups.

        Each group has its own reward normalization.

        Gradients are accumulated across groups. The optimizer
        runs once per update epoch, not once per group.

        Old logprobs and advantages remain fixed across
        all update epochs.

        The policy version is published only after the full
        training update completes.
        """
        if not rollouts:
            raise ValueError("No rollout groups")

        if len(rollouts) != len(group_rewards):
            raise ValueError("Group/reward count mismatch")

        num_groups = len(rollouts)

        # Validate every policy version before changing
        # model parameters.
        # Validate all groups before modifying any parameters.
        for rollout in rollouts:
            self._validate_policy_version(rollout)

        prepared = []

        # Prepare groups and compute fixed advantages.
        for rollout, rewards in zip(
            rollouts,
            group_rewards,
            strict=True,
        ):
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

            # Normalize rewards within this prompt group.
            # Never normalize across different prompts.
            advantages = group_relative_advantages(
                reward_tensor
            )

            with torch.no_grad():
                current_logprobs = response_logprobs(
                    self.model,
                    batch,
                )

            mask = batch.response_mask

            current = current_logprobs[mask]
            old = batch.old_logprobs[mask]

            # Reject invalid probabilities for both
            # fresh and stale rollout data.
            if (
                not torch.isfinite(current).all()
                or not torch.isfinite(old).all()
            ):
                raise ValueError(
                    "Non-finite response log probabilities"
                )

            if rollout.policy_version == self.policy_version:
                # Fresh rollout:
                # The trainer and behavior policy should
                # produce approximately identical logprobs.
                torch.testing.assert_close(
                    current,
                    old,
                    atol=0.03,
                    rtol=0.0,
                )

            # Stale rollout:
            # Logprob differences are expected.
            # Preserve old_logprobs from the behavior policy.
            # GRPO handles the difference through the ratio.

            # Groups with zero advantages contribute
            # zero policy gradient.
            if torch.any(advantages != 0):
                prepared.append(
                    (batch, advantages)
                )

        if not prepared:
            return []

        losses = []

        for _ in range(self.update_epochs):

            # Reset gradients once per update epoch,
            # not once per group.
            self.optimizer.zero_grad(
                set_to_none=True
            )

            total_loss = 0.0

            for batch, advantages in prepared:

                # Teacher forcing on previously sampled tokens.
                # This creates a computation graph for this group.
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

                # Average over all original groups,
                # including groups with zero advantage.
                scaled_loss = loss / num_groups

                if not torch.isfinite(scaled_loss):
                    raise FloatingPointError(
                        "Non-finite GRPO loss"
                    )

                # Accumulate gradients into parameter.grad.
                scaled_loss.backward()

                total_loss += scaled_loss.item()

            # All groups in this epoch were evaluated
            # before any model parameter was updated.
            self.optimizer.step()

            losses.append(total_loss)

        if losses:
            self.policy_version += 1

        return losses