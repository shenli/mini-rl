from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mini_rl.agent_llm import TokenTrajectory


@dataclass(frozen=True)
class AgentRolloutBatch:
    """A padded group of token-recorded agent trajectories.

    Dimensions:
        B: Number of trajectories in the group.
        T: Maximum padded trajectory length.

    input_ids: [B, T], int64
        Full token sequences.

    attention_mask: [B, T], bool
        True for all actual context and action tokens.
        False only for padding.

    action_mask: [B, T], bool
        True for policy-generated action tokens.

    old_logprobs: [B, T], float32
        Behavior policy logprobs aligned with token IDs.

    rewards: [B], float32
        One terminal reward per trajectory.

    Token dimension alignment:

        token_ids[t]
        action_mask[t]
        old_logprobs[t]

    all refer to the same target token.

    Teacher forcing logits at position t-1 predict
    the token at position t.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    action_mask: torch.Tensor
    old_logprobs: torch.Tensor
    rewards: torch.Tensor

    def to(self, device):
        """Move all training tensors to the target device."""
        return AgentRolloutBatch(
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            action_mask=self.action_mask.to(device),
            old_logprobs=self.old_logprobs.to(device),
            rewards=self.rewards.to(device),
        )


def collate_agent_group(
    trajectories: list[TokenTrajectory],
    pad_token_id: int,
) -> AgentRolloutBatch:
    """Right-pad trajectories into one GRPO group batch.

    Padding never contributes to attention or loss.
    Old logprobs at padding positions are placeholders.
    """
    if not trajectories:
        raise ValueError("Empty trajectory group")

    batch_size = len(trajectories)

    max_length = max(
        len(t.input_ids)
        for t in trajectories
    )

    input_ids = torch.full(
        (batch_size, max_length),
        pad_token_id,
        dtype=torch.long,
    )

    attention_mask = torch.zeros(
        (batch_size, max_length),
        dtype=torch.bool,
    )

    action_mask = torch.zeros(
        (batch_size, max_length),
        dtype=torch.bool,
    )

    old_logprobs = torch.zeros(
        (batch_size, max_length),
        dtype=torch.float32,
    )

    rewards = torch.tensor(
        [
            t.trajectory.reward
            for t in trajectories
        ],
        dtype=torch.float32,
    )

    for i, trajectory in enumerate(trajectories):
        length = len(trajectory.input_ids)

        input_ids[i, :length] = torch.tensor(
            trajectory.input_ids,
            dtype=torch.long,
        )

        attention_mask[i, :length] = True

        action_mask[i, :length] = torch.tensor(
            trajectory.action_mask,
            dtype=torch.bool,
        )

        old_logprobs[i, :length] = torch.tensor(
            trajectory.old_logprobs,
            dtype=torch.float32,
        )

    return AgentRolloutBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        action_mask=action_mask,
        old_logprobs=old_logprobs,
        rewards=rewards,
    )


def action_logprobs(
    logits: torch.Tensor,
    batch: AgentRolloutBatch,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute current logprobs for valid action tokens.

    Inputs:
        logits: [B, T, V]
        batch.input_ids: [B, T]

    After causal shift:
        shifted_logits: [B, T-1, V]
        targets: [B, T-1]
        mask: [B, T-1]

    Returns:
        selected_logprobs: [N]
            Logprobs for N valid action tokens.

        mask: [B, T-1]
            Positions used to select targets and
            their corresponding old logprobs.
    """
    shifted_logits = logits[:, :-1, :]

    targets = batch.input_ids[:, 1:]

    mask = (
        batch.action_mask[:, 1:]
        & batch.attention_mask[:, 1:]
    )

    # Select only the action-predicting positions
    # before computing vocabulary log-softmax.
    #
    # [N, V]
    action_logits = shifted_logits[mask].float()

    # [N]
    action_targets = targets[mask]

    selected_logprobs = (
        F.log_softmax(
            action_logits,
            dim=-1,
        )
        .gather(
            dim=-1,
            index=action_targets.unsqueeze(-1),
        )
        .squeeze(-1)
    )

    return selected_logprobs, mask


def agent_grpo_loss(
    logits: torch.Tensor,
    batch: AgentRolloutBatch,
    clip_eps: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute trajectory-normalized clipped GRPO loss.

    Each trajectory receives one group-relative
    advantage based on its terminal reward.

    Only valid policy-generated action tokens
    contribute directly to the loss.

    Aggregation:
        1. Average valid action losses per trajectory.
        2. Average trajectory losses across the group.

    Returns:
        loss: scalar tensor with autograd graph.
        ratios: detached per-action importance ratios,
            useful for debugging rollout/train consistency.
    """
    new_logprobs, mask = action_logprobs(
        logits,
        batch,
    )

    # Old probabilities refer to target tokens,
    # so they must use the same causal shift.
    old_logprobs = (
        batch.old_logprobs[:, 1:][mask]
    )

    # [B]: group-relative trajectory advantages.
    rewards = batch.rewards

    advantages = (
        rewards - rewards.mean()
    ) / (
        rewards.std(unbiased=False) + 1e-8
    )

    # [B, T-1] -> [N]
    token_advantages = (
        advantages[:, None]
        .expand_as(mask)[mask]
    )

    # [N]: one importance ratio per action token.
    ratios = torch.exp(
        new_logprobs - old_logprobs
    )

    clipped_ratios = ratios.clamp(
        1.0 - clip_eps,
        1.0 + clip_eps,
    )

    token_losses = -torch.minimum(
        ratios * token_advantages,
        clipped_ratios * token_advantages,
    )

    # Restore the association between action tokens
    # and their original trajectories.
    #
    # row_ids: [N]
    row_ids = mask.nonzero(
        as_tuple=True
    )[0]

    # [B]: sum of action token losses per trajectory.
    trajectory_loss_sums = (
        torch.zeros_like(rewards)
        .scatter_add(
            dim=0,
            index=row_ids,
            src=token_losses,
        )
    )

    # [B]: valid action token count per trajectory.
    action_counts = mask.sum(dim=1)

    if torch.any(action_counts == 0):
        raise ValueError(
            "Trajectory contains no valid actions"
        )

    trajectory_losses = (
        trajectory_loss_sums
        / action_counts
    )

    loss = trajectory_losses.mean()

    return loss, ratios.detach()