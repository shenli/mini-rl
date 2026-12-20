import torch


def reinforce_loss(
    log_probs: torch.Tensor,
    rewards: torch.Tensor,
) -> torch.Tensor:
    """
    REINFORCE policy gradient loss.

    Args:
        log_probs: [B]
        rewards: [B]

    Returns:
        Scalar loss.
    """
    rewards = rewards.detach()

    return -(rewards * log_probs).mean()


def grpo_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the clipped GRPO policy loss.

    Args:
        new_logprobs: [B, T], computed using the current policy.
            Recomputed at every optimizer step.
        old_logprobs: [B, T], recorded during rollout.
            Fixed throughout all update epochs.
        advantages: [B], group-relative normalized rewards.
            Fixed throughout all update epochs.
        clip_eps: Clipping range for the probability ratio.
        loss_mask: [B, T], valid response token positions.

    Returns:
        A scalar loss to minimize.

    Notes:
        At the first training forward, the probability ratio
        should be approximately 1 if both policies are identical.
        Subsequent optimizer steps may change the ratio.

        A ratio of 1 does not imply zero gradients.
    """
    old_logprobs = old_logprobs.detach()
    advantages = advantages.detach()

    log_ratio = new_logprobs - old_logprobs

    if loss_mask is not None:
        log_ratio = log_ratio.masked_fill(
            ~loss_mask,
            0.0,
        )

    # Importance sampling ratio:
    # pi_current(action | state) / pi_old(action | state)
    #
    # Old logprobs remain fixed, while new logprobs change
    # after each optimizer step.
    ratio = torch.exp(log_ratio)

    clipped_ratio = torch.clamp(
        ratio,
        1.0 - clip_eps,
        1.0 + clip_eps,
    )

    # [B] -> [B, 1]
    advantages = advantages.unsqueeze(-1)

    objective1 = ratio * advantages
    objective2 = clipped_ratio * advantages

    # Stop rewarding excessive probability increases for good actions.
    # Stop rewarding excessive probability decreases for bad actions.
    # Keep the corrective gradient when the probability moves
    # in the wrong direction.
    token_loss = -torch.minimum(
        objective1,
        objective2,
    )

    if loss_mask is None:
        return token_loss.mean()

    token_loss = token_loss.masked_fill(
        ~loss_mask,
        0.0,
    )

    valid_counts = loss_mask.sum(dim=-1)

    if (valid_counts == 0).any():
        raise ValueError(
            "Each response needs valid tokens"
        )

    sequence_loss = (
        token_loss.sum(dim=-1) / valid_counts
    )

    return sequence_loss.mean()