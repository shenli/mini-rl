import torch


def centered_advantages(
    rewards: torch.Tensor,
) -> torch.Tensor:
    """
    Compute advantages using the group mean.

    Args:
        rewards: [B]

    Returns:
        advantages: [B]
    """
    rewards = rewards.detach()

    baseline = rewards.mean()

    return rewards - baseline


def leave_one_out_advantages(
    rewards: torch.Tensor,
) -> torch.Tensor:
    """
    Compute advantages using other samples
    as the baseline.
    """
    rewards = rewards.detach()

    n = rewards.numel()

    if n < 2:
        raise ValueError(
            "At least two samples are required"
        )

    baselines = (
        rewards.sum() - rewards
    ) / (n - 1)

    return rewards - baselines


def group_relative_advantages(
    rewards: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Normalize rewards independently within each prompt group.

    Args:
        rewards: Tensor with shape [..., G], where G is the
            number of responses sampled from the same prompt.

    Returns:
        Advantages with the same shape as rewards.

    Notes:
        Positive advantage: better than the group average.
        Negative advantage: worse than the group average.
        Zero advantage: no relative learning signal.

        Advantages depend only on rewards, not on logits
        or token probabilities.

        Each response shares its advantage across all
        generated tokens.
    """
    rewards = rewards.detach()

    mean = rewards.mean(
        dim=-1,
        keepdim=True,
    )

    std = rewards.std(
        dim=-1,
        correction=0,
        keepdim=True,
    )

    return (rewards - mean) / (std + eps)