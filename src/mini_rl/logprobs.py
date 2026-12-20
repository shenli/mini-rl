import torch
import torch.nn.functional as F


def token_logprobs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute next-token log probabilities for known tokens.

    Args:
        logits: Model output logits with shape [B, T, V].
        input_ids: Input token IDs with shape [B, T].

    Returns:
        Log probabilities with shape [B, T - 1].
        result[b, t] is the log probability of input_ids[b, t + 1]
        predicted from the prefix input_ids[b, :t + 1].

    Notes:
        This function does not perform sampling or apply a loss mask.
        Gradients flow through logits.
    """
    # Position t predicts the token at position t + 1.
    shifted_logits = logits[:, :-1, :] # [0, n-1]
    shifted_targets = input_ids[:, 1:] # [1, n]

    # Compute log probabilities in FP32 for numerical stability.
    if shifted_logits.dtype in (
        torch.float16,
        torch.bfloat16,
    ):
        shifted_logits = shifted_logits.float()

    # [B, T - 1, V]
    logprobs = F.log_softmax(
        shifted_logits,
        dim=-1,
    )

    # Select the log probability of each known target token.
    # [B, T - 1, V] -> [B, T - 1]
    return logprobs.gather(
        dim=-1,
        index=shifted_targets.unsqueeze(-1),
    ).squeeze(-1)


def masked_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the mean over valid positions.

    Both tensors must have the same shape.
    """
    selected = values.masked_select(mask)

    if selected.numel() == 0:
        raise ValueError("Mask contains no valid tokens")

    return selected.mean()


def response_nll_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Compute NLL over response tokens only.

    Args:
        logits: [B, T, V]
        input_ids: [B, T]
        response_mask: [B, T], boolean

    Returns:
        Scalar loss.
    """
    log_probs = token_logprobs(
        logits,
        input_ids,
    )

    # The mask follows target-token positions.
    loss_mask = response_mask[:, 1:]

    return -masked_mean(log_probs, loss_mask)