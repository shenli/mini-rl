import torch

from mini_rl.logprobs import (
    response_nll_loss,
    token_logprobs,
)


def main():
    input_ids = torch.tensor([
        [0, 1, 2, 0],
    ])

    probs = torch.tensor([
        [
            [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7],
            [0.8, 0.1, 0.1],
            [0.3, 0.3, 0.4],
        ],
    ])

    logits = probs.log().requires_grad_(True)

    response_mask = torch.tensor([
        [False, False, True, True],
    ])

    log_probs = token_logprobs(
        logits,
        input_ids,
    )

    loss = response_nll_loss(
        logits,
        input_ids,
        response_mask,
    )

    print("Input IDs:", input_ids)
    print("Token logprobs:", log_probs)
    print("Loss:", loss.item())

    loss.backward()

    print("Logits gradients:")
    print(logits.grad)


if __name__ == "__main__":
    main()