import pytest
import torch
import torch.nn.functional as F

from mini_rl.logprobs import (
    masked_mean,
    response_nll_loss,
    token_logprobs,
)


def test_token_logprobs():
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

    actual = token_logprobs(
        probs.log(),
        input_ids,
    )

    expected = torch.tensor([
        [0.6, 0.7, 0.8],
    ]).log()

    assert actual.shape == (1, 3)

    torch.testing.assert_close(
        actual,
        expected,
    )

def test_batched_token_logprobs():
    input_ids = torch.tensor([
        [0, 1, 2],
        [2, 0, 1],
    ])

    probs = torch.tensor([
        [
            [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7],
            [0.3, 0.3, 0.4],
        ],
        [
            [0.5, 0.25, 0.25],
            [0.1, 0.8, 0.1],
            [0.2, 0.2, 0.6],
        ],
    ])

    actual = token_logprobs(
        probs.log(),
        input_ids,
    )

    expected = torch.tensor([
        [0.6, 0.7],
        [0.5, 0.8],
    ]).log()

    assert actual.shape == (2, 2)

    torch.testing.assert_close(
        actual,
        expected,
    )

def test_response_nll_loss():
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

    response_mask = torch.tensor([
        [False, False, True, True],
    ])

    actual = response_nll_loss(
        probs.log(),
        input_ids,
        response_mask,
    )

    expected = -torch.tensor(
        [0.7, 0.8],
    ).log().mean()

    torch.testing.assert_close(
        actual,
        expected,
    )

def test_matches_cross_entropy():
    torch.manual_seed(42)

    logits = torch.randn(2, 4, 5)

    input_ids = torch.tensor([
        [0, 1, 2, 3],
        [1, 2, 3, 0],
    ])

    response_mask = torch.tensor([
        [False, False, True, True],
        [False, True, True, False],
    ])

    actual = response_nll_loss(
        logits,
        input_ids,
        response_mask,
    )

    labels = input_ids[:, 1:].clone()

    labels = labels.masked_fill(
        ~response_mask[:, 1:],
        -100,
    )

    expected = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 5),
        labels.reshape(-1),
        ignore_index=-100,
    )

    torch.testing.assert_close(
        actual,
        expected,
    )

def test_response_gradient_mask():
    logits = torch.zeros(
        1, 5, 3,
        requires_grad=True,
    )

    input_ids = torch.tensor([
        [0, 1, 2, 0, 0],
    ])

    response_mask = torch.tensor([
        [False, False, True, True, False],
    ])

    loss = response_nll_loss(
        logits,
        input_ids,
        response_mask,
    )

    loss.backward()

    expected = torch.tensor([
        [
            [0.0, 0.0, 0.0],
            [1 / 6, 1 / 6, -1 / 3],
            [-1 / 3, 1 / 6, 1 / 6],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
    ])

    torch.testing.assert_close(
        logits.grad,
        expected,
    )

def test_empty_mask():
    values = torch.tensor([1.0, 2.0, 3.0])
    mask = torch.tensor([False, False, False])

    with pytest.raises(ValueError):
        masked_mean(values, mask)