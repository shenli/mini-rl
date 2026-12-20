from types import SimpleNamespace

import torch

from mini_rl.llm import (
    RolloutBatch,
    build_response_mask,
    response_logprobs,
)
from mini_rl.math_env import MathProblem


def test_math_reward():
    problem = MathProblem(27, 38)

    assert problem.reward("65") == 1.0
    assert problem.reward(" 65\n") == 1.0
    assert problem.reward("64") == 0.0
    assert problem.reward("The answer is 65.") == 0.0


def test_response_mask():
    response_ids = torch.tensor([
        [10, 2, 2, 2],
        [10, 11, 12, 2],
        [10, 11, 12, 13],
        [10, 3, 2, 2],
    ])

    mask = build_response_mask(
        response_ids,
        eos_token_ids=[2, 3],
    )

    expected = torch.tensor([
        [True, True, False, False],
        [True, True, True, True],
        [True, True, True, True],
        [True, True, False, False],
    ])

    assert torch.equal(mask, expected)


def test_response_logprobs():
    input_ids = torch.tensor([
        [0, 1, 2, 0]
    ])

    probabilities = torch.tensor([
        [
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
            [0.6, 0.2, 0.2],
            [0.3, 0.3, 0.4],
        ]
    ])

    logits = probabilities.log()

    def fake_model(**kwargs):
        return SimpleNamespace(logits=logits)

    batch = RolloutBatch(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        response_mask=torch.tensor([
            [True, True]
        ]),
        old_logprobs=torch.zeros(1, 2),
        prompt_len=2,
        responses=[""],
    )

    logprobs = response_logprobs(
        fake_model,
        batch,
    )

    expected = torch.tensor([
        [0.7, 0.6]
    ]).log()

    torch.testing.assert_close(
        logprobs,
        expected,
    )