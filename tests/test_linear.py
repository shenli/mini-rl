import torch

from mini_rl.linear import LinearModel, train_linear_model


def test_model_parameters():
    model = LinearModel()

    params = dict(model.named_parameters())

    assert set(params) == {"weight", "bias"}
    assert params["weight"].requires_grad
    assert params["bias"].requires_grad


def test_training_convergence():
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    target = 2 * x + 1

    model, losses = train_linear_model(x, target)

    assert losses[-1] < losses[0]

    torch.testing.assert_close(
        model.weight.detach(),
        torch.tensor(2.0),
    )

    torch.testing.assert_close(
        model.bias.detach(),
        torch.tensor(1.0),
    )


def test_unseen_input():
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    target = 2 * x + 1

    model, _ = train_linear_model(x, target)

    with torch.no_grad():
        prediction = model(torch.tensor(10.0))

    torch.testing.assert_close(
        prediction,
        torch.tensor(21.0),
    )