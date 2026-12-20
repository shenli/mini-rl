import torch


def test_linear_model_gradients():
    x = torch.tensor(2.0)
    w = torch.tensor(3.0, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)

    y = w * x + b
    loss = (y - 10.0) ** 2

    loss.backward()

    torch.testing.assert_close(
        w.grad, torch.tensor(-12.0)
    )

    torch.testing.assert_close(
        b.grad, torch.tensor(-6.0)
    )

    assert x.grad is None


def test_gradient_paths():
    x = torch.tensor(3.0, requires_grad=True)

    y = x ** 2 + x
    y.backward()

    torch.testing.assert_close(
        x.grad, torch.tensor(7.0)
    )


def test_gradient_accumulation():
    x = torch.tensor(3.0, requires_grad=True)

    (x ** 2).backward()
    (x ** 2).backward()

    torch.testing.assert_close(
        x.grad, torch.tensor(12.0)
    )

    x.grad = None

    (x ** 2).backward()

    torch.testing.assert_close(
        x.grad, torch.tensor(6.0)
    )