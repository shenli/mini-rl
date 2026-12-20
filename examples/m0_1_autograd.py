import torch


def main():
    x = torch.tensor(2.0)
    w = torch.tensor(3.0, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)
    target = torch.tensor(10.0)

    # Forward
    z = w * x
    y = z + b
    loss = (y - target) ** 2

    print("Forward:")
    print("z =", z)
    print("y =", y)
    print("loss =", loss)

    # Backward
    loss.backward()

    print("\nBackward:")
    print("w.grad =", w.grad)
    print("b.grad =", b.grad)
    print("---------\n")


def test_gradient_paths():
    x = torch.tensor(3.0, requires_grad=True)

    y = x ** 2 + x

    y.backward()

    print("x.grad =", x.grad)

if __name__ == "__main__":
    main()
    test_gradient_paths()