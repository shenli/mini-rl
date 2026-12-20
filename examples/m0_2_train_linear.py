import torch

from mini_rl.linear import train_linear_model


def main():
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    target = 2 * x + 1

    model, losses = train_linear_model(
        x=x,
        target=target,
    )

    for step in range(0, len(losses), 10):
        print(f"step={step}, loss={losses[step]:.6f}")

    print("weight =", model.weight.item())
    print("bias =", model.bias.item())

    # Evaluate on unseen data
    with torch.no_grad():
        result = model(torch.tensor(10.0))

    print("prediction for x=10:", result.item())


if __name__ == "__main__":
    main()