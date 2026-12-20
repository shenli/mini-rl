import torch

def main():
    x = torch.tensor(2.0)
    target = torch.tensor(10.0)

    w = torch.tensor(3.0, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)

    optimizer = torch.optim.SGD([w, b], lr=0.05)
    
    for step in range(10):
        optimizer.zero_grad()

        y = w * x + b
        loss = (y - target) ** 2

        loss.backward()
        optimizer.step()

        print(
            f"step={step}, "
            f"loss={loss.item():.6f}, "
            f"w={w.item():.4f}, "
            f"b={b.item():.4f}"
        )


if __name__ == "__main__":
    main()