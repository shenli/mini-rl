import torch
from torch import nn


class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.weight = nn.Parameter(torch.tensor(0.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return x * self.weight + self.bias


def train_linear_model(
    x: torch.Tensor,
    target: torch.Tensor,
    lr: float = 0.1,
    steps: int = 100,
) -> tuple[LinearModel, list[float]]:
    model = LinearModel()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
    )

    loss_fn = nn.MSELoss()
    losses: list[float] = []

    for _ in range(steps):
        optimizer.zero_grad()

        prediction = model(x)
        loss = loss_fn(prediction, target)

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return model, losses