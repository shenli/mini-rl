import torch

from mini_rl.bandit import Bandit, train_bandit


def run(use_baseline: bool):
    torch.manual_seed(42)

    env = Bandit([1.0, 1.0, 1.0])
    # env = Bandit([0.0, 0.0, 1.0])


    policy, history = train_bandit(
        env,
        use_baseline=use_baseline,
    )

    with torch.no_grad():
        probs = torch.softmax(
            policy(),
            dim=-1,
        )

    print(f"use_baseline={use_baseline}")
    print("Final policy:", probs)

    print(
        "Last 20 steps average reward:",
        sum(history[-20:]) / 20,
    )


def main():
    run(use_baseline=False)
    run(use_baseline=True)


if __name__ == "__main__":
    main()