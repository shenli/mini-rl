import torch

from mini_rl.bandit import Bandit, train_bandit

def main():
    torch.manual_seed(42)

    env = Bandit([0.0, 0.0, 1.0])

    policy, rewards = train_bandit(env)

    for step in range(0, len(rewards), 20):
        print(
            f"step={step:3d}, "
            f"reward={rewards[step]:.4f}"
        )

    with torch.no_grad():
        probs = torch.softmax(
            policy(),
            dim=-1,
        )

    print("Final logits:", policy.logits.detach())
    print("Final policy:", probs)


if __name__ == "__main__":
    main()