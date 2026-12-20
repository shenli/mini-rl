import argparse
import random

import torch

from mini_rl.advantages import group_relative_advantages
from mini_rl.llm import (
    load_policy,
    response_logprobs,
    rollout_group,
)
from mini_rl.losses import grpo_loss
from mini_rl.math_env import MathProblem


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=get_device())
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--update-epochs", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(42)
    rng = random.Random(42)

    device = args.device

    model, tokenizer = load_policy(device)

    parameters = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        parameters,
        lr=1e-4,
    )

    initial_parameters = [
        p.detach().clone()
        for p in parameters
    ]

    updates = 0

    for step in range(args.steps):

        # 1. Select a training problem.
        problem = MathProblem(
            a=rng.randint(10, 99),
            b=rng.randint(10, 99),
        )

        # 2. Rollout.
        batch = rollout_group(
            model,
            tokenizer,
            problem.prompt,
            group_size=args.group_size,
        )

        # 3. Compute rewards.
        rewards = torch.tensor(
            [
                problem.reward(response)
                for response in batch.responses
            ],
            dtype=torch.float32,
            device=device,
        )

        # 4. Compute advantages.
        advantages = group_relative_advantages(
            rewards
        )

        print(
            f"step={step:03d} "
            f"problem={problem.a}+{problem.b} "
            f"reward={rewards.mean().item():.2f}"
        )

        for response, reward in zip(
            batch.responses, rewards.tolist()
        ):
            print(f"  {response!r}: {reward}")

        # Verify rollout/trainer consistency.
        if step == 0:
            with torch.no_grad():
                initial_logprobs = response_logprobs(
                    model, batch
                )

            mask = batch.response_mask

            torch.testing.assert_close(
                initial_logprobs[mask],
                batch.old_logprobs[mask],
                atol=0.03,
                rtol=0.0,
            )

            print("  Logprob consistency: OK")

        # Skip groups without a learning signal.
        if torch.all(advantages == 0):
            print("  No learning signal, skip")
            continue

        # 5. Reuse this rollout for multiple updates.
        for epoch in range(args.update_epochs):

            new_logprobs = response_logprobs(
                model,
                batch,
            )

            loss = grpo_loss(
                new_logprobs=new_logprobs,
                old_logprobs=batch.old_logprobs,
                advantages=advantages,
                clip_eps=0.2,
                loss_mask=batch.response_mask,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            updates += 1

            print(
                f"  epoch={epoch} "
                f"loss={loss.item():.6f}"
            )

    changed = any(
        not torch.equal(p.detach(), initial)
        for p, initial in zip(
            parameters, initial_parameters
        )
    )

    print(f"Optimizer updates: {updates}")
    print(f"Parameters changed: {changed}")

    if changed:
        model.save_pretrained("checkpoints/m3-lora")
        tokenizer.save_pretrained("checkpoints/m3-lora")


if __name__ == "__main__":
    main()