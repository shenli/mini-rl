import argparse
import random
import time

import torch

from peft import (
    LoraConfig,
    get_peft_model,
)

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from mini_rl.agent_llm import (
    HuggingFaceBackend,
    collect_agent_group,
)

from mini_rl.agent_training import (
    agent_grpo_loss,
    collate_agent_group,
)

from mini_rl.lookup_env import (
    KVStoreEnv,
    LookupSumTask,
    LookupSumVerifier,
)


def load_model(model_name: str, device: str):
    """Load an instruction-following model with LoRA."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    # Use FP32 for the initial CPU/MPS experiment,
    # BF16 on supported CUDA GPUs.
    dtype = torch.float32

    if (
        device.startswith("cuda")
        and torch.cuda.is_bf16_supported()
    ):
        dtype = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
    ).to(device)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=[
            "q_proj",
            "v_proj",
        ],
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(
        model,
        lora_config,
    )

    model.print_trainable_parameters()

    # Evaluation mode disables training-specific
    # stochastic behavior such as dropout.
    #
    # It does NOT disable autograd.
    model.eval()

    return model, tokenizer


def make_task(
    rng: random.Random,
    max_value: int,
) -> LookupSumTask:
    """Generate a task with hidden environment values."""
    return LookupSumTask(
        keys=("apple", "banana"),
        records=(
            ("apple", rng.randint(1, max_value)),
            ("banana", rng.randint(1, max_value)),
            ("orange", rng.randint(1, max_value)),
        ),
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--max-turns",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--max-value",
        type=int,
        default=9,
    )

    parser.add_argument(
        "--update-epochs",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    rng = random.Random(42)

    model, tokenizer = load_model(
        args.model,
        args.device,
    )

    backend = HuggingFaceBackend(
        model=model,
        tokenizer=tokenizer,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    )

    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=args.lr,
    )

    verifier = LookupSumVerifier()

    pad_token_id = tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = backend.end_token_id

    optimizer_steps = 0
    skipped_groups = 0

    for step in range(args.steps):
        task = make_task(
            rng,
            args.max_value,
        )

        t0 = time.perf_counter()

        # Phase 1: collect complete agent trajectories.
        trajectories = collect_agent_group(
            task=task,
            backend=backend,
            env_factory=lambda: KVStoreEnv(
                task.records
            ),
            verifier=verifier,
            group_size=args.group_size,
            max_turns=args.max_turns,
        )

        rollout_time = time.perf_counter() - t0

        rewards = [
            item.trajectory.reward
            for item in trajectories
        ]

        turns = [
            len(item.trajectory.turns)
            for item in trajectories
        ]

        print(f"\n=== Step {step} ===")
        print(f"Rewards: {rewards}")
        print(f"Turns: {turns}")
        print(f"Rollout: {rollout_time:.3f}s")

        # Print the first complete trajectory.
        example = trajectories[0].trajectory

        for turn in example.turns:
            print(f"  Action: {turn.raw_output}")
            print(
                f"  Observation: {turn.observation}"
            )

        # Dynamic filtering at the group level.
        if all(
            reward == rewards[0]
            for reward in rewards
        ):
            skipped_groups += 1

            print(
                "No learning signal, skip update"
            )

            continue

        # Phase 2: construct a padded training batch.
        batch = collate_agent_group(
            trajectories,
            pad_token_id=pad_token_id,
        ).to(args.device)

        print(
            "Action tokens:",
            batch.action_mask.sum().item(),
        )

        # Phase 3: replay the same trajectories
        # through teacher forcing.
        for epoch in range(args.update_epochs):
            optimizer.zero_grad(
                set_to_none=True
            )

            # eval() does not disable gradient recording.
            # Keep model behavior consistent with rollout.
            output = model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                use_cache=False,
            )

            loss, ratios = agent_grpo_loss(
                output.logits,
                batch,
            )

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite training loss"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            optimizer_steps += 1

            print(
                f"  epoch={epoch} "
                f"loss={loss.item():.6f} "
                f"ratio_min={ratios.min().item():.4f} "
                f"ratio_max={ratios.max().item():.4f} "
                f"ratio_mean={ratios.mean().item():.4f}"
            )

    print("\n=== Summary ===")
    print(f"Optimizer steps: {optimizer_steps}")
    print(f"Skipped groups: {skipped_groups}")


if __name__ == "__main__":
    main()