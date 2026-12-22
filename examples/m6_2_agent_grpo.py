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
    normalize_group_rewards,
    plan_micro_batches,
)

from mini_rl.lookup_env import (
    KVStoreEnv,
    LookupSumTask,
    LookupSumVerifier,
)

from mini_rl.agent import ToolCall

from mini_rl.agent_concurrent import (
    collect_agent_group_concurrent,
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

class DelayedKVStoreEnv(KVStoreEnv):
    """KV environment with artificial tool latency.

    Used only for benchmarking concurrent agent rollouts.
    The delay simulates external tools such as network
    services, subprocesses, or remote sandboxes.

    Tool results and reward semantics remain unchanged.
    """

    def __init__(
        self,
        records,
        delay_s: float,
    ):
        super().__init__(records)

        self._delay_s = delay_s

    def execute(self, call: ToolCall) -> str:
        if self._delay_s > 0:
            time.sleep(self._delay_s)

        return super().execute(call)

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

    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help=(
            "Number of trajectories per training micro-batch. "
            "Defaults to the complete rollout group."
        ),
    )

    parser.add_argument(
        "--rollout-concurrency",
        type=int,
        default=1,
        help="Maximum concurrent agent episodes.",
    )

    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=4,
        help="Maximum generation requests per inference batch.",
    )

    parser.add_argument(
        "--batch-wait-ms",
        type=float,
        default=5.0,
        help="Time spent waiting for additional generation requests.",
    )

    parser.add_argument(
        "--tool-delay-ms",
        type=float,
        default=0.0,
        help="Artificial latency added to each tool execution.",
    )

    # Parse and validate parameters
    args = parser.parse_args()

    if (
        args.micro_batch_size is not None
        and args.micro_batch_size <= 0
    ):
        parser.error("--micro-batch-size must be positive")

    if args.rollout_concurrency <= 0:
        parser.error(
            "--rollout-concurrency must be positive"
        )

    if args.rollout_batch_size <= 0:
        parser.error(
            "--rollout-batch-size must be positive"
        )

    if args.batch_wait_ms < 0:
        parser.error(
            "--batch-wait-ms must be non-negative"
        )

    if args.tool_delay_ms < 0:
        parser.error(
            "--tool-delay-ms must be non-negative"
        )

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

        # Rollout 
        t0 = time.perf_counter()

        # Each episode obtains a fresh environment instance.
        def env_factory():
            return DelayedKVStoreEnv(
                task.records,
                delay_s=args.tool_delay_ms / 1000.0,
            )

        rollout_stats = None

        if args.rollout_concurrency == 1:

            # Original sequential rollout baseline.
            trajectories = collect_agent_group(
                task=task,
                backend=backend,
                env_factory=env_factory,
                verifier=verifier,
                group_size=args.group_size,
                max_turns=args.max_turns,
            )

        else:

            # Concurrent episodes with a shared GPU scheduler.
            trajectories, rollout_stats = (
                collect_agent_group_concurrent(
                    task=task,
                    backend=backend,
                    env_factory=env_factory,
                    verifier=verifier,
                    group_size=args.group_size,
                    max_turns=args.max_turns,
                    max_concurrent_episodes=(
                        args.rollout_concurrency
                    ),
                    max_batch_size=args.rollout_batch_size,
                    batch_wait_ms=args.batch_wait_ms,
                )
            )

        rollout_time = time.perf_counter() - t0

        rollout_action_tokens = sum(
            sum(item.action_mask)
            for item in trajectories
        )

        print(
            f"  rollout_time={rollout_time:.3f}s "
            f"rollout_throughput="
            f"{rollout_action_tokens / max(rollout_time, 1e-8):.2f} tok/s"
        )

        if rollout_stats is not None:
            print(
                f"  generation_requests="
                f"{rollout_stats.requests} "
                f"generation_batches="
                f"{rollout_stats.batch_calls} "
                f"avg_batch_size="
                f"{rollout_stats.average_batch_size:.2f} "
                f"peak_batch_size="
                f"{rollout_stats.peak_batch_size}"
            )

            print(
                f"  avg_queue_wait="
                f"{rollout_stats.average_queue_wait * 1000:.2f}ms "
                f"inference_time="
                f"{rollout_stats.generation_time:.3f}s"
            )

        # Compute rewards and advantages using the complete group.
        # Keep these small tensors on CPU until they are needed
        # by an individual micro-batch.
        rewards = torch.tensor(
            [item.trajectory.reward for item in trajectories],
            dtype=torch.float32,
        )

        advantages = normalize_group_rewards(rewards)


        group_size = len(trajectories)

        micro_batch_size = (
            args.micro_batch_size
            if args.micro_batch_size is not None
            else group_size
        )

        plans = plan_micro_batches(
            group_size=group_size,
            micro_batch_size=micro_batch_size,
        )

        print(
            f"  group_size={group_size} "
            f"micro_batch_size={micro_batch_size} "
            f"micro_batches={len(plans)}"
        )

        # Total number of real input tokens, including:
        # - initial prompts
        # - assistant actions
        # - tool observations
        # - chat template tokens
        valid_tokens = sum(
            len(item.input_ids)
            for item in trajectories
        )

        # Only model-generated action tokens participate
        # directly in the GRPO loss.
        action_tokens = sum(
            sum(item.action_mask)
            for item in trajectories
        )

        # Compute the actual number of token slots processed
        # after dynamically padding each micro-batch.
        padded_tokens = 0

        for plan in plans:
            items = trajectories[plan.indices]

            max_seq_len = max(
                len(item.input_ids)
                for item in items
            )

            padded_tokens += len(items) * max_seq_len

        padding_tokens = padded_tokens - valid_tokens

        padding_rate = (
            padding_tokens / padded_tokens
            if padded_tokens > 0
            else 0.0
        )

        print(
            f"  valid_tokens={valid_tokens} "
            f"action_tokens={action_tokens} "
            f"padded_tokens={padded_tokens} "
            f"padding_rate={padding_rate:.2%}"
        )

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


        # Phase 3: replay the same trajectories
        # through teacher forcing.
        
        torch_device = torch.device(args.device)
        is_cuda = torch_device.type == "cuda"

        # Clear gradients remaining from the previous group.
        optimizer.zero_grad(set_to_none=True)

        if is_cuda:
            # CUDA execution is asynchronous.
            # Synchronize before starting the training timer.
            torch.cuda.synchronize(torch_device)

            # Reset peak statistics after rollout, so we measure
            # the peak memory usage of this training phase.
            torch.cuda.reset_peak_memory_stats(torch_device)

        train_start = time.perf_counter()

        for epoch in range(args.update_epochs):

            # Each optimization epoch starts with empty gradients.
            optimizer.zero_grad(set_to_none=True)

            epoch_loss = torch.zeros(
                (),
                dtype=torch.float32,
                device=torch_device,
            )

            epoch_ratios = []

            for plan in plans:

                # Select the trajectories belonging to this
                # micro-batch.
                items = trajectories[plan.indices]

                # Collate only the current micro-batch.
                #
                # This is important for memory usage:
                # do not collate and transfer the complete group
                # to GPU in advance.
                batch = collate_agent_group(
                    items,
                    pad_token_id=pad_token_id,
                ).to(args.device)

                # Teacher forcing:
                # all action tokens are already known from rollout.
                #
                # The model computes logits for the existing
                # trajectory without sampling new tokens.
                outputs = model(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    use_cache=False,
                )

                # Use advantages computed from the original
                # complete group, not from this micro-batch.
                micro_loss, ratios = agent_grpo_loss(
                    outputs.logits,
                    batch,
                    advantages=advantages[plan.indices],
                )

                # Scale the micro-batch loss according to the
                # number of trajectories it contains.
                #
                # Example:
                #   group_size = 5
                #   micro_batch sizes = [2, 2, 1]
                #   loss weights = [0.4, 0.4, 0.2]
                loss = micro_loss * plan.loss_weight

                # Backward accumulates gradients into the trainable
                # parameters' .grad fields.
                #
                # Model weights are NOT updated here.
                loss.backward()

                # Keep only small detached tensors for metrics.
                # Do not retain the computation graph.
                epoch_loss += loss.detach()

                epoch_ratios.append(
                    ratios.detach().reshape(-1)
                )

                # Release references to large intermediate tensors.
                #
                # Backward has finished for this micro-batch,
                # and gradients remain stored in parameter.grad.
                del outputs, micro_loss, loss, ratios, batch

            # Gradient clipping must happen AFTER accumulating
            # gradients from all micro-batches.
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            # Exactly one optimizer step per epoch.
            #
            # All micro-batches have been evaluated using the
            # same policy weights before this update.
            optimizer.step()
            optimizer_steps += 1

            # Combine importance ratios from all micro-batches.
            all_ratios = torch.cat(epoch_ratios)

            print(
                f"  epoch={epoch} "
                f"loss={epoch_loss.item():.6f} "
                f"ratio_min={all_ratios.min().item():.4f} "
                f"ratio_max={all_ratios.max().item():.4f} "
                f"ratio_mean={all_ratios.mean().item():.4f}"
            )

        # Release gradients before starting the next rollout.
        optimizer.zero_grad(set_to_none=True)

        if is_cuda:
            torch.cuda.synchronize(torch_device)

        train_time = time.perf_counter() - train_start

        # Every optimization epoch processes the same rollout data.
        processed_tokens = valid_tokens * args.update_epochs

        processed_action_tokens = (
            action_tokens * args.update_epochs
        )

        print(
            f"  train_time={train_time:.3f}s "
            f"train_throughput="
            f"{processed_tokens / max(train_time, 1e-8):.2f} tok/s "
            f"action_throughput="
            f"{processed_action_tokens / max(train_time, 1e-8):.2f} tok/s"
        )

        if is_cuda:
            mib = 1024 ** 2

            peak_allocated = (
                torch.cuda.max_memory_allocated(torch_device) / mib
            )

            peak_reserved = (
                torch.cuda.max_memory_reserved(torch_device) / mib
            )

            print(
                f"  peak_allocated={peak_allocated:.1f} MiB "
                f"peak_reserved={peak_reserved:.1f} MiB"
            )

    print("\n=== Summary ===")
    print(f"Optimizer steps: {optimizer_steps}")
    print(f"Skipped groups: {skipped_groups}")


if __name__ == "__main__":
    main()