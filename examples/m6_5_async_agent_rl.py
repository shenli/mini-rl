import argparse
import random
import time

import torch

from mini_rl.agent_llm import HuggingFaceBackend

from mini_rl.agent_training import (
    agent_grpo_loss,
    collate_agent_group,
    normalize_group_rewards,
    plan_micro_batches,
)

from mini_rl.agent_async import (
    FullyAsyncAgentRuntime,
    VersionedAgentGroup,
    TaskSourceExhausted,
    capture_adapter,
    apply_adapter,
)

from mini_rl.lookup_env import LookupSumVerifier

# Reuse the existing example's model loader,
# task generator and delayed environment.
from m6_2_agent_grpo import (
    load_model,
    make_task,
    DelayedKVStoreEnv,
)


def train_groups(
    model,
    optimizer,
    groups: list[VersionedAgentGroup],
    *,
    device: str,
    pad_token_id: int,
    micro_batch_size: int,
    update_epochs: int,
) -> list[float]:
    """Train on multiple completed GRPO groups.

    Advantages are normalized independently for each group.

    Groups with identical rewards are excluded from training.
    The training objective is the mean loss over informative
    groups, with equal trajectory weights inside each group.

    Every optimization epoch performs exactly one optimizer
    step after accumulating gradients from all micro-batches.
    """
    informative_groups = []

    for group in groups:

        if not group.has_learning_signal:
            continue

        rewards = torch.tensor(
            group.rewards,
            dtype=torch.float32,
        )

        advantages = normalize_group_rewards(rewards)

        informative_groups.append(
            (group, advantages)
        )

    if not informative_groups:
        return []

    num_groups = len(informative_groups)

    losses = []

    for _epoch in range(update_epochs):

        optimizer.zero_grad(set_to_none=True)

        epoch_loss = torch.zeros(
            (),
            device=device,
            dtype=torch.float32,
        )

        for group, advantages in informative_groups:

            trajectories = group.trajectories

            plans = plan_micro_batches(
                group_size=len(trajectories),
                micro_batch_size=micro_batch_size,
            )

            for plan in plans:

                batch = collate_agent_group(
                    trajectories[plan.indices],
                    pad_token_id=pad_token_id,
                ).to(device)

                outputs = model(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    use_cache=False,
                )

                micro_loss, ratios = agent_grpo_loss(
                    outputs.logits,
                    batch,
                    advantages=advantages[plan.indices],
                )

                # First preserve the original group's
                # trajectory-mean objective.
                #
                # Then average across informative groups.
                loss = (
                    micro_loss
                    * plan.loss_weight
                    / num_groups
                )

                loss.backward()

                epoch_loss += loss.detach()

                del (
                    outputs,
                    micro_loss,
                    ratios,
                    loss,
                    batch,
                )

        # Clip the accumulated gradient only after all
        # groups and micro-batches have been processed.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        losses.append(epoch_loss.item())

    optimizer.zero_grad(set_to_none=True)

    return losses


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
    )

    parser.add_argument(
        "--train-device",
        default="cpu",
    )

    parser.add_argument(
        "--rollout-device",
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
        "--groups-per-step",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--max-active-groups",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--buffer-capacity",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--max-policy-lag",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--batch-wait-ms",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--update-epochs",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--max-turns",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=96,
    )

    parser.add_argument(
        "--max-value",
        type=int,
        default=9,
    )

    parser.add_argument(
        "--tool-delay-ms",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--dynamic-filter",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument(
        "--max-source-groups",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--batch-timeout-s",
        type=float,
        default=120.0,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--staleness-aware",
        action="store_true",
        help="Enable version-aware group admission control",
    )

    parser.add_argument(
        "--cancel-stale",
        action="store_true",
        help="Cooperatively cancel stale active rollout groups",
    )

    args = parser.parse_args()

    if args.group_size < 2:
        parser.error(
            "GRPO requires group-size >= 2"
        )

    if not (
        0 < args.groups_per_step
        <= args.buffer_capacity
    ):
        parser.error(
            "groups-per-step must be positive and "
            "must not exceed buffer-capacity"
        )

    if min(
        args.steps,
        args.micro_batch_size,
        args.update_epochs,
        args.max_source_groups,
        args.max_value,
        args.max_new_tokens,
    ) <= 0:
        parser.error("Training limits must be positive")

    if (
        args.batch_timeout_s <= 0
        or args.tool_delay_ms < 0
    ):
        parser.error("Invalid timeout or tool delay")

        torch.manual_seed(42)

    task_rng = random.Random(42)

    # Training and inference must own independent model
    # instances, even when placed on the same physical GPU.
    print("Loading trainer model")

    trainer_model, train_tokenizer = load_model(
        args.model,
        args.train_device,
    )

    print("Loading rollout model")

    rollout_model, rollout_tokenizer = load_model(
        args.model,
        args.rollout_device,
    )

    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in trainer_model.parameters()
            if parameter.requires_grad
        ],
        lr=args.lr,
    )

    rollout_backend = HuggingFaceBackend(
        model=rollout_model,
        tokenizer=rollout_tokenizer,
        device=args.rollout_device,
        max_new_tokens=args.max_new_tokens,
    )

    pad_token_id = train_tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = rollout_backend.end_token_id

    # The initial adapter weights must be identical.
    initial_snapshot = capture_adapter(
        trainer_model,
        version=0,
    )

    apply_adapter(
        rollout_model,
        initial_snapshot,
    )

    del initial_snapshot

    verifier = LookupSumVerifier()

    # Only the producer coordinator advances this iterator.
    # Task generation therefore does not require a lock.
    tasks = (
        make_task(task_rng, args.max_value)
        for _ in range(args.max_source_groups)
    )

    def env_factory(task):
        """Create independent environment state per episode."""
        return DelayedKVStoreEnv(
            task.records,
            delay_s=args.tool_delay_ms / 1000.0,
        )

    
    trainer_version = 0
    optimizer_steps = 0
    skipped_updates = 0
    consumed_tokens = 0

    total_start = time.perf_counter()

    runtime = FullyAsyncAgentRuntime(
        backend=rollout_backend,
        task_source=tasks,
        env_factory=env_factory,
        verifier=verifier,
        apply_weights=lambda snapshot: apply_adapter(
            rollout_model,
            snapshot,
        ),
        group_size=args.group_size,
        max_turns=args.max_turns,
        max_active_groups=args.max_active_groups,
        buffer_capacity=args.buffer_capacity,
        max_policy_lag=args.max_policy_lag,
        max_batch_size=args.rollout_batch_size,
        batch_wait_ms=args.batch_wait_ms,
        dynamic_filter=args.dynamic_filter,
        initial_version=0,
        
        admission_groups_per_step=(
            args.groups_per_step
            if args.staleness_aware
            else None
        ),

        cancel_stale=args.cancel_stale,
    )

    with runtime:

        for step in range(args.steps):

            # -------------------------------
            # Phase 1: consume rollout groups.
            # -------------------------------
            wait_start = time.perf_counter()

            try:
                groups = runtime.take_batch(
                    groups_per_step=args.groups_per_step,
                    timeout_s=args.batch_timeout_s,
                )

            except (
                TaskSourceExhausted,
                TimeoutError,
            ) as exc:
                print(f"Stopping training: {exc}")
                break

            wait_time = (
                time.perf_counter() - wait_start
            )

            rollout_versions = sorted({
                group.policy_version
                for group in groups
            })

            policy_lags = [
                trainer_version - group.policy_version
                for group in groups
            ]

            rewards = [
                reward
                for group in groups
                for reward in group.rewards
            ]

            tokens = sum(
                group.action_tokens
                for group in groups
            )

            consumed_tokens += tokens

            version_before = trainer_version

            # -------------------------------
            # Phase 2: update the trainer.
            # -------------------------------
            train_start = time.perf_counter()

            losses = train_groups(
                trainer_model,
                optimizer,
                groups,
                device=args.train_device,
                pad_token_id=pad_token_id,
                micro_batch_size=args.micro_batch_size,
                update_epochs=args.update_epochs,
            )

            train_time = (
                time.perf_counter() - train_start
            )

            # -------------------------------
            # Phase 3: publish new weights.
            # -------------------------------
            publish_time = 0.0

            if losses:

                optimizer_steps += len(losses)
                trainer_version += 1

                publish_start = time.perf_counter()

                snapshot = capture_adapter(
                    trainer_model,
                    trainer_version,
                )

                # Non-blocking publication with respect
                # to rollout-side weight installation.
                runtime.publish_weights(snapshot)

                del snapshot

                publish_time = (
                    time.perf_counter() - publish_start
                )

            else:
                skipped_updates += 1
                # No optimizer update occurred.
                # Return the training batch's admission credits.
                runtime.finish_batch_without_update()

            # -------------------------------
            # Phase 4: runtime metrics.
            # -------------------------------
            stats = runtime.stats()

            print(
                f"\n=== Step {step} ==="
            )

            print(
                f"  rollout_versions={rollout_versions} "
                f"trainer_version="
                f"{version_before}->{trainer_version} "
                f"max_lag={max(policy_lags)}"
            )

            print(
                f"  train_reward="
                f"{sum(rewards) / len(rewards):.3f} "
                f"action_tokens={tokens}"
            )

            print(
                f"  wait={wait_time:.3f}s "
                f"train={train_time:.3f}s "
                f"publish={publish_time:.3f}s"
            )

            print(
                f"  rollout_version="
                f"{stats.rollout_version} "
                f"ready={stats.ready_groups} "
                f"in_flight={stats.in_flight_groups} "
                f"reserved={stats.reserved_slots}"
            )

            print(
                f"  generated={stats.generated_groups} "
                f"consumed={stats.consumed_groups} "
                f"filtered={stats.filtered_groups} "
                f"stale={stats.stale_dropped}"
            )

            print(
                f"  weight_syncs={stats.weight_syncs} "
                f"losses={losses}"
            )

            print(
                f"  admitted={stats.admitted_groups} "
                f"cancelled={stats.cancelled_groups} "
                f"training_groups={stats.training_groups} "
                f"outstanding={stats.outstanding_groups}"
            )
    
    total_time = (
        time.perf_counter() - total_start
    )

    stats = runtime.stats()
    inference_stats = runtime.inference_stats()

    print("\n=== Async Agent RL Summary ===")

    print(f"Total time: {total_time:.3f}s")
    print(f"Optimizer steps: {optimizer_steps}")
    print(f"Skipped updates: {skipped_updates}")

    print(
        f"Effective throughput: "
        f"{consumed_tokens / max(total_time, 1e-8):.2f} tok/s"
    )

    print(
        f"Generated groups: {stats.generated_groups}"
    )

    print(
        f"Consumed groups: {stats.consumed_groups}"
    )

    print(
        f"Filtered groups: {stats.filtered_groups}"
    )

    print(
        f"Stale groups: {stats.stale_dropped}"
    )

    print(
        f"Shutdown dropped: {stats.shutdown_dropped}"
    )

    print(
        f"Weight syncs: {stats.weight_syncs}"
    )

    print(
        f"Weight sync time: "
        f"{stats.weight_sync_time:.3f}s"
    )

    print(
        f"Max consumed policy lag: "
        f"{stats.max_consumed_policy_lag}"
    )

    print(
        f"Backpressure waits: "
        f"{stats.backpressure_waits}"
    )

    print(
        f"Peak reserved slots: "
        f"{stats.peak_reserved_slots}/"
        f"{args.buffer_capacity}"
    )
    
    print(f"Admitted groups: {stats.admitted_groups}")

    print(f"Cancelled groups: {stats.cancelled_groups}")

    print(
        f"Rollout data utilization: "
        f"{stats.data_utilization:.2%}"
    )

    if inference_stats is not None:

        print(
            f"Generation requests: "
            f"{inference_stats.requests}"
        )

        print(
            f"Generation batches: "
            f"{inference_stats.batch_calls}"
        )

        print(
            f"Average inference batch size: "
            f"{inference_stats.average_batch_size:.2f}"
        )

        print(
            f"Inference time: "
            f"{inference_stats.generation_time:.3f}s"
        )

        print(
            f"Average queue wait: "
            f"{inference_stats.average_queue_wait * 1000:.2f}ms"
        )

        print(
            f"Cancelled generation requests: "
            f"{inference_stats.cancelled_requests}"
        )

    # Resource accounting after a normal graceful shutdown.
    assert stats.reserved_slots == 0

    assert stats.generated_groups == (
        stats.consumed_groups
        + stats.filtered_groups
        + stats.stale_dropped
        + stats.shutdown_dropped
    )

    assert stats.admitted_groups == (
        stats.generated_groups
        + stats.cancelled_groups
    )

    assert stats.generated_groups == (
        stats.consumed_groups
        + stats.filtered_groups
        + stats.stale_dropped
        + stats.shutdown_dropped
    )


if __name__ == "__main__":
    main()