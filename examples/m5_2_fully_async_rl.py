import argparse
import random
import time
from contextlib import ExitStack

from mini_rl.fully_async import AsyncRolloutRuntime
from mini_rl.ipc import ProcessClient
from mini_rl.math_env import MathProblem
from mini_rl.pool import RolloutPool
from mini_rl.services import (
    make_rollout_service,
    make_trainer_service,
)


def problem_stream(
    seed: int,
    limit: int,
    min_addend: int = 0,
    max_addend: int = 9,
):
    """Generate arithmetic problems with configurable difficulty.

    The addend range controls the approximate task difficulty.

    A fixed random seed makes prompt generation reproducible,
    although asynchronous worker scheduling may still affect
    rollout and training order.
    """
    rng = random.Random(seed)

    for _ in range(limit):
        yield MathProblem(
            a=rng.randint(min_addend, max_addend),
            b=rng.randint(min_addend, max_addend),
        )

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rollout-devices",
        nargs="+",
        default=["cpu"],
    )
    parser.add_argument(
        "--train-device",
        default="cpu",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--groups-per-step",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--buffer-capacity",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--max-policy-lag",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--max-prompts",
        type=int,
        default=5000,
    )
    parser.add_argument(
        "--update-epochs",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--batch-timeout",
        type=float,
        default=120.0,
    )
    parser.add_argument(
        "--dynamic-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--min-addend",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--max-addend",
        type=int,
        default=9,
    )


    args = parser.parse_args()

    if not 1 <= args.groups_per_step <= args.buffer_capacity:
        parser.error(
            "groups-per-step must be between 1 "
            "and buffer-capacity"
        )

    if args.steps < 1 or args.max_prompts < 1:
        parser.error("steps and max-prompts must be positive")

    if args.group_size < 2 or args.max_policy_lag < 0:
        parser.error("Invalid group-size or max-policy-lag")

    if not 0 <= args.min_addend <= args.max_addend:
        parser.error("Invalid addend range")

    optimizer_steps = 0
    max_lag = 0

    with ExitStack() as stack:
        trainer = stack.enter_context(
            ProcessClient(
                make_trainer_service,
                factory_args=(
                    args.train_device,
                    args.update_epochs,
                    42,
                    args.max_policy_lag,
                ),
            )
        )

        workers = []

        for i, device in enumerate(args.rollout_devices):
            worker = stack.enter_context(
                ProcessClient(
                    make_rollout_service,
                    factory_args=(device, 42 + i),
                )
            )

            workers.append(worker)

            print(
                f"Rollout worker {i}: "
                f"pid={worker.call('pid')}, "
                f"device={device}"
            )

        pool = RolloutPool(workers)

        runtime = stack.enter_context(
            AsyncRolloutRuntime(
                pool=pool,
                problems=problem_stream(
                    seed=42,
                    limit=args.max_prompts,
                    min_addend=args.min_addend,
                    max_addend=args.max_addend,
                ),
                group_size=args.group_size,
                capacity=args.buffer_capacity,
                max_policy_lag=args.max_policy_lag,
                dynamic_filter=args.dynamic_filter,
            )
        )

        snapshot = trainer.call("snapshot")
        trainer_version = snapshot.version

        runtime.start(snapshot)

        start_time = time.perf_counter()

        for step in range(args.steps):
            # Phase 1: consume any available valid groups.
            t0 = time.perf_counter()

            groups = runtime.take_batch(
                num_groups=args.groups_per_step,
                trainer_version=trainer_version,
                timeout=args.batch_timeout,
            )

            wait_time = time.perf_counter() - t0

            versions = [
                group.policy_version
                for group in groups
            ]

            lags = [
                trainer_version - version
                for version in versions
            ]

            max_lag = max(max_lag, max(lags))

            rewards = [
                reward
                for group in groups
                for reward in group.rewards
            ]

            mean_reward = sum(rewards) / len(rewards)

            # Phase 2: train while rollout producers
            # continue generating additional groups.
            old_version = trainer_version

            t0 = time.perf_counter()

            result = trainer.call(
                "update_groups",
                [group.rollout for group in groups],
                [group.rewards for group in groups],
            )

            train_time = time.perf_counter() - t0

            optimizer_steps += len(result.losses)

            # Phase 3: publish updated weights.
            sync_time = 0.0

            if result.policy_version != old_version:
                t0 = time.perf_counter()

                snapshot = trainer.call("snapshot")

                if snapshot.version != result.policy_version:
                    raise RuntimeError(
                        "Unexpected snapshot version"
                    )

                runtime.sync_weights(snapshot)

                trainer_version = snapshot.version

                sync_time = time.perf_counter() - t0

            stats = runtime.stats()

            print(
                f"step={step} "
                f"rollout_versions={sorted(set(versions))} "
                f"trainer_version="
                f"{old_version}->{trainer_version} "
                f"max_lag={max(lags)}"
            )

            print(
                f"  train_reward={mean_reward:.3f} "
                f"wait={wait_time:.3f}s "
                f"train={train_time:.3f}s "
                f"sync={sync_time:.3f}s"
            )

            print(
                f"  buffered={stats.buffered} "
                f"in_flight={stats.in_flight} "
                f"generated={stats.generated} "
                f"filtered={stats.filtered} "
                f"stale_dropped={stats.stale_dropped}"
            )

            print(f"  losses={result.losses}")

        # Stop producers before closing worker processes.
        runtime.close()

        elapsed = time.perf_counter() - start_time
        stats = runtime.stats()

        filter_rate = (
            stats.filtered / max(stats.generated, 1)
        )

        raw_reward = (
            stats.reward_sum / max(stats.trajectories, 1)
        )

        print("\n=== Summary ===")

        print(f"Total time: {elapsed:.3f}s")
        print(f"Generated groups: {stats.generated}")
        print(f"Consumed groups: {stats.consumed}")
        print(f"Filtered groups: {stats.filtered}")
        print(f"Filter rate: {filter_rate:.2%}")
        print(f"Stale groups: {stats.stale_dropped}")
        print(f"Shutdown dropped: {stats.shutdown_dropped}")
        print(f"Raw rollout reward: {raw_reward:.3f}")

        print(
            f"Generated throughput: "
            f"{stats.generated_tokens / elapsed:.2f} tok/s"
        )

        print(
            f"Effective training throughput: "
            f"{stats.consumed_tokens / elapsed:.2f} tok/s"
        )

        print(f"Optimizer steps: {optimizer_steps}")
        print(f"Max policy lag: {max_lag}")

        print(
            f"Backpressure waits: "
            f"{stats.backpressure_waits}"
        )

        print(
            f"Peak reserved slots: "
            f"{stats.peak_reserved}/{args.buffer_capacity}"
        )


if __name__ == "__main__":
    main()