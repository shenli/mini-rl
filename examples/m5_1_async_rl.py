import argparse
import random
import time

from contextlib import ExitStack

import torch

from mini_rl.async_pipeline import (
    StepStats,
    run_pipeline,
)
from mini_rl.ipc import ProcessClient
from mini_rl.math_env import MathProblem
from mini_rl.pool import RolloutPool
from mini_rl.services import (
    make_rollout_service,
    make_trainer_service,
)


def get_device() -> str:
    """Select an available local compute device."""
    if torch.cuda.is_available():
        return "cuda:0"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def print_step(stats: StepStats):
    """Report timing and policy staleness for one step."""
    print(
        f"\nstep={stats.step} "
        f"rollout_version={stats.rollout_version} "
        f"trainer_version="
        f"{stats.trainer_version_before}"
        f"->{stats.trainer_version_after} "
        f"lag={stats.policy_lag}"
    )

    print(
        f"  reward={stats.mean_reward:.3f} "
        f"tokens={stats.token_count}"
    )

    print(
        f"  rollout={stats.rollout_time:.3f}s "
        f"train={stats.train_time:.3f}s "
        f"wait_next={stats.wait_next_rollout_time:.3f}s "
        f"sync={stats.weight_sync_time:.3f}s"
    )

    print(
        f"  losses={stats.losses}"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rollout-devices",
        nargs="+",
        default=[get_device()],
    )

    parser.add_argument(
        "--train-device",
        default=get_device(),
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--prompts-per-step",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--update-epochs",
        type=int,
        default=2,
    )

    args = parser.parse_args()

    if args.steps < 1:
        parser.error("steps must be positive")

    if args.prompts_per_step < 1:
        parser.error("prompts-per-step must be positive")

    if args.group_size < 2:
        parser.error("group-size must be at least 2")

    if args.update_epochs < 1:
        parser.error("update-epochs must be positive")

    rng = random.Random(42)

    # Deterministic problem workload for benchmarking.
    problem_batches = [
        [
            MathProblem(
                rng.randint(10, 99),
                rng.randint(10, 99),
            )
            for _ in range(args.prompts_per_step)
        ]
        for _ in range(args.steps)
    ]

    with ExitStack() as stack:

        trainer = stack.enter_context(
            ProcessClient(
                make_trainer_service,
                (
                    args.train_device,
                    args.update_epochs,
                    42,  # seed
                    1,   # max_policy_lag
                ),
            )
        )

        workers = []

        for worker_id, device in enumerate(
            args.rollout_devices
        ):
            worker = stack.enter_context(
                ProcessClient(
                    make_rollout_service,
                    (
                        device,
                        42 + worker_id,
                    ),
                )
            )

            workers.append(worker)

            print(
                f"Rollout worker {worker_id}: "
                f"pid={worker.pid}, "
                f"device={device}"
            )

        pool = RolloutPool(workers)

        start = time.perf_counter()

        history = run_pipeline(
            trainer,
            pool,
            problem_batches,
            group_size=args.group_size,
            on_step=print_step,
        )

        elapsed = time.perf_counter() - start

        total_tokens = sum(
            stats.token_count
            for stats in history
        )

        total_updates = sum(
            len(stats.losses)
            for stats in history
        )

        max_lag = max(
            stats.policy_lag
            for stats in history
        )

        print("\n=== Summary ===")

        print(
            f"Total time: {elapsed:.3f}s"
        )

        print(
            f"End-to-end throughput: "
            f"{total_tokens / elapsed:.2f} tok/s"
        )

        print(
            f"Optimizer steps: {total_updates}"
        )

        print(
            f"Max policy lag: {max_lag}"
        )


if __name__ == "__main__":
    main()