import argparse
import random
import time

from contextlib import ExitStack

import torch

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


def sync_policy(
    trainer: ProcessClient,
    pool: RolloutPool,
):
    """Publish the trainer's policy to all rollout workers."""
    start = time.perf_counter()

    snapshot = trainer.call("snapshot")
    pool.sync_weights(snapshot)

    elapsed = time.perf_counter() - start

    print(
        f"Weight sync: "
        f"version={snapshot.version}, "
        f"workers={len(pool.workers)}, "
        f"adapter_size={snapshot.nbytes / 1024**2:.2f} MiB, "
        f"time={elapsed:.3f}s"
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
        default=3,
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

    if args.prompts_per_step < 1:
        parser.error("--prompts-per-step must be positive")

    if args.group_size < 2:
        parser.error("--group-size must be at least 2")

    rng = random.Random(42)

    # ExitStack manages a dynamically sized set of
    # context managers and cleans them up in reverse order.
    with ExitStack() as stack:

        trainer = stack.enter_context(
            ProcessClient(
                make_trainer_service,
                (
                    args.train_device,
                    args.update_epochs,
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

        sync_policy(trainer, pool)

        for step in range(args.steps):

            # 1. Create multiple independent prompt groups.
            problems = [
                MathProblem(
                    rng.randint(10, 99),
                    rng.randint(10, 99),
                )
                for _ in range(args.prompts_per_step)
            ]

            prompts = [
                problem.prompt
                for problem in problems
            ]

            # 2. Collect groups concurrently.
            start = time.perf_counter()

            rollouts = pool.collect_many(
                prompts,
                group_size=args.group_size,
            )

            rollout_time = (
                time.perf_counter() - start
            )

            # 3. Evaluate responses within each group.
            group_rewards = [
                [
                    problem.reward(response)
                    for response in rollout.batch.responses
                ]
                for problem, rollout in zip(
                    problems,
                    rollouts,
                    strict=True,
                )
            ]

            trajectory_count = sum(
                len(rollout.batch.responses)
                for rollout in rollouts
            )

            token_count = sum(
                int(rollout.batch.response_mask.sum().item())
                for rollout in rollouts
            )

            mean_reward = (
                sum(sum(rewards) for rewards in group_rewards)
                / trajectory_count
            )

            print(
                f"\nstep={step} "
                f"groups={len(rollouts)} "
                f"trajectories={trajectory_count} "
                f"reward={mean_reward:.3f}"
            )

            print(
                f"Rollout: "
                f"time={rollout_time:.3f}s, "
                f"throughput={token_count / rollout_time:.2f} tok/s"
            )

            # 4. Train on all groups in one update.
            start = time.perf_counter()

            result = trainer.call(
                "update_groups",
                rollouts,
                group_rewards,
            )

            train_time = (
                time.perf_counter() - start
            )

            print(
                f"Training: "
                f"time={train_time:.3f}s, "
                f"version={result.policy_version}, "
                f"losses={result.losses}"
            )

            # 5. Synchronize the newly published version.
            if result.losses:
                sync_policy(trainer, pool)
            else:
                print("No learning signal, skip sync")


if __name__ == "__main__":
    main()