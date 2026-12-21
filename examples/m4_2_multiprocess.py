import argparse
import os
import random
import time

import torch

from mini_rl.ipc import ProcessClient
from mini_rl.math_env import MathProblem
from mini_rl.services import (
    make_rollout_service,
    make_trainer_service,
)


def get_device() -> str:
    """Select the default compute device."""
    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def sync_policy(
    trainer: ProcessClient,
    rollout: ProcessClient,
) -> None:
    """Transfer a versioned adapter snapshot between workers.

    The coordinator forwards CPU tensors without owning
    either model instance.
    """
    start = time.perf_counter()

    snapshot = trainer.call("snapshot")

    installed_version = rollout.call(
        "sync_weights",
        snapshot,
    )

    if installed_version != snapshot.version:
        raise RuntimeError(
            "Installed policy version mismatch"
        )

    elapsed = time.perf_counter() - start

    print(
        f"Weight sync: "
        f"version={installed_version}, "
        f"size={snapshot.nbytes / 1024**2:.2f} MiB, "
        f"time={elapsed:.3f}s"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rollout-device",
        default=get_device(),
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
        "--group-size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--update-epochs",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300,
    )

    args = parser.parse_args()

    rng = random.Random(42)

    # Each client starts a dedicated child process.
    # No LLM weights are loaded in the coordinator.
    with (
        ProcessClient(
            make_trainer_service,
            (
                args.train_device,
                args.update_epochs,
            ),
            timeout=args.timeout,
        ) as trainer,

        ProcessClient(
            make_rollout_service,
            (args.rollout_device,),
            timeout=args.timeout,
        ) as rollout_worker,
    ):
        print(f"Coordinator PID: {os.getpid()}")
        print(f"Trainer PID: {trainer.pid}")
        print(f"Rollout PID: {rollout_worker.pid}")

        # Both models must start from the same policy.
        sync_policy(
            trainer,
            rollout_worker,
        )

        for step in range(args.steps):
            problem = MathProblem(
                a=rng.randint(10, 99),
                b=rng.randint(10, 99),
            )

            # 1. Rollout RPC.
            start = time.perf_counter()

            rollout = rollout_worker.call(
                "collect",
                problem.prompt,
                group_size=args.group_size,
            )

            rollout_time = (
                time.perf_counter() - start
            )

            # 2. Reward evaluation in the coordinator.
            rewards = [
                problem.reward(response)
                for response in rollout.batch.responses
            ]

            print(
                f"\nstep={step} "
                f"version={rollout.policy_version} "
                f"reward={sum(rewards) / len(rewards):.2f} "
                f"rollout_time={rollout_time:.3f}s"
            )

            for response, reward in zip(
                rollout.batch.responses,
                rewards,
            ):
                print(f"  {response!r}: {reward}")

            # 3. Training RPC.
            start = time.perf_counter()

            result = trainer.call(
                "update",
                rollout,
                rewards,
            )

            train_time = (
                time.perf_counter() - start
            )

            print(
                f"Trainer: "
                f"version={result.policy_version}, "
                f"losses={result.losses}, "
                f"train_time={train_time:.3f}s"
            )

            if not result.losses:
                print("No learning signal, skip sync")
                continue

            # 4. Publish the updated policy.
            sync_policy(
                trainer,
                rollout_worker,
            )


if __name__ == "__main__":
    main()