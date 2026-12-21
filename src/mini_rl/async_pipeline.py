import time

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterable

from mini_rl.ipc import ProcessClient
from mini_rl.math_env import MathProblem
from mini_rl.pool import RolloutPool
from mini_rl.workers import VersionedRollout


@dataclass
class CollectedBatch:
    """A complete batch ready for training.

    All groups were generated using the same published
    behavior policy version.
    """

    policy_version: int
    rollouts: list[VersionedRollout]
    group_rewards: list[list[float]]
    rollout_time: float

    @property
    def mean_reward(self) -> float:
        """Mean reward across all sampled responses."""
        total_reward = sum(
            sum(rewards)
            for rewards in self.group_rewards
        )

        count = sum(
            len(rewards)
            for rewards in self.group_rewards
        )

        return total_reward / count

    @property
    def token_count(self) -> int:
        """Number of valid response tokens, including EOS."""
        return sum(
            int(
                rollout.batch.response_mask.sum().item()
            )
            for rollout in self.rollouts
        )


@dataclass
class StepStats:
    """Metrics for one pipelined training iteration."""

    step: int

    rollout_version: int
    trainer_version_before: int
    trainer_version_after: int
    policy_lag: int

    rollout_time: float
    train_time: float
    wait_next_rollout_time: float
    weight_sync_time: float

    token_count: int
    mean_reward: float
    losses: list[float]


def collect_batch(
    pool: RolloutPool,
    problems: list[MathProblem],
    group_size: int,
) -> CollectedBatch:
    """Collect and evaluate one complete training batch.

    This function may run in a background coordinator thread.

    No weight installation may occur while this function
    is collecting trajectories.
    """
    if not problems:
        raise ValueError("Empty problem batch")

    start = time.perf_counter()

    prompts = [
        problem.prompt
        for problem in problems
    ]

    rollouts = pool.collect_many(
        prompts,
        group_size=group_size,
    )

    if len(rollouts) != len(problems):
        raise RuntimeError(
            "Unexpected rollout group count"
        )

    version = rollouts[0].policy_version

    if any(
        rollout.policy_version != version
        for rollout in rollouts
    ):
        raise RuntimeError(
            "Mixed policy versions in rollout batch"
        )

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

    return CollectedBatch(
        policy_version=version,
        rollouts=rollouts,
        group_rewards=group_rewards,
        rollout_time=time.perf_counter() - start,
    )


def synchronize_policy(
    trainer: ProcessClient,
    pool: RolloutPool,
    expected_version: int | None = None,
) -> int:
    """Publish trainer weights to every rollout worker.

    Preconditions:
        No rollout RPC is currently in flight.

    Returns:
        The policy version installed by the rollout pool.
    """
    snapshot = trainer.call("snapshot")

    if (
        expected_version is not None
        and snapshot.version != expected_version
    ):
        raise RuntimeError(
            "Unexpected trainer snapshot version"
        )

    pool.sync_weights(snapshot)

    return snapshot.version


def run_pipeline(
    trainer: ProcessClient,
    pool: RolloutPool,
    problem_batches: Iterable[list[MathProblem]],
    group_size: int = 4,
    on_step: Callable[[StepStats], None] | None = None,
) -> list[StepStats]:
    """Run synchronous updates with one-batch asynchronous rollout.

    Pipeline:
        1. Collect the initial batch.
        2. Start collecting the next batch in the background.
        3. Train on the current batch concurrently.
        4. Wait for the next rollout to finish.
        5. Synchronize updated weights.
        6. Advance to the next batch.

    Invariants:
        - At most one lookahead batch is in flight.
        - Policy lag is at most one published version.
        - No weight updates occur during rollout collection.
        - Each RPC client has at most one in-flight call.
        - Old logprobs always belong to the behavior policy.

    This function requires a fresh, unsynchronized rollout pool.
    """
    batches = iter(problem_batches)

    first_problems = next(batches, None)

    if first_problems is None:
        return []

    # Initial synchronization and pipeline warm-up.
    trainer_version = synchronize_policy(
        trainer,
        pool,
    )

    current_batch = collect_batch(
        pool,
        first_problems,
        group_size,
    )

    history = []

    step = 0

    with ThreadPoolExecutor(
        max_workers=1
    ) as executor:

        while True:
            lag = (
                trainer_version
                - current_batch.policy_version
            )

            if not 0 <= lag <= 1:
                raise RuntimeError(
                    f"Pipeline staleness violation: {lag}"
                )

            next_problems = next(batches, None)

            # Start the next rollout BEFORE training.
            # The background thread owns the rollout pool
            # until collection has completed.
            next_future = None

            if next_problems is not None:
                next_future = executor.submit(
                    collect_batch,
                    pool,
                    next_problems,
                    group_size,
                )

            # Training overlaps with next-batch generation.
            start = time.perf_counter()

            result = trainer.call(
                "update_groups",
                current_batch.rollouts,
                current_batch.group_rewards,
            )

            train_time = (
                time.perf_counter() - start
            )

            expected_version = (
                trainer_version
                + int(bool(result.losses))
            )

            if (
                result.policy_version
                != expected_version
            ):
                raise RuntimeError(
                    "Unexpected trainer version transition"
                )

            # IMPORTANT:
            # Do not install new weights while the rollout
            # worker pool is still generating tokens.
            next_batch = None
            wait_time = 0.0

            if next_future is not None:
                start = time.perf_counter()

                next_batch = next_future.result()

                wait_time = (
                    time.perf_counter() - start
                )

            # Both training and next-batch rollout have finished.
            # It is now safe to publish the updated policy.
            sync_time = 0.0

            if result.policy_version != trainer_version:
                start = time.perf_counter()

                synchronize_policy(
                    trainer,
                    pool,
                    expected_version=result.policy_version,
                )

                sync_time = (
                    time.perf_counter() - start
                )

            stats = StepStats(
                step=step,
                rollout_version=current_batch.policy_version,
                trainer_version_before=trainer_version,
                trainer_version_after=result.policy_version,
                policy_lag=lag,
                rollout_time=current_batch.rollout_time,
                train_time=train_time,
                wait_next_rollout_time=wait_time,
                weight_sync_time=sync_time,
                token_count=current_batch.token_count,
                mean_reward=current_batch.mean_reward,
                losses=result.losses,
            )

            history.append(stats)

            if on_step is not None:
                on_step(stats)

            if next_batch is None:
                break

            # Advance the pipeline.
            trainer_version = result.policy_version
            current_batch = next_batch

            step += 1

    return history