from threading import Barrier

import pytest
import torch

from mini_rl.async_pipeline import run_pipeline
from mini_rl.llm import RolloutBatch
from mini_rl.math_env import MathProblem
from mini_rl.services import UpdateResult
from mini_rl.weights import WeightSnapshot
from mini_rl.workers import VersionedRollout


class FakeRolloutPool:
    """Simulate rollout collection and weight synchronization."""

    def __init__(self, barrier: Barrier):
        self.barrier = barrier

        self.policy_version = None
        self.collecting = False

        self.collected_versions = []
        self.synced_versions = []

    def sync_weights(
        self,
        snapshot: WeightSnapshot,
    ):
        # Weight installation must never overlap
        # with rollout collection.
        assert not self.collecting

        self.policy_version = snapshot.version

        self.synced_versions.append(
            snapshot.version
        )

    def collect_many(
        self,
        prompts,
        group_size=2,
    ):
        assert self.policy_version is not None
        assert not self.collecting

        self.collecting = True

        try:
            version = self.policy_version

            self.collected_versions.append(
                version
            )

            # The first rollout is pipeline warm-up.
            # Every later rollout must overlap with training.
            if len(self.collected_versions) > 1:
                self.barrier.wait(timeout=5)

            results = []

            for _ in prompts:
                batch = RolloutBatch(
                    input_ids=torch.ones(
                        group_size, 2,
                        dtype=torch.long,
                    ),
                    attention_mask=torch.ones(
                        group_size, 2,
                        dtype=torch.long,
                    ),
                    response_mask=torch.ones(
                        group_size, 1,
                        dtype=torch.bool,
                    ),
                    old_logprobs=torch.zeros(
                        group_size, 1
                    ),
                    prompt_len=1,
                    responses=[
                        "3", "0"
                    ],
                )

                results.append(
                    VersionedRollout(
                        policy_version=version,
                        batch=batch,
                    )
                )

            return results

        finally:
            self.collecting = False


class FakeTrainer:
    """Simulate training updates and policy publication."""

    def __init__(
        self,
        barrier: Barrier,
        total_steps: int,
        skip_first_update: bool = False,
    ):
        self.barrier = barrier
        self.total_steps = total_steps
        self.skip_first_update = skip_first_update

        self.policy_version = 0
        self.steps = 0

    def call(self, method, *args):
        if method == "snapshot":
            return WeightSnapshot(
                version=self.policy_version,
                tensors={
                    "dummy": torch.zeros(1)
                },
            )

        if method == "update_groups":
            rollouts, rewards = args

            for rollout in rollouts:
                lag = (
                    self.policy_version
                    - rollout.policy_version
                )

                assert 0 <= lag <= 1

            # Except for the last step, training must
            # overlap with next-batch rollout.
            if self.steps < self.total_steps - 1:
                self.barrier.wait(timeout=5)

            should_skip = (
                self.skip_first_update
                and self.steps == 0
            )

            self.steps += 1

            if should_skip:
                return UpdateResult(
                    policy_version=self.policy_version,
                    losses=[],
                )

            self.policy_version += 1

            return UpdateResult(
                policy_version=self.policy_version,
                losses=[-0.1],
            )

        raise ValueError(method)


def test_pipeline_overlap():
    barrier = Barrier(2)

    trainer = FakeTrainer(
        barrier,
        total_steps=3,
    )

    pool = FakeRolloutPool(barrier)

    batches = [
        [MathProblem(1, 2)]
        for _ in range(3)
    ]

    stats = run_pipeline(
        trainer,
        pool,
        batches,
        group_size=2,
    )

    assert len(stats) == 3

    assert pool.collected_versions == [
        0, 0, 1
    ]

    assert [
        item.policy_lag
        for item in stats
    ] == [0, 1, 1]

    assert [
        item.trainer_version_before
        for item in stats
    ] == [0, 1, 2]

    assert pool.synced_versions == [
        0, 1, 2, 3
    ]

    assert trainer.policy_version == 3


def test_pipeline_with_skipped_update():
    barrier = Barrier(2)

    trainer = FakeTrainer(
        barrier,
        total_steps=3,
        skip_first_update=True,
    )

    pool = FakeRolloutPool(barrier)

    batches = [
        [MathProblem(1, 2)]
        for _ in range(3)
    ]

    stats = run_pipeline(
        trainer,
        pool,
        batches,
        group_size=2,
    )

    assert len(stats) == 3

    # The first update was skipped, so v0 remains active
    # for an additional rollout batch.
    assert pool.collected_versions == [
        0, 0, 0
    ]

    assert [
        item.policy_lag
        for item in stats
    ] == [0, 0, 1]

    assert pool.synced_versions == [
        0, 1, 2
    ]

    assert trainer.policy_version == 2