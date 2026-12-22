from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from mini_rl.fully_async import (
    AsyncRolloutRuntime,
    has_learning_signal,
)
from mini_rl.math_env import MathProblem
from mini_rl.weights import WeightSnapshot
from mini_rl.workers import VersionedRollout


class FakeWorker:
    """A deterministic rollout worker for concurrency tests.

    Events allow a test to pause an RPC at a known point,
    instead of relying on arbitrary sleep durations.
    """

    def __init__(
        self,
        started=None,
        release=None,
        fail=False,
    ):
        self.version = -1
        self.in_call = False

        self.started = started
        self.release = release
        self.fail = fail

    def call(self, method, prompt, group_size):
        assert method == "collect"
        assert group_size == 2
        assert not self.in_call

        self.in_call = True

        try:
            if self.started is not None:
                self.started.set()

            if self.release is not None:
                if not self.release.wait(timeout=5):
                    raise TimeoutError("Fake worker timed out")

            if self.fail:
                raise RuntimeError("Injected worker failure")

            if prompt == MathProblem(1, 2).prompt:
                # Uniform rewards: [1, 1]
                responses = ["3", "3"]
            else:
                # For MathProblem(2, 2):
                # Mixed rewards: [1, 0]
                responses = ["4", "0"]

            batch = SimpleNamespace(
                responses=responses,
                response_mask=torch.ones(
                    (2, 1),
                    dtype=torch.bool,
                ),
            )

            return VersionedRollout(
                policy_version=self.version,
                batch=batch,
            )

        finally:
            self.in_call = False


class FakePool:
    """Verify that weight sync never overlaps collection."""

    def __init__(self, workers):
        self.workers = workers
        self.policy_version = None

    def sync_weights(self, snapshot):
        for worker in self.workers:
            assert not worker.in_call
            worker.version = snapshot.version

        self.policy_version = snapshot.version


def snapshot(version):
    return WeightSnapshot(
        version=version,
        tensors={"dummy": torch.zeros(1)},
    )


def test_has_learning_signal():
    assert has_learning_signal([1.0, 0.0])

    assert not has_learning_signal(
        [1.0, 1.0]
    )

    assert not has_learning_signal(
        [0.0, 0.0]
    )

    with pytest.raises(ValueError):
        has_learning_signal([float("nan"), 0.0])

def test_dynamic_filtering():
    pool = FakePool([FakeWorker()])

    problems = [
        MathProblem(1, 2),  # Filtered
        MathProblem(2, 2),  # Accepted
        MathProblem(2, 2),  # Accepted
    ]

    with AsyncRolloutRuntime(
        pool=pool,
        problems=problems,
        group_size=2,
        capacity=2,
        dynamic_filter=True,
    ) as runtime:
        runtime.start(snapshot(0))

        groups = runtime.take_batch(
            num_groups=2,
            trainer_version=0,
            timeout=5,
        )

        assert len(groups) == 2

        assert [
            group.group_id for group in groups
        ] == [1, 2]

        assert all(
            group.rewards == [1.0, 0.0]
            for group in groups
        )

        stats = runtime.stats()

        assert stats.generated == 3
        assert stats.filtered == 1
        assert stats.consumed == 2
        assert stats.peak_reserved <= 2

def test_weight_sync_waits_for_inflight_rollouts():
    started_0 = Event()
    started_1 = Event()
    release = Event()

    workers = [
        FakeWorker(started_0, release),
        FakeWorker(started_1, release),
    ]

    pool = FakePool(workers)

    problems = [
        MathProblem(2, 2),
        MathProblem(2, 2),
    ]

    with AsyncRolloutRuntime(
        pool=pool,
        problems=problems,
        group_size=2,
        capacity=2,
        max_policy_lag=1,
    ) as runtime:
        runtime.start(snapshot(0))

        try:
            assert started_0.wait(timeout=5)
            assert started_1.wait(timeout=5)

            stats = runtime.stats()

            assert stats.in_flight == 2
            assert stats.buffered == 0
            assert stats.peak_reserved == 2

            with ThreadPoolExecutor(
                max_workers=1
            ) as executor:
                future = executor.submit(
                    runtime.sync_weights,
                    snapshot(1),
                )

                try:
                    # Wait until weight sync has paused
                    # admission of new rollout jobs.
                    with runtime._cv:
                        assert runtime._cv.wait_for(
                            lambda: runtime._paused,
                            timeout=5,
                        )

                    # Weight sync must wait for both workers.
                    assert not future.done()

                    assert workers[0].version == 0
                    assert workers[1].version == 0

                finally:
                    # Allow both rollouts to finish.
                    release.set()

                future.result(timeout=5)

            assert workers[0].version == 1
            assert workers[1].version == 1

            groups = runtime.take_batch(
                num_groups=2,
                trainer_version=1,
                timeout=5,
            )

            # Completed rollouts keep their original version,
            # even after the workers have loaded new weights.
            assert all(
                group.policy_version == 0
                for group in groups
            )

        finally:
            release.set()

def test_sync_prunes_stale_groups():
    pool = FakePool([FakeWorker()])

    problems = [
        MathProblem(2, 2),
        MathProblem(2, 2),
    ]

    with AsyncRolloutRuntime(
        pool=pool,
        problems=problems,
        group_size=2,
        capacity=1,
        max_policy_lag=0,
    ) as runtime:
        runtime.start(snapshot(0))

        # Wait until the buffer is full.
        with runtime._cv:
            assert runtime._cv.wait_for(
                lambda: len(runtime._queue) == 1,
                timeout=5,
            )

        # The producer cannot reserve another slot.
        # Weight sync must still be able to proceed.
        runtime.sync_weights(snapshot(1))

        groups = runtime.take_batch(
            num_groups=1,
            trainer_version=1,
            timeout=5,
        )

        assert groups[0].policy_version == 1

        stats = runtime.stats()

        assert stats.stale_dropped == 1
        assert stats.peak_reserved <= 1


def test_batch_contains_mixed_policy_versions():
    pool = FakePool([FakeWorker()])

    problems = [
        MathProblem(2, 2),
        MathProblem(2, 2),
        MathProblem(2, 2),
    ]

    with AsyncRolloutRuntime(
        pool=pool,
        problems=problems,
        group_size=2,
        capacity=2,
        max_policy_lag=1,
    ) as runtime:
        runtime.start(snapshot(0))

        with runtime._cv:
            assert runtime._cv.wait_for(
                lambda: len(runtime._queue) == 2,
                timeout=5,
            )

        runtime.sync_weights(snapshot(1))

        first = runtime.take_batch(
            num_groups=1,
            trainer_version=1,
            timeout=5,
        )

        assert first[0].policy_version == 0

        # Consuming one old group frees a slot.
        # The producer can now generate with version 1.
        groups = runtime.take_batch(
            num_groups=2,
            trainer_version=1,
            timeout=5,
        )

        assert [
            group.policy_version for group in groups
        ] == [0, 1]

        assert runtime.stats().stale_dropped == 0

def test_source_exhausted_after_filtering():
    pool = FakePool([FakeWorker()])

    problems = [
        MathProblem(1, 2),
        MathProblem(1, 2),
    ]

    with AsyncRolloutRuntime(
        pool=pool,
        problems=problems,
        group_size=2,
        capacity=1,
        dynamic_filter=True,
    ) as runtime:
        runtime.start(snapshot(0))

        with pytest.raises(
            RuntimeError,
            match="Prompt source exhausted",
        ):
            runtime.take_batch(
                num_groups=1,
                trainer_version=0,
                timeout=5,
            )

        stats = runtime.stats()

        assert stats.generated == 2
        assert stats.filtered == 2
        assert stats.consumed == 0

def test_worker_failure_propagates():
    pool = FakePool([
        FakeWorker(fail=True)
    ])

    with AsyncRolloutRuntime(
        pool=pool,
        problems=[MathProblem(2, 2)],
        group_size=2,
        capacity=1,
    ) as runtime:
        runtime.start(snapshot(0))

        with pytest.raises(
            RuntimeError,
            match="Rollout runtime failed",
        ):
            runtime.take_batch(
                num_groups=1,
                trainer_version=0,
                timeout=5,
            )

        assert runtime.stats().in_flight == 0