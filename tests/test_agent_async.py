import threading
import time

import pytest

from threading import Event

from test_agent_concurrent import ScriptedAgentBackend

from mini_rl.agent_async import (
    FullyAsyncAgentRuntime,
    WeightSnapshot,
    TaskSourceExhausted,
)

from mini_rl.lookup_env import (
    KVStoreEnv,
    LookupSumTask,
    LookupSumVerifier,
)

from test_agent_concurrent import ScriptedAgentBackend

def make_runtime(**overrides):
    """Create a small deterministic runtime for tests."""
    task = LookupSumTask(
        keys=("apple", "banana"),
        records=(
            ("apple", 3),
            ("banana", 4),
        ),
    )

    config = dict(
        backend=ScriptedAgentBackend(),
        task_source=[task] * 10,
        env_factory=lambda task: KVStoreEnv(
            task.records
        ),
        verifier=LookupSumVerifier(),
        apply_weights=lambda _snapshot: None,
        group_size=2,
        max_turns=4,
        max_active_groups=2,
        buffer_capacity=4,
        max_policy_lag=1,
        max_batch_size=4,
        batch_wait_ms=10.0,
        dynamic_filter=False,
        initial_version=0,
    )

    config.update(overrides)

    return FullyAsyncAgentRuntime(**config)

def wait_for_ready(
    runtime,
    expected: int,
    timeout_s: float = 5.0,
):
    """Test-only helper for observing asynchronous state."""
    deadline = time.perf_counter() + timeout_s

    while time.perf_counter() < deadline:

        if runtime.stats().ready_groups == expected:
            return

        time.sleep(0.01)

    raise AssertionError(
        f"Timed out waiting for {expected} ready groups"
    )

def test_cross_group_batching():
    """Inference batches may contain episodes from
    different GRPO groups.
    """
    with make_runtime(
        group_size=2,
        max_active_groups=2,
        buffer_capacity=2,
        max_batch_size=4,
        batch_wait_ms=2000.0,
    ) as runtime:

        groups = runtime.take_batch(
            groups_per_step=2,
            timeout_s=10,
        )

        assert len(groups) == 2

        assert (
            groups[0].group_id
            != groups[1].group_id
        )

        for group in groups:

            assert len(group.trajectories) == 2

            assert group.policy_version == 0

            assert group.rewards == (1.0, 1.0)

    stats = runtime.inference_stats()

    assert stats is not None

    # Each GRPO group contains only two episodes.
    # Observing a batch size of four proves that
    # generation requests crossed group boundaries.
    assert stats.peak_batch_size == 4

def test_backpressure_reservations():
    """Ready and in-flight groups share buffer capacity."""

    with make_runtime(
        group_size=2,
        max_active_groups=4,
        buffer_capacity=2,
    ) as runtime:

        # Allow the producer to fill the entire buffer.
        wait_for_ready(runtime, expected=2)

        stats = runtime.stats()

        assert stats.ready_groups == 2
        assert stats.in_flight_groups == 0
        assert stats.reserved_slots == 2

        # The producer must not create extra groups
        # while all reservations are occupied.
        assert stats.generated_groups == 2

        first = runtime.take_batch(
            groups_per_step=2,
            timeout_s=5,
        )

        assert len(first) == 2

        # Consuming groups releases capacity and allows
        # the producer to resume admission.
        second = runtime.take_batch(
            groups_per_step=2,
            timeout_s=5,
        )

        ids = [
            group.group_id
            for group in first + second
        ]

        assert len(set(ids)) == 4

    stats = runtime.stats()

    assert stats.peak_reserved_slots <= 2

    assert stats.reserved_slots == 0

    assert stats.generated_groups == (
        stats.consumed_groups
        + stats.filtered_groups
        + stats.stale_dropped
        + stats.shutdown_dropped
    )

class VersionTrackingBackend(ScriptedAgentBackend):
    """Block the old policy until the test releases it.

    This makes a weight publication race reproducible
    without relying on arbitrary sleep durations.
    """

    def __init__(self):
        self.version = 0

        self.started = threading.Event()
        self.release = threading.Event()
        self.synced = threading.Event()

        self.sampled_versions = []

    def sample_batch(self, prefixes):

        if self.version == 0:

            self.started.set()

            if not self.release.wait(timeout=10):
                raise TimeoutError(
                    "Test did not release generation"
                )

        self.sampled_versions.extend(
            [self.version] * len(prefixes)
        )

        return super().sample_batch(prefixes)

    def install(self, snapshot):
        """Simulate installing a new rollout policy."""
        self.version = snapshot.version
        self.synced.set()


@pytest.mark.parametrize("max_policy_lag", [0, 1])
def test_weight_sync_drains_active_groups(
    max_policy_lag,
):
    backend = VersionTrackingBackend()

    task = LookupSumTask(
        keys=("apple", "banana"),
        records=(
            ("apple", 3),
            ("banana", 4),
        ),
    )

    with make_runtime(
        backend=backend,
        task_source=[task, task],
        apply_weights=backend.install,
        max_active_groups=1,
        buffer_capacity=1,
        max_policy_lag=max_policy_lag,
        group_size=2,
    ) as runtime:

        try:
            assert backend.started.wait(timeout=5)

            # The old policy is still generating.
            runtime.publish_weights(
                WeightSnapshot(
                    version=1,
                    state_dict={},
                )
            )

            # Installing a new version now would violate
            # the group-version consistency invariant.
            assert not backend.synced.is_set()

        finally:
            # Always unblock the fake backend, even if
            # an assertion fails.
            backend.release.set()

        if max_policy_lag == 1:

            old_group = runtime.take_batch(
                groups_per_step=1,
                timeout_s=10,
            )[0]

            assert old_group.policy_version == 0

        new_group = runtime.take_batch(
            groups_per_step=1,
            timeout_s=10,
        )[0]

        assert new_group.policy_version == 1

        assert backend.synced.is_set()

        # Each group has two episodes and each episode
        # makes three generation requests.
        assert backend.sampled_versions == (
            [0] * 6 + [1] * 6
        )

        stats = runtime.stats()

        assert stats.weight_syncs == 1

        if max_policy_lag == 0:
            assert stats.stale_dropped == 1

        else:
            assert stats.stale_dropped == 0


def test_weight_sync_with_full_buffer():
    """Weight sync must not wait for ready groups
    to be consumed.
    """
    synced = threading.Event()

    def install(_snapshot):
        synced.set()

    with make_runtime(
        apply_weights=install,
        max_active_groups=1,
        buffer_capacity=1,
        max_policy_lag=1,
    ) as runtime:

        wait_for_ready(runtime, expected=1)

        assert runtime.stats().reserved_slots == 1

        runtime.publish_weights(
            WeightSnapshot(
                version=1,
                state_dict={},
            )
        )

        # The buffer is still full. However, there are no
        # in-flight episodes, so installation must proceed.
        assert synced.wait(timeout=5)

        old_group = runtime.take_batch(
            groups_per_step=1,
            timeout_s=5,
        )[0]

        assert old_group.policy_version == 0

        new_group = runtime.take_batch(
            groups_per_step=1,
            timeout_s=5,
        )[0]

        assert new_group.policy_version == 1


def test_publish_prunes_stale_buffer():
    """Publishing a trainer version invalidates old
    buffered groups when the lag limit is zero.
    """
    with make_runtime(
        max_active_groups=1,
        buffer_capacity=1,
        max_policy_lag=0,
    ) as runtime:

        wait_for_ready(runtime, expected=1)

        runtime.publish_weights(
            WeightSnapshot(
                version=1,
                state_dict={},
            )
        )

        group = runtime.take_batch(
            groups_per_step=1,
            timeout_s=5,
        )[0]

        assert group.policy_version == 1

        assert runtime.stats().stale_dropped == 1


def test_dynamic_filter_exhausts_source():
    """An all-correct task source produces no informative
    GRPO groups when dynamic filtering is enabled.
    """
    task = LookupSumTask(
        keys=("apple", "banana"),
        records=(
            ("apple", 3),
            ("banana", 4),
        ),
    )

    with make_runtime(
        task_source=[task, task],
        dynamic_filter=True,
    ) as runtime:

        with pytest.raises(TaskSourceExhausted):
            runtime.take_batch(
                groups_per_step=1,
                timeout_s=5,
            )

    stats = runtime.stats()

    assert stats.generated_groups == 2
    assert stats.filtered_groups == 2
    assert stats.consumed_groups == 0
    assert stats.reserved_slots == 0

class BrokenAgentBackend(ScriptedAgentBackend):

    def sample_batch(self, prefixes):
        raise RuntimeError(
            "Simulated inference failure"
        )


def test_runtime_propagates_backend_failure():
    with make_runtime(
        backend=BrokenAgentBackend(),
    ) as runtime:

        with pytest.raises(
            RuntimeError,
            match="Rollout coordinator failed",
        ):
            runtime.take_batch(
                groups_per_step=1,
                timeout_s=5,
            )


class BlockingCancellationBackend(ScriptedAgentBackend):
    """A fake inference backend with a controllable old request.

    Version 0 generation blocks until the test releases it.
    This lets the test publish new weights while old inference
    is still running.
    """

    def __init__(self):
        super().__init__()

        self.version = 0

        self.started = Event()
        self.release = Event()
        self.synced = Event()

        self.old_generation_batches = 0

    def sample_batch(self, prefixes):
        """Block the old policy's generation deterministically."""
        if self.version == 0:
            self.old_generation_batches += 1

            self.started.set()

            if not self.release.wait(timeout=10):
                raise TimeoutError(
                    "Test did not release inference"
                )

        return super().sample_batch(prefixes)

    def install(self, snapshot):
        """Simulate installing a new rollout policy."""
        self.version = snapshot.version

        self.synced.set()
        

def test_cancel_stale_group_before_weight_sync():
    """Cancellation must not allow premature weight installation."""
    backend = BlockingCancellationBackend()

    with make_runtime(
        backend=backend,
        apply_weights=backend.install,
        max_active_groups=1,
        buffer_capacity=1,
        max_policy_lag=0,
        cancel_stale=True,
        group_size=2,
        max_batch_size=2,
    ) as runtime:
        try:
            assert backend.started.wait(timeout=5)

            # The old inference call is still running.
            runtime.publish_weights(
                WeightSnapshot(
                    version=1,
                    state_dict={},
                )
            )

            # Cancellation was requested, but the old GPU
            # operation has not finished yet.
            assert not backend.synced.is_set()

            stats = runtime.stats()

            assert stats.in_flight_groups == 1

            # The group must still own its reserved slot.
            assert stats.reserved_slots == 1

        finally:
            # Always unblock the fake backend, including
            # when an assertion fails.
            backend.release.set()

        assert backend.synced.wait(timeout=5)

        groups = runtime.take_batch(
            1,
            timeout_s=10,
        )

        assert groups[0].policy_version == 1

        stats = runtime.stats()

        assert stats.cancelled_groups == 1

        # No additional old-policy generation batch should
        # execute after the blocked batch has completed.
        assert backend.old_generation_batches == 1

    final_stats = runtime.stats()

    assert final_stats.admitted_groups == (
        final_stats.generated_groups
        + final_stats.cancelled_groups
    )

    assert final_stats.generated_groups == (
        final_stats.consumed_groups
        + final_stats.filtered_groups
        + final_stats.stale_dropped
        + final_stats.shutdown_dropped
    )

def test_filtering_releases_admission_credits():
    """Filtered groups must not permanently consume the budget."""
    with make_runtime(
        max_active_groups=4,
        buffer_capacity=4,
        max_policy_lag=0,
        admission_groups_per_step=2,
        dynamic_filter=True,
    ) as runtime:
        # The scripted backend generates equally rewarded
        # trajectories, so all groups are filtered.
        with pytest.raises(TaskSourceExhausted):
            runtime.take_batch(
                2,
                timeout_s=10,
            )

        stats = runtime.stats()

        assert stats.filtered_groups > 0

        assert stats.consumed_groups == 0
        assert stats.training_groups == 0

        assert stats.admitted_groups == (
            stats.filtered_groups
        )