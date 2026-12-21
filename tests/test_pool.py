from threading import Barrier, Lock

import pytest
import torch

from mini_rl.llm import RolloutBatch
from mini_rl.pool import RolloutPool
from mini_rl.weights import WeightSnapshot
from mini_rl.workers import VersionedRollout


class FakeClient:
    """A lightweight RPC client for testing pool scheduling."""

    def __init__(
        self,
        barrier: Barrier | None = None,
        fail_sync: bool = False,
    ):
        self.version = -1
        self.barrier = barrier
        self.fail_sync = fail_sync

        self.lock = Lock()
        self.prompts = []

    def call(self, method, *args, **kwargs):
        # Each worker must have at most one in-flight call.
        assert self.lock.acquire(blocking=False)

        try:
            if method == "sync_weights":
                if self.fail_sync:
                    raise RuntimeError("sync failed")

                self.version = args[0].version
                return self.version

            if method == "collect":
                prompt = args[0]
                group_size = kwargs["group_size"]

                self.prompts.append(prompt)

                # Ensure two workers can execute concurrently.
                if (
                    self.barrier is not None
                    and len(self.prompts) == 1
                ):
                    self.barrier.wait(timeout=5)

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
                    responses=[prompt] * group_size,
                )

                return VersionedRollout(
                    policy_version=self.version,
                    batch=batch,
                )

            raise ValueError(method)

        finally:
            self.lock.release()


def make_snapshot(version=0):
    """Create a small dummy adapter snapshot."""
    return WeightSnapshot(
        version=version,
        tensors={
            "lora_A": torch.zeros(2, 2)
        },
    )

def test_concurrent_rollout():
    # Both workers must reach the barrier.
    # The test would fail if the scheduler were sequential.
    barrier = Barrier(2)

    workers = [
        FakeClient(barrier),
        FakeClient(barrier),
    ]

    pool = RolloutPool(workers)

    pool.sync_weights(
        make_snapshot()
    )

    prompts = [
        "prompt-0",
        "prompt-1",
        "prompt-2",
        "prompt-3",
        "prompt-4",
        "prompt-5",
    ]

    results = pool.collect_many(
        prompts,
        group_size=4,
    )

    assert len(results) == len(prompts)

    # Completion order must not affect result order.
    assert [
        result.batch.responses[0]
        for result in results
    ] == prompts

    assert all(
        result.policy_version == 0
        for result in results
    )

    assert sum(
        len(worker.prompts)
        for worker in workers
    ) == len(prompts)

def test_sync_all_workers():
    workers = [
        FakeClient(),
        FakeClient(),
    ]

    pool = RolloutPool(workers)

    pool.sync_weights(
        make_snapshot(version=0)
    )

    assert pool.policy_version == 0

    pool.sync_weights(
        make_snapshot(version=1)
    )

    assert pool.policy_version == 1

    assert all(
        worker.version == 1
        for worker in workers
    )

def test_require_initial_sync():
    pool = RolloutPool([
        FakeClient()
    ])

    with pytest.raises(
        RuntimeError,
        match="Initial weights",
    ):
        pool.collect_many(["prompt"])

def test_partial_sync_failure():
    workers = [
        FakeClient(),
        FakeClient(fail_sync=True),
    ]

    pool = RolloutPool(workers)

    with pytest.raises(
        RuntimeError,
        match="sync failed",
    ):
        pool.sync_weights(
            make_snapshot()
        )

    # The first worker has already installed v0.
    assert workers[0].version == 0

    # The second worker has not.
    assert workers[1].version == -1

    # A partially synchronized pool must not serve requests.
    with pytest.raises(
        RuntimeError,
        match="pool has failed",
    ):
        pool.collect_many(["prompt"])