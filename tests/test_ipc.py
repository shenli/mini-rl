import os
import time

import pytest
import torch

from mini_rl.ipc import (
    ProcessClient,
    RemoteError,
)
from mini_rl.llm import RolloutBatch
from mini_rl.weights import WeightSnapshot
from mini_rl.workers import VersionedRollout


def fail():
    """Simulate a worker-side execution error."""
    raise ValueError("simulated worker failure")


def make_test_service() -> dict:
    """Create lightweight RPC handlers without loading an LLM."""

    def add(a, b):
        return a + b

    def snapshot():
        return WeightSnapshot(
            version=3,
            tensors={
                "lora_A": torch.arange(
                    4,
                    dtype=torch.float32,
                )
            },
        )

    def install(weights):
        return (
            weights.version,
            weights.tensors["lora_A"].sum().item(),
        )

    def collect():
        batch = RolloutBatch(
            input_ids=torch.tensor([[1, 2, 3]]),
            attention_mask=torch.ones(
                1, 3, dtype=torch.long
            ),
            response_mask=torch.tensor(
                [[True, True]]
            ),
            old_logprobs=torch.tensor(
                [[-0.5, -0.8]]
            ),
            prompt_len=1,
            responses=["example"],
        )

        return VersionedRollout(
            policy_version=3,
            batch=batch,
        )

    def inspect_rollout(rollout):
        return (
            rollout.policy_version,
            rollout.batch.input_ids.tolist(),
        )

    return {
        "pid": os.getpid,
        "add": add,
        "snapshot": snapshot,
        "install": install,
        "collect": collect,
        "inspect_rollout": inspect_rollout,
        "fail": fail,
        "sleep": time.sleep,
    }

def test_process_rpc():
    with ProcessClient(
        make_test_service
    ) as client:
        # The RPC handler must execute in another process.
        assert client.call("pid") != os.getpid()
        assert client.call("pid") == client.pid

        assert client.call("add", 2, 3) == 5
        assert client.call("add", 10, 20) == 30

    assert not client.is_alive


def test_transfer_between_workers():
    with (
        ProcessClient(
            make_test_service
        ) as trainer,

        ProcessClient(
            make_test_service
        ) as rollout_worker,
    ):
        assert trainer.pid != rollout_worker.pid

        # Trainer -> Coordinator -> Rollout.
        snapshot = trainer.call("snapshot")

        assert snapshot.version == 3
        assert snapshot.tensors["lora_A"].device.type == "cpu"

        result = rollout_worker.call(
            "install",
            snapshot,
        )

        assert result == (3, 6.0)

        # Rollout -> Coordinator -> Trainer.
        rollout = rollout_worker.call("collect")

        result = trainer.call(
            "inspect_rollout",
            rollout,
        )

        assert result == (3, [[1, 2, 3]])

def test_remote_error():
    with ProcessClient(
        make_test_service
    ) as client:
        with pytest.raises(
            RemoteError,
            match="simulated worker failure",
        ):
            client.call("fail")

        # After failure, the worker is no longer reusable.
        assert not client.is_alive

        with pytest.raises(
            RuntimeError,
            match="closed",
        ):
            client.call("add", 1, 2)

def test_rpc_timeout():
    with ProcessClient(
        make_test_service
    ) as client:
        with pytest.raises(TimeoutError):
            client.call(
                "sleep",
                10,
                timeout=0.1,
            )

        assert not client.is_alive

def make_broken_service():
    raise RuntimeError(
        "simulated initialization failure"
    )


def test_worker_startup_failure():
    with pytest.raises(
        RemoteError,
        match="simulated initialization failure",
    ):
        ProcessClient(
            make_broken_service
        )