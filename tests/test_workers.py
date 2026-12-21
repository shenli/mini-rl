import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from peft import LoraConfig, get_peft_model

from mini_rl.llm import RolloutBatch
from mini_rl.weights import export_weights
from mini_rl.workers import (
    RolloutWorker,
    Trainer,
    VersionedRollout,
)


class TinyLinear(nn.Module):
    """A minimal model for testing LoRA synchronization."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.proj(x)


def make_lora_model():
    """Create a small model with a single LoRA adapter."""
    return get_peft_model(
        TinyLinear(),
        LoraConfig(
            r=2,
            lora_alpha=2,
            target_modules=["proj"],
        ),
    )


def test_weight_snapshot_and_sync():
    source = make_lora_model()
    target = make_lora_model()

    with torch.no_grad():
        for p in source.parameters():
            if p.requires_grad:
                p.fill_(0.25)

    snapshot = export_weights(source, version=1)

    # Mutate the live model after taking the snapshot.
    with torch.no_grad():
        for p in source.parameters():
            if p.requires_grad:
                p.add_(1.0)

    # The old snapshot must remain unchanged.
    for tensor in snapshot.tensors.values():
        torch.testing.assert_close(
            tensor,
            torch.full_like(tensor, 0.25),
        )

    worker = RolloutWorker(
        target,
        tokenizer=None,
    )

    base_before = (
        target.base_model.model.proj.base_layer.weight
        .detach().clone()
    )

    worker.sync_weights(snapshot)

    assert worker.policy_version == 1

    installed = export_weights(target, version=1)

    for name, tensor in snapshot.tensors.items():
        torch.testing.assert_close(
            installed.tensors[name],
            tensor,
        )

    # Synchronization must not modify the frozen base model.
    torch.testing.assert_close(
        target.base_model.model.proj.base_layer.weight,
        base_before,
    )

def test_reject_old_weight_version():
    source = make_lora_model()

    worker = RolloutWorker(
        make_lora_model(),
        tokenizer=None,
    )

    worker.sync_weights(
        export_weights(source, version=2)
    )

    with pytest.raises(ValueError):
        worker.sync_weights(
            export_weights(source, version=1)
        )

    assert worker.policy_version == 2

class TinyPolicy(nn.Module):
    """A two-token policy used to test trainer behavior."""

    def __init__(self):
        super().__init__()

        self.logits = nn.Parameter(
            torch.zeros(2)
        )

    def forward(
        self,
        input_ids,
        attention_mask=None,
        use_cache=False,
    ):
        batch_size, seq_len = input_ids.shape

        logits = self.logits.expand(
            batch_size,
            seq_len,
            2,
        )

        return SimpleNamespace(logits=logits)


def make_rollout(version: int) -> VersionedRollout:
    """Create two trajectories sampled from a uniform policy."""
    ids = torch.tensor([
        [0, 0],
        [0, 1],
    ])

    batch = RolloutBatch(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        response_mask=torch.ones(
            2, 1, dtype=torch.bool
        ),
        old_logprobs=torch.full(
            (2, 1), -math.log(2)
        ),
        prompt_len=1,
        responses=["0", "1"],
    )

    return VersionedRollout(
        policy_version=version,
        batch=batch,
    )


def test_policy_version_after_update():
    model = TinyPolicy()

    trainer = Trainer(
        model,
        lr=0.1,
        update_epochs=2,
    )

    rollout = make_rollout(version=0)

    losses = trainer.update(
        rollout,
        rewards=[1.0, 0.0],
    )

    assert len(losses) == 2
    assert trainer.policy_version == 1

    # The rewarded action should become more probable.
    probs = model.logits.softmax(dim=-1)

    assert probs[0] > 0.5

    # The same rollout is now stale.
    with pytest.raises(
        ValueError,
        match="Policy version mismatch",
    ):
        trainer.update(
            rollout,
            rewards=[1.0, 0.0],
        )

def test_skip_update_without_learning_signal():
    model = TinyPolicy()
    trainer = Trainer(model)

    rollout = make_rollout(version=0)

    losses = trainer.update(
        rollout,
        rewards=[1.0, 1.0],
    )

    assert losses == []
    assert trainer.policy_version == 0

    torch.testing.assert_close(
        model.logits.detach(),
        torch.zeros(2),
    )

def test_update_multiple_groups():
    model = TinyPolicy()

    trainer = Trainer(
        model,
        lr=0.1,
        update_epochs=2,
    )

    losses = trainer.update_groups(
        rollouts=[
            make_rollout(version=0),
            make_rollout(version=0),
        ],
        group_rewards=[
            [1.0, 0.0],
            [1.0, 0.0],
        ],
    )

    assert len(losses) == 2
    assert trainer.policy_version == 1

    probs = model.logits.softmax(dim=-1)

    assert probs[0] > 0.5

def test_independent_group_advantages():
    model = TinyPolicy()

    trainer = Trainer(
        model,
        lr=0.1,
        update_epochs=1,
    )

    trainer.update_groups(
        rollouts=[
            make_rollout(version=0),
            make_rollout(version=0),
        ],
        group_rewards=[
            [1.0, 0.0],
            [0.0, 100.0],
        ],
    )

    # Group 0 advantages: [+1, -1]
    # Group 1 advantages: [-1, +1]
    #
    # The gradients cancel because each group is
    # normalized independently.
    torch.testing.assert_close(
        model.logits.detach(),
        torch.zeros(2),
        atol=1e-6,
        rtol=0.0,
    )

def test_reject_stale_group_before_update():
    model = TinyPolicy()
    trainer = Trainer(model)

    with pytest.raises(
        ValueError,
        match="Policy version mismatch",
    ):
        trainer.update_groups(
            rollouts=[
                make_rollout(version=0),
                make_rollout(version=1),
            ],
            group_rewards=[
                [1.0, 0.0],
                [0.0, 1.0],
            ],
        )

    assert trainer.policy_version == 0

    torch.testing.assert_close(
        model.logits.detach(),
        torch.zeros(2),
    )

# allow policy lag
def test_accept_stale_rollout_within_limit():
    model = TinyPolicy()

    trainer = Trainer(
        model,
        lr=0.1,
        update_epochs=1,
        max_policy_lag=1,
    )

    rollout_v0 = make_rollout(version=0)

    # Train v0 and publish v1.
    trainer.update(
        rollout_v0,
        rewards=[1.0, 0.0],
    )

    assert trainer.policy_version == 1

    # The same behavior policy is now one version behind.
    losses = trainer.update(
        rollout_v0,
        rewards=[1.0, 0.0],
    )

    assert len(losses) == 1
    assert trainer.policy_version == 2

# reject staled rollout which has lag > max_policy_lag
def test_reject_rollout_beyond_max_lag():
    model = TinyPolicy()

    trainer = Trainer(
        model,
        lr=0.1,
        update_epochs=1,
        max_policy_lag=1,
    )

    rollout_v0 = make_rollout(version=0)

    trainer.update(
        rollout_v0,
        rewards=[1.0, 0.0],
    )

    trainer.update(
        rollout_v0,
        rewards=[1.0, 0.0],
    )

    assert trainer.policy_version == 2

    with pytest.raises(
        ValueError,
        match="Policy version mismatch",
    ):
        trainer.update(
            rollout_v0,
            rewards=[1.0, 0.0],
        )

    assert trainer.policy_version == 2

def test_reject_future_policy_version():
    trainer = Trainer(
        TinyPolicy(),
        max_policy_lag=1,
    )

    with pytest.raises(
        ValueError,
        match="Policy version mismatch",
    ):
        trainer.update(
            make_rollout(version=1),
            rewards=[1.0, 0.0],
        )

    assert trainer.policy_version == 0


def test_fresh_rollout_logprob_mismatch():
    trainer = Trainer(
        TinyPolicy(),
        max_policy_lag=1,
    )

    rollout = make_rollout(version=0)

    # Simulate corrupted behavior log probabilities.
    rollout.batch.old_logprobs += 1.0

    with pytest.raises(AssertionError):
        trainer.update(
            rollout,
            rewards=[1.0, 0.0],
        )

    assert trainer.policy_version == 0