from dataclasses import dataclass

import torch
from peft import (
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)


@dataclass(frozen=True)
class WeightSnapshot:
    """A versioned copy of the policy's LoRA weights.

    All tensors are stored on CPU and are independent
    of the trainer's live parameters.
    """

    version: int
    tensors: dict[str, torch.Tensor]

    @property
    def nbytes(self) -> int:
        """Total size of the raw tensor payload in bytes."""
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in self.tensors.values()
        )


@torch.no_grad()
def export_weights(
    model,
    version: int,
) -> WeightSnapshot:
    """Export an independent CPU snapshot of LoRA parameters.

    Base model weights and optimizer states are excluded.
    """
    state_dict = get_peft_model_state_dict(
        model,
        save_embedding_layers=False,
    )

    tensors = {
        name: tensor.detach().to("cpu", copy=True)
        for name, tensor in state_dict.items()
    }

    return WeightSnapshot(
        version=version,
        tensors=tensors,
    )


@torch.no_grad()
def install_weights(
    model,
    snapshot: WeightSnapshot,
) -> None:
    """Install LoRA weights into an existing model.

    The destination must already have a compatible
    base model and LoRA configuration.
    """
    expected = get_peft_model_state_dict(
        model,
        save_embedding_layers=False,
    )

    if expected.keys() != snapshot.tensors.keys():
        raise ValueError("Adapter keys do not match")

    for name, tensor in snapshot.tensors.items():
        target = expected[name]

        if tensor.shape != target.shape:
            raise ValueError(
                f"Shape mismatch for {name}"
            )

        if tensor.dtype != target.dtype:
            raise ValueError(
                f"Dtype mismatch for {name}"
            )

    result = set_peft_model_state_dict(
        model,
        snapshot.tensors,
    )

    if result.unexpected_keys:
        raise ValueError(
            f"Unexpected keys: {result.unexpected_keys}"
        )