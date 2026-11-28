"""Shared MLP model used by both centralized and federated experiments."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """A small fully connected network for MNIST.

    Architecture: 784 -> hidden_dims[0] -> hidden_dims[1] -> ... -> 10.
    ReLU is used between layers. There is intentionally no BatchNorm or
    Dropout: this keeps FedAvg aggregation simple (only floating-point
    parameters, no buffers) and makes the centralized/federated comparison
    easier to interpret.
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: tuple[int, ...] = (256, 128),
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        previous = input_dim
        for hidden in hidden_dims:
            layers.extend([nn.Linear(previous, hidden), nn.ReLU()])
            previous = hidden
        layers.append(nn.Linear(previous, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of images or flattened vectors."""
        return self.net(x)


def build_model(
    input_dim: int = 784,
    hidden_dims: tuple[int, ...] = (256, 128),
    num_classes: int = 10,
) -> MLP:
    """Construct the project's single model definition."""
    return MLP(
        input_dim=input_dim,
        hidden_dims=tuple(hidden_dims),
        num_classes=num_classes,
    )


def count_parameters(model: nn.Module) -> int:
    """Count trainable scalar parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def clone_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return a detached copy of a state dict.

    Clients must never modify the global state in place; this helper makes the
    copy explicit at the boundary between server and client.
    """
    return {key: value.detach().clone() for key, value in state.items()}


if __name__ == "__main__":
    model = build_model()
    print(f"parameters: {count_parameters(model):,}")
