"""Shared datatypes used by federated clients and the parameter server."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch


@dataclass(frozen=True)
class ClientUpdate:
    """One client's result for a communication round.

    Attributes:
        client_id: Non-negative client identifier.
        state_dict: Updated model parameters. The server only reads this
            mapping; it must never modify it in place.
        n_samples: Number of local training samples; used as the FedAvg weight.
        train_loss: Optional local training loss for logging.
    """

    client_id: int
    state_dict: Mapping[str, torch.Tensor]
    n_samples: int
    train_loss: float = 0.0

    def __post_init__(self) -> None:
        if self.client_id < 0:
            raise ValueError("client_id must be non-negative.")
        if self.n_samples < 0:
            raise ValueError("n_samples must be non-negative.")
        if not self.state_dict:
            raise ValueError("state_dict must not be empty.")
        for key, value in self.state_dict.items():
            if not isinstance(key, str):
                raise ValueError("state_dict keys must be strings.")
            if not torch.is_tensor(value):
                raise ValueError(f"state_dict[{key!r}] is not a tensor.")
