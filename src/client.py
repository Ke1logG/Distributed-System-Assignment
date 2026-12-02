"""Simulated federated client."""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

import torch
from torch import nn
from torch.utils.data import Dataset, Subset

from .data import make_loader
from .fl_types import ClientUpdate
from .model import build_model, clone_state_dict
from .training import train_one_epoch


class Client:
    """A client that trains a local copy of the global model.

    The client never modifies the global state it receives. A fresh SGD
    optimizer is created for every round, matching the standard FedAvg
    protocol (optimizer momentum is not carried across rounds).
    """

    def __init__(
        self,
        client_id: int,
        indices: Sequence[int],
        dataset: Dataset,
        model_fn: Callable[[], nn.Module] = build_model,
        device: torch.device | str = "cpu",
        seed: int = 0,
        num_workers: int = 0,
    ) -> None:
        if client_id < 0:
            raise ValueError("client_id must be non-negative.")

        self.client_id = int(client_id)
        self.indices = tuple(int(index) for index in indices)
        self.dataset = dataset
        self.device = torch.device(device)
        self.seed = int(seed)
        self.num_workers = int(num_workers)

        if any(index < 0 or index >= len(dataset) for index in self.indices):
            raise ValueError("Client indices are outside the dataset range.")

        self.model = model_fn().to(self.device)

    def local_train(
        self,
        global_state: Mapping[str, torch.Tensor],
        local_epochs: int = 1,
        batch_size: int = 64,
        lr: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
    ) -> ClientUpdate:
        """Train on the local subset and return a :class:`ClientUpdate`."""
        if local_epochs < 1:
            raise ValueError("local_epochs must be positive.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if lr <= 0:
            raise ValueError("lr must be positive.")
        if not global_state:
            raise ValueError("global_state must not be empty.")

        # Work on a private copy; the server's state must remain untouched.
        local_state = clone_state_dict(dict(global_state))

        if not self.indices:
            # Empty clients are valid (the server skips them), but they cannot
            # be passed to a DataLoader.
            return ClientUpdate(
                client_id=self.client_id,
                state_dict=local_state,
                n_samples=0,
                train_loss=0.0,
            )

        self.model.load_state_dict(local_state)
        subset = Subset(self.dataset, self.indices)
        loader = make_loader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            seed=self.seed + self.client_id,
            num_workers=self.num_workers,
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )

        epoch_losses: list[float] = []
        for _ in range(local_epochs):
            loss, _accuracy = train_one_epoch(
                self.model,
                loader,
                optimizer,
                criterion,
                self.device,
            )
            epoch_losses.append(loss)

        return ClientUpdate(
            client_id=self.client_id,
            state_dict=clone_state_dict(self.model.state_dict()),
            n_samples=len(self.indices),
            train_loss=sum(epoch_losses) / len(epoch_losses),
        )


__all__ = ["Client"]
