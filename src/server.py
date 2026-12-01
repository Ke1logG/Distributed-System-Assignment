"""FedAvg parameter server."""

from __future__ import annotations

from typing import Sequence

import torch

from .fl_types import ClientUpdate


class FedAvgServer:
    """Stateless server that aggregates client updates by sample count."""

    def aggregate(
        self,
        updates: Sequence[ClientUpdate],
    ) -> dict[str, torch.Tensor]:
        """Return the weighted average ``Σ (n_k / N) w_k``.

        Clients with ``n_samples == 0`` are skipped. The returned tensors are
        new tensors; neither the input updates nor their state dicts are
        modified.
        """
        updates = list(updates)
        if not updates:
            raise ValueError("No client updates to aggregate.")

        client_ids = [update.client_id for update in updates]
        if len(set(client_ids)) != len(client_ids):
            raise ValueError("Client ids must be unique within one round.")

        active = [update for update in updates if update.n_samples > 0]
        if not active:
            raise ValueError("All clients have zero samples; cannot aggregate.")

        total_samples = sum(update.n_samples for update in active)
        keys = list(active[0].state_dict.keys())
        if not keys:
            raise ValueError("The first active client has an empty state_dict.")
        key_set = set(keys)

        for update in active[1:]:
            if set(update.state_dict.keys()) != key_set:
                raise ValueError(
                    f"Client {update.client_id} has different state_dict keys."
                )

        aggregated: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for key in keys:
                first = active[0].state_dict[key]
                if not torch.is_tensor(first):
                    raise ValueError(f"state_dict[{key!r}] is not a tensor.")
                if not torch.is_floating_point(first):
                    raise ValueError(
                        f"FedAvg requires floating-point parameters; "
                        f"state_dict[{key!r}] has dtype {first.dtype}."
                    )

                weighted = torch.zeros_like(first)
                for update in active:
                    tensor = update.state_dict[key]
                    if not torch.is_tensor(tensor):
                        raise ValueError(
                            f"Client {update.client_id} state_dict[{key!r}] "
                            "is not a tensor."
                        )
                    if tensor.shape != first.shape:
                        raise ValueError(
                            f"Shape mismatch for {key!r}: "
                            f"{tuple(tensor.shape)} vs {tuple(first.shape)}."
                        )
                    if tensor.dtype != first.dtype:
                        raise ValueError(
                            f"Dtype mismatch for {key!r}: "
                            f"{tensor.dtype} vs {first.dtype}."
                        )
                    if tensor.device != first.device:
                        raise ValueError(
                            f"Device mismatch for {key!r}: "
                            f"{tensor.device} vs {first.device}."
                        )

                    weighted.add_(tensor, alpha=update.n_samples / total_samples)

                aggregated[key] = weighted.detach()

        return aggregated


__all__ = ["FedAvgServer"]
