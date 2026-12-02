"""Tests for the simulated federated client."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from src.client import Client
from src.fl_types import ClientUpdate
from src.model import clone_state_dict


def _dataset() -> TensorDataset:
    torch.manual_seed(0)
    return TensorDataset(
        torch.randn(32, 4),
        torch.randint(0, 2, (32,)),
    )


def _global_state() -> dict[str, torch.Tensor]:
    model = nn.Linear(4, 2)
    return clone_state_dict(model.state_dict())


def _model() -> nn.Module:
    return nn.Linear(4, 2)


def test_local_train_returns_update_without_modifying_global_state() -> None:
    dataset = _dataset()
    state = _global_state()
    before = {key: value.clone() for key, value in state.items()}
    client = Client(0, range(len(dataset)), dataset, model_fn=_model, seed=3)

    update = client.local_train(
        state,
        local_epochs=1,
        batch_size=8,
        lr=0.1,
    )

    assert isinstance(update, ClientUpdate)
    assert update.client_id == 0
    assert update.n_samples == len(dataset)
    assert update.train_loss >= 0.0
    assert set(update.state_dict) == set(state)
    assert update.state_dict["weight"] is not state["weight"]
    assert not update.state_dict["weight"].requires_grad

    for key, value in before.items():
        assert torch.equal(state[key], value)

    changed = any(
        not torch.equal(update.state_dict[key], before[key])
        for key in before
    )
    assert changed


def test_empty_client_returns_zero_samples() -> None:
    dataset = _dataset()
    state = _global_state()
    client = Client(3, [], dataset, model_fn=_model, seed=0)

    update = client.local_train(state, local_epochs=1, batch_size=8, lr=0.1)

    assert update.n_samples == 0
    assert update.train_loss == 0.0
    for key in state:
        assert torch.equal(update.state_dict[key], state[key])


def test_same_seed_gives_same_update() -> None:
    dataset = _dataset()
    state = _global_state()
    first = Client(0, range(len(dataset)), dataset, model_fn=_model, seed=7)
    second = Client(0, range(len(dataset)), dataset, model_fn=_model, seed=7)

    first_update = first.local_train(state, local_epochs=1, batch_size=8, lr=0.1)
    second_update = second.local_train(state, local_epochs=1, batch_size=8, lr=0.1)

    for key in state:
        assert torch.allclose(
            first_update.state_dict[key],
            second_update.state_dict[key],
        )


def test_out_of_range_indices_raise() -> None:
    dataset = _dataset()
    with pytest.raises(ValueError):
        Client(0, [len(dataset)], dataset, model_fn=_model)


def test_invalid_local_training_arguments_raise() -> None:
    dataset = _dataset()
    state = _global_state()
    client = Client(0, range(len(dataset)), dataset, model_fn=_model)

    with pytest.raises(ValueError):
        client.local_train(state, local_epochs=0)
    with pytest.raises(ValueError):
        client.local_train(state, batch_size=0)
    with pytest.raises(ValueError):
        client.local_train(state, lr=0.0)
    with pytest.raises(ValueError):
        client.local_train({})
