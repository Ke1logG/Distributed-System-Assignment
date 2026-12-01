"""Tests for FedAvg server-side aggregation."""

from __future__ import annotations

import pytest
import torch

from src.fl_types import ClientUpdate
from src.server import FedAvgServer


def _update(
    client_id: int,
    n_samples: int,
    weights: list[float],
    bias: list[float] | None = None,
) -> ClientUpdate:
    state = {"weight": torch.tensor(weights, dtype=torch.float32)}
    if bias is not None:
        state["bias"] = torch.tensor(bias, dtype=torch.float32)
    return ClientUpdate(
        client_id=client_id,
        state_dict=state,
        n_samples=n_samples,
        train_loss=0.5,
    )


def test_weighted_average_with_unequal_sample_counts() -> None:
    first = _update(0, 1, [1.0, 2.0], [3.0])
    second = _update(1, 3, [5.0, 6.0], [7.0])
    first_before = {key: value.clone() for key, value in first.state_dict.items()}
    second_before = {key: value.clone() for key, value in second.state_dict.items()}

    result = FedAvgServer().aggregate([first, second])

    assert torch.allclose(result["weight"], torch.tensor([4.0, 5.0]))
    assert torch.allclose(result["bias"], torch.tensor([6.0]))
    assert result["weight"] is not first.state_dict["weight"]

    for key, value in first_before.items():
        assert torch.equal(first.state_dict[key], value)
    for key, value in second_before.items():
        assert torch.equal(second.state_dict[key], value)


def test_zero_sample_client_is_skipped() -> None:
    active = _update(0, 4, [1.0, 2.0])
    empty = _update(1, 0, [99.0, 99.0])

    result = FedAvgServer().aggregate([active, empty])

    assert torch.allclose(result["weight"], torch.tensor([1.0, 2.0]))


def test_empty_updates_raise() -> None:
    with pytest.raises(ValueError):
        FedAvgServer().aggregate([])


def test_all_zero_samples_raise() -> None:
    first = _update(0, 0, [1.0])
    second = _update(1, 0, [2.0])
    with pytest.raises(ValueError):
        FedAvgServer().aggregate([first, second])


def test_duplicate_client_ids_raise() -> None:
    first = _update(0, 1, [1.0])
    second = _update(0, 1, [2.0])
    with pytest.raises(ValueError):
        FedAvgServer().aggregate([first, second])


def test_state_dict_key_mismatch_raises() -> None:
    first = ClientUpdate(0, {"a": torch.tensor([1.0])}, 1)
    second = ClientUpdate(1, {"b": torch.tensor([2.0])}, 1)
    with pytest.raises(ValueError):
        FedAvgServer().aggregate([first, second])


def test_shape_mismatch_raises() -> None:
    first = ClientUpdate(0, {"w": torch.tensor([1.0, 2.0])}, 1)
    second = ClientUpdate(1, {"w": torch.tensor([1.0, 2.0, 3.0])}, 1)
    with pytest.raises(ValueError):
        FedAvgServer().aggregate([first, second])


def test_dtype_mismatch_raises() -> None:
    first = ClientUpdate(0, {"w": torch.tensor([1.0], dtype=torch.float32)}, 1)
    second = ClientUpdate(1, {"w": torch.tensor([2.0], dtype=torch.float64)}, 1)
    with pytest.raises(ValueError):
        FedAvgServer().aggregate([first, second])


def test_non_floating_parameter_raises() -> None:
    update = ClientUpdate(0, {"w": torch.tensor([1, 2], dtype=torch.int64)}, 1)
    with pytest.raises(ValueError):
        FedAvgServer().aggregate([update])


def test_client_update_validation() -> None:
    with pytest.raises(ValueError):
        ClientUpdate(0, {}, 1)
    with pytest.raises(ValueError):
        ClientUpdate(0, {"w": torch.tensor([1.0])}, -1)
    with pytest.raises(ValueError):
        ClientUpdate(-1, {"w": torch.tensor([1.0])}, 1)
