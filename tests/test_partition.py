"""Tests for client partitions and the IID partitioner."""

from __future__ import annotations

import numpy as np
import pytest

from src.data import (
    ClientPartition,
    load_mnist,
    partition_iid,
    validate_partition,
)
from src.utils import PROJECT_ROOT


def test_iid_sizes_and_coverage() -> None:
    partition = partition_iid(100, num_clients=4, seed=0)
    assert partition.mode == "iid"
    assert partition.num_clients == 4
    assert partition.sizes == (25, 25, 25, 25)
    assert partition.total_samples == 100

    validate_partition(partition, num_samples=100)
    flat = [index for chunk in partition.indices for index in chunk]
    assert sorted(flat) == list(range(100))


def test_iid_is_deterministic() -> None:
    first = partition_iid(1000, num_clients=5, seed=7)
    second = partition_iid(1000, num_clients=5, seed=7)
    different = partition_iid(1000, num_clients=5, seed=8)
    assert first.indices == second.indices
    assert first.indices != different.indices


def test_iid_non_divisible_sizes() -> None:
    partition = partition_iid(10, num_clients=3, seed=0)
    assert sum(partition.sizes) == 10
    assert max(partition.sizes) - min(partition.sizes) <= 1


@pytest.mark.parametrize("num_clients", [0, 11])
def test_iid_rejects_invalid_client_count(num_clients: int) -> None:
    with pytest.raises(ValueError):
        partition_iid(10, num_clients=num_clients, seed=0)


def test_iid_rejects_empty_dataset() -> None:
    with pytest.raises(ValueError):
        partition_iid(0, num_clients=1, seed=0)


def test_validation_catches_duplicate_index() -> None:
    partition = ClientPartition(
        mode="iid",
        num_clients=2,
        seed=0,
        indices=((0, 1), (1, 2)),
    )
    with pytest.raises(ValueError):
        validate_partition(partition, num_samples=4)


def test_validation_catches_out_of_range_index() -> None:
    partition = ClientPartition(
        mode="iid",
        num_clients=2,
        seed=0,
        indices=((0, 1), (2, 4)),
    )
    with pytest.raises(ValueError):
        validate_partition(partition, num_samples=4)


def test_class_counts_shape_and_totals() -> None:
    partition = partition_iid(20, num_clients=2, seed=0)
    labels = np.array([0, 1] * 10)
    counts = partition.class_counts(labels)
    assert len(counts) == 2
    assert all(len(row) == 10 for row in counts)
    assert all(sum(row) == 10 for row in counts)


def test_iid_mnist_class_proportions() -> None:
    train_set = load_mnist(PROJECT_ROOT / "data", train=True)
    labels = train_set.targets
    labels_array = labels.detach().cpu().numpy()
    global_counts = np.bincount(labels_array, minlength=10)

    for num_clients in (5, 10, 20):
        partition = partition_iid(len(train_set), num_clients=num_clients, seed=0)
        validate_partition(partition, num_samples=len(train_set))
        counts = partition.class_counts(labels)

        # IID means each client should approximate the *global* class
        # distribution. MNIST is not exactly balanced, so compare against the
        # global per-class counts divided by the number of clients.
        expected_per_class = global_counts / num_clients
        for client_counts in counts:
            assert sum(client_counts) == len(train_set) // num_clients
            assert all(count > 0 for count in client_counts)
            for class_id, count in enumerate(client_counts):
                expected = expected_per_class[class_id]
                assert 0.5 * expected <= count <= 1.5 * expected
