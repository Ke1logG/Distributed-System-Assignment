"""Tests for client partitions and the IID partitioner."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.data import (
    ClientPartition,
    load_mnist,
    load_partition,
    partition_filename,
    partition_iid,
    partition_shard,
    prepare_partitions,
    save_partition,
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


def test_shard_synthetic_exact_two_classes() -> None:
    labels = np.array([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10)
    partition = partition_shard(labels, num_clients=2, seed=0)

    assert partition.mode == "shard"
    assert partition.sizes == (20, 20)
    validate_partition(partition, num_samples=40)

    counts = partition.class_counts(labels)
    for client_counts in counts:
        assert sum(client_counts) == 20
        assert sum(count > 0 for count in client_counts) == 2


def test_shard_is_deterministic() -> None:
    labels = np.repeat(np.arange(10), 10)
    first = partition_shard(labels, num_clients=5, seed=7)
    second = partition_shard(labels, num_clients=5, seed=7)
    different = partition_shard(labels, num_clients=5, seed=8)
    assert first.indices == second.indices
    assert first.indices != different.indices


@pytest.mark.parametrize(
    ("num_clients", "shards_per_client"),
    [(0, 2), (2, 0), (20, 2)],
)
def test_shard_rejects_invalid_configuration(
    num_clients: int,
    shards_per_client: int,
) -> None:
    with pytest.raises(ValueError):
        partition_shard(
            np.arange(20),
            num_clients=num_clients,
            seed=0,
            shards_per_client=shards_per_client,
        )


def test_shard_rejects_non_divisible_dataset() -> None:
    with pytest.raises(ValueError):
        partition_shard(np.arange(10), num_clients=2, seed=0)


def test_shard_rejects_empty_labels() -> None:
    with pytest.raises(ValueError):
        partition_shard(np.array([]), num_clients=1, seed=0)


def test_shard_mnist_properties() -> None:
    train_set = load_mnist(PROJECT_ROOT / "data", train=True)
    labels = train_set.targets

    for num_clients in (5, 10, 20):
        partition = partition_shard(labels, num_clients=num_clients, seed=0)
        validate_partition(partition, num_samples=len(train_set))
        assert all(size == len(train_set) // num_clients for size in partition.sizes)

        counts = partition.class_counts(labels)
        classes_per_client = [sum(count > 0 for count in row) for row in counts]

        assert min(classes_per_client) >= 1
        # With 2 shards per client, a shard can straddle at most two classes
        # when the shard is smaller than every class (K=10/20). For K=5 the
        # shard is 6000 and some classes are smaller, so a shard can touch
        # three classes and a client can see up to six.
        max_classes = 6 if num_clients == 5 else 4
        assert max(classes_per_client) <= max_classes
        if num_clients >= 10:
            assert any(count <= 2 for count in classes_per_client)
        else:
            # With 6000-sample shards, a shard can touch three classes, so a
            # K=5 client can see more than two classes; at least one client
            # should still be close to the two-class behaviour.
            assert any(count <= 3 for count in classes_per_client)

        # The partition should still be strongly skewed: the top two classes
        # cover at least half of each client's data.
        for client_counts in counts:
            top_two = sum(sorted(client_counts, reverse=True)[:2])
            assert top_two / sum(client_counts) >= 0.5


def test_save_load_iid_roundtrip(tmp_path) -> None:
    partition = partition_iid(100, num_clients=4, seed=0)
    labels = np.repeat(np.arange(10), 10)
    path = tmp_path / partition_filename("iid", 4, 0)

    saved = save_partition(partition, path, labels=labels)
    assert saved == path

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["mode"] == "iid"
    assert payload["num_clients"] == 4
    assert payload["seed"] == 0
    assert payload["shards_per_client"] is None
    assert payload["total_samples"] == 100
    assert payload["client_sizes"] == [25, 25, 25, 25]
    assert len(payload["class_counts"]) == 4

    loaded = load_partition(path)
    assert loaded.mode == "iid"
    assert loaded.num_clients == 4
    assert loaded.seed == 0
    assert loaded.indices == partition.indices


def test_save_load_shard_roundtrip(tmp_path) -> None:
    labels = np.array([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10)
    partition = partition_shard(labels, num_clients=2, seed=0)
    path = tmp_path / partition_filename("shard", 2, 0)

    save_partition(partition, path, labels=labels)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["shards_per_client"] == 2

    loaded = load_partition(path)
    assert loaded.mode == "shard"
    assert loaded.shards_per_client == 2
    assert loaded.indices == partition.indices


def test_load_partition_rejects_bad_client_sizes(tmp_path) -> None:
    partition = partition_iid(100, num_clients=4, seed=0)
    path = tmp_path / "bad_partition.json"
    save_partition(partition, path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["client_sizes"][0] += 1
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        load_partition(path)


def test_prepare_partitions(tmp_path) -> None:
    paths = prepare_partitions(
        data_root=PROJECT_ROOT / "data",
        output_root=tmp_path,
        seeds=(0,),
        client_counts=(5,),
        non_iid_client_counts=(10,),
        shards_per_client=2,
    )

    assert {path.name for path in paths} == {
        "K5_iid_seed0.json",
        "K10_shard_seed0.json",
    }
    for path in paths:
        partition = load_partition(path)
        validate_partition(partition, num_samples=60000)
        assert partition.total_samples == 60000
