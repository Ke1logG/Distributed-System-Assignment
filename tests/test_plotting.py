"""Tests for the partition-distribution plotting helpers."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from src.data import partition_iid, partition_shard, save_partition
from src.plotting import (
    plot_centralized_curves,
    plot_label_distribution,
    plot_partition_files,
    plot_partition_grid,
)


def test_plot_label_distribution(tmp_path) -> None:
    counts = np.array([[10, 0, 5], [0, 10, 5]])
    output = tmp_path / "distribution.png"

    result = plot_label_distribution(
        counts,
        output,
        title="Synthetic partition",
        num_classes=3,
    )

    assert result == output
    assert output.exists()
    assert output.stat().st_size > 1000


def test_plot_partition_grid(tmp_path) -> None:
    items = [
        ("A", np.array([[10, 0], [0, 10]])),
        ("B", np.array([[5, 5], [5, 5]])),
    ]
    output = tmp_path / "grid.png"

    result = plot_partition_grid(items, output, ncols=2, num_classes=2)

    assert result == output
    assert output.exists()
    assert output.stat().st_size > 1000


def test_plot_label_distribution_rejects_bad_shape(tmp_path) -> None:
    with pytest.raises(ValueError):
        plot_label_distribution(
            np.array([1, 2, 3]),
            tmp_path / "bad.png",
            title="Bad",
        )


def test_plot_partition_files(tmp_path) -> None:
    # 600 samples is divisible by K=5/10/20 and by 2*K for the shard split.
    labels = np.repeat(np.arange(10), 60)
    partition_dir = tmp_path / "partitions"
    figure_dir = tmp_path / "figures"

    for num_clients in (5, 10, 20):
        partition = partition_iid(600, num_clients=num_clients, seed=0)
        save_partition(
            partition,
            partition_dir / f"K{num_clients}_iid_seed0.json",
            labels=labels,
        )

    shard = partition_shard(labels, num_clients=10, seed=0)
    save_partition(
        shard,
        partition_dir / "K10_shard_seed0.json",
        labels=labels,
    )

    outputs = plot_partition_files(partition_dir, figure_dir, seed=0)

    assert set(outputs) == {
        "iid_k5",
        "iid_k10",
        "iid_k20",
        "noniid_k10",
        "combined",
    }
    for path in outputs.values():
        assert path.exists()
        assert path.stat().st_size > 1000


def test_plot_centralized_curves(tmp_path) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    fieldnames = ["epoch", "train_loss", "train_acc", "test_loss", "test_acc"]

    for seed in (0, 1):
        path = metrics_dir / f"central_seed{seed}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for epoch in (1, 2):
                writer.writerow(
                    {
                        "epoch": epoch,
                        "train_loss": 0.5 - 0.05 * epoch,
                        "train_acc": 0.80 + 0.05 * epoch,
                        "test_loss": 0.4 - 0.05 * epoch,
                        "test_acc": 0.85 + 0.05 * epoch,
                    }
                )

    output = tmp_path / "central_curves.png"
    result = plot_centralized_curves(metrics_dir, output, seeds=(0, 1))

    assert result == output
    assert output.exists()
    assert output.stat().st_size > 1000
