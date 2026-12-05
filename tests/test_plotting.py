"""Tests for the partition-distribution plotting helpers."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from src.data import partition_iid, partition_shard, save_partition
from src.plotting import (
    plot_centralized_curves,
    plot_exp1_curves,
    plot_fl_group_curves,
    plot_fl_vs_central,
    plot_label_distribution,
    plot_partition_files,
    plot_partition_grid,
    plot_per_class_accuracy,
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


def test_plot_fl_vs_central(tmp_path) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    central_fields = ["epoch", "train_loss", "train_acc", "test_loss", "test_acc"]
    for seed, final_acc in ((0, 0.94), (1, 0.96)):
        with (metrics_dir / f"central_seed{seed}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=central_fields)
            writer.writeheader()
            writer.writerow(
                {
                    "epoch": 1,
                    "train_loss": 0.5,
                    "train_acc": 0.85,
                    "test_loss": 0.4,
                    "test_acc": final_acc - 0.01,
                }
            )
            writer.writerow(
                {
                    "epoch": 2,
                    "train_loss": 0.4,
                    "train_acc": 0.90,
                    "test_loss": 0.3,
                    "test_acc": final_acc,
                }
            )

    fl_path = tmp_path / "fl.csv"
    fl_fields = ["round", "train_loss", "train_acc", "test_loss", "test_acc"]
    with fl_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fl_fields)
        writer.writeheader()
        writer.writerow(
            {
                "round": 1,
                "train_loss": 0.6,
                "train_acc": 0.80,
                "test_loss": 0.5,
                "test_acc": 0.88,
            }
        )
        writer.writerow(
            {
                "round": 2,
                "train_loss": 0.5,
                "train_acc": 0.85,
                "test_loss": 0.4,
                "test_acc": 0.90,
            }
        )

    output = tmp_path / "fl_vs_central.png"
    summary = plot_fl_vs_central(
        fl_csv=fl_path,
        metrics_dir=metrics_dir,
        output_path=output,
        seeds=(0, 1),
    )

    assert summary["output_path"] == output
    assert output.exists()
    assert output.stat().st_size > 1000
    assert summary["fl_final_test_acc"] == pytest.approx(0.90)
    assert summary["central_final_test_acc"] == pytest.approx(0.95)


def _write_fl_curve(path, final_acc: float) -> None:
    fieldnames = ["round", "train_loss", "train_acc", "test_loss", "test_acc"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for round_id in (1, 2, 3):
            offset = 0.02 * round_id
            writer.writerow(
                {
                    "round": round_id,
                    "train_loss": 0.6 - offset,
                    "train_acc": 0.80 + offset,
                    "test_loss": 0.5 - offset,
                    "test_acc": final_acc - 0.06 + offset,
                }
            )


def test_plot_fl_group_curves(tmp_path) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    groups: list[tuple[str, list[str]]] = []
    for K, offset in ((5, 0.0), (10, -0.01)):
        paths = []
        for seed in (0, 1):
            path = metrics_dir / f"fl_K{K}_iid_seed{seed}.csv"
            _write_fl_curve(path, final_acc=0.95 + offset)
            paths.append(str(path))
        groups.append((f"K={K}", paths))

    output = tmp_path / "exp1_curves.png"
    result = plot_fl_group_curves(
        groups,
        output,
        title="Synthetic experiment 1",
    )

    assert result == output
    assert output.exists()
    assert output.stat().st_size > 1000


def _write_per_class(path, num_classes: int, base: float) -> None:
    fieldnames = ["class_id", "correct", "total", "accuracy"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for class_id in range(num_classes):
            accuracy = base - 0.01 * class_id
            writer.writerow(
                {
                    "class_id": class_id,
                    "correct": int(accuracy * 1000),
                    "total": 1000,
                    "accuracy": accuracy,
                }
            )


def test_plot_per_class_accuracy(tmp_path) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    groups: list[tuple[str, list[str]]] = []
    for label, base in (("IID", 0.99), ("Non-IID", 0.90)):
        paths = []
        for seed in (0, 1):
            path = metrics_dir / f"{label}_{seed}.csv"
            _write_per_class(path, num_classes=10, base=base - 0.001 * seed)
            paths.append(str(path))
        groups.append((label, paths))

    output = tmp_path / "per_class.png"
    result = plot_per_class_accuracy(groups, output, num_classes=10)

    assert result == output
    assert output.exists()
    assert output.stat().st_size > 1000


def test_plot_exp1_curves(tmp_path) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    for K in (5, 10):
        for seed in (0, 1):
            _write_fl_curve(
                metrics_dir / f"fl_K{K}_iid_seed{seed}.csv",
                final_acc=0.95 - 0.01 * (K == 10),
            )

    output = tmp_path / "exp1_curves.png"
    result = plot_exp1_curves(
        metrics_dir,
        output,
        client_counts=(5, 10),
        seeds=(0, 1),
    )

    assert result == output
    assert output.exists()
    assert output.stat().st_size > 1000
