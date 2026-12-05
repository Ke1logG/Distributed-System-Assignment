"""Plotting utilities for partitions and experiment results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .data import load_partition
from .utils import PROJECT_ROOT, ensure_dir


def _validate_counts(
    class_counts: Sequence[Sequence[int]] | np.ndarray,
    num_classes: int | None = None,
) -> np.ndarray:
    counts = np.asarray(class_counts, dtype=np.int64)
    if counts.ndim != 2:
        raise ValueError("class_counts must be a 2-D array [clients, classes].")
    if counts.shape[0] == 0 or counts.shape[1] == 0:
        raise ValueError("class_counts must not be empty.")
    if num_classes is not None and counts.shape[1] != num_classes:
        raise ValueError(
            f"Expected {num_classes} classes, got {counts.shape[1]}."
        )
    if (counts < 0).any():
        raise ValueError("class_counts must be non-negative.")
    return counts


def _class_colors(num_classes: int) -> np.ndarray:
    cmap = matplotlib.colormaps["tab10"]
    positions = (
        np.arange(num_classes)
        if num_classes <= 10
        else np.linspace(0.0, 1.0, num_classes)
    )
    return cmap(positions)


def _draw_stacked(
    ax: plt.Axes,
    counts: np.ndarray,
    title: str,
    colors: np.ndarray,
) -> None:
    num_clients, num_classes = counts.shape
    x = np.arange(num_clients)
    bottom = np.zeros(num_clients, dtype=np.int64)

    for class_id in range(num_classes):
        values = counts[:, class_id]
        ax.bar(
            x,
            values,
            bottom=bottom,
            width=0.85,
            color=colors[class_id],
            label=str(class_id),
        )
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels([str(client) for client in range(num_clients)], fontsize=8)
    ax.set_xlabel("Client")
    ax.set_ylabel("Samples")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)


def plot_label_distribution(
    class_counts: Sequence[Sequence[int]] | np.ndarray,
    output_path: str | Path,
    title: str,
    num_classes: int | None = None,
    figsize: tuple[float, float] = (10.0, 4.5),
) -> Path:
    """Plot a stacked bar chart of class counts for every client."""
    counts = _validate_counts(class_counts, num_classes)
    if num_classes is None:
        num_classes = counts.shape[1]

    colors = _class_colors(num_classes)
    fig, ax = plt.subplots(figsize=figsize)
    _draw_stacked(ax, counts, title, colors)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        labels,
        title="Digit",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        fontsize=8,
        title_fontsize=8,
    )
    fig.tight_layout()

    output = Path(output_path).expanduser()
    ensure_dir(output.parent)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_partition_grid(
    items: Sequence[tuple[str, Sequence[Sequence[int]] | np.ndarray]],
    output_path: str | Path,
    ncols: int = 2,
    num_classes: int | None = None,
    figsize: tuple[float, float] = (14.0, 8.0),
) -> Path:
    """Plot several partitions in one figure with a shared digit legend."""
    if not items:
        raise ValueError("items must not be empty.")

    validated: list[tuple[str, np.ndarray]] = []
    inferred_classes = num_classes
    for title, counts in items:
        array = _validate_counts(counts, inferred_classes)
        if inferred_classes is None:
            inferred_classes = array.shape[1]
        elif array.shape[1] != inferred_classes:
            raise ValueError("All panels must have the same number of classes.")
        validated.append((title, array))

    assert inferred_classes is not None
    colors = _class_colors(inferred_classes)
    n_items = len(validated)
    ncols = min(ncols, n_items)
    nrows = (n_items + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    for ax, (title, counts) in zip(axes.flat, validated):
        _draw_stacked(ax, counts, title, colors)
    for ax in axes.flat[n_items:]:
        ax.axis("off")

    handles = [
        Patch(facecolor=colors[class_id], label=str(class_id))
        for class_id in range(inferred_classes)
    ]
    fig.legend(
        handles=handles,
        title="Digit",
        loc="lower center",
        ncol=min(inferred_classes, 10),
        bbox_to_anchor=(0.5, -0.01),
        frameon=False,
        fontsize=8,
        title_fontsize=8,
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))

    output = Path(output_path).expanduser()
    ensure_dir(output.parent)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


CENTRAL_METRICS = ("train_loss", "test_loss", "train_acc", "test_acc")


def _read_central_csv(
    path: str | Path,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} contains no epochs.")

    missing = [name for name in CENTRAL_METRICS if name not in rows[0]]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    epochs = np.array([int(row["epoch"]) for row in rows], dtype=np.int64)
    series = {
        name: np.array([float(row[name]) for row in rows], dtype=float)
        for name in CENTRAL_METRICS
    }
    return epochs, series


def plot_centralized_curves(
    metrics_dir: str | Path,
    output_path: str | Path,
    seeds: Sequence[int] = (0, 1, 2),
    figsize: tuple[float, float] = (12.0, 8.0),
) -> Path:
    """Plot centralized train/test loss and accuracy curves across seeds."""
    metrics_root = Path(metrics_dir).expanduser()
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds:
        raise ValueError("At least one seed is required.")

    epochs_reference: np.ndarray | None = None
    stacked: dict[str, list[np.ndarray]] = {name: [] for name in CENTRAL_METRICS}

    for seed in seeds:
        path = metrics_root / f"central_seed{seed}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run `python main.py --exp central` first."
            )
        epochs, series = _read_central_csv(path)
        if epochs_reference is None:
            epochs_reference = epochs
        elif not np.array_equal(epochs_reference, epochs):
            raise ValueError("All seeds must have the same epoch sequence.")
        for name in CENTRAL_METRICS:
            stacked[name].append(series[name])

    assert epochs_reference is not None
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)
    panels = [
        ("train_loss", "Train loss"),
        ("test_loss", "Test loss"),
        ("train_acc", "Train accuracy"),
        ("test_acc", "Test accuracy"),
    ]

    for ax, (name, label) in zip(axes.flat, panels):
        values = np.stack(stacked[name], axis=0)
        mean = values.mean(axis=0)
        std = values.std(axis=0)

        for seed, seed_values in zip(seeds, values):
            ax.plot(
                epochs_reference,
                seed_values,
                color="gray",
                alpha=0.25,
                linewidth=0.8,
                label=f"seed {seed}",
            )
        ax.plot(epochs_reference, mean, color="tab:blue", linewidth=1.8, label="mean")
        if len(seeds) > 1:
            ax.fill_between(
                epochs_reference,
                mean - std,
                mean + std,
                color="tab:blue",
                alpha=0.2,
                label="±1 std",
            )

        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if "acc" in name:
            ax.set_ylim(0.0, 1.0)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    # Keep one "mean" and one "±1 std" entry rather than one per seed.
    keep = [
        (handle, label)
        for handle, label in zip(handles, labels)
        if label in {"mean", "±1 std"}
    ]
    if keep:
        fig.legend(
            [item[0] for item in keep],
            [item[1] for item in keep],
            loc="lower center",
            ncol=2,
            bbox_to_anchor=(0.5, -0.01),
            frameon=False,
        )
    fig.suptitle(
        f"Centralized baseline: mean ± std over {len(seeds)} seed(s)"
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.96))

    output = Path(output_path).expanduser()
    ensure_dir(output.parent)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def _read_fl_csv(
    path: str | Path,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} contains no rounds.")

    missing = [
        name
        for name in ("round", "train_loss", "test_loss", "train_acc", "test_acc")
        if name not in rows[0]
    ]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    rounds = np.array([int(row["round"]) for row in rows], dtype=np.int64)
    series = {
        name: np.array([float(row[name]) for row in rows], dtype=float)
        for name in CENTRAL_METRICS
    }
    return rounds, series


def plot_fl_vs_central(
    fl_csv: str | Path,
    metrics_dir: str | Path,
    output_path: str | Path,
    seeds: Sequence[int] = (0, 1, 2),
    figsize: tuple[float, float] = (12.0, 8.0),
    fl_label: str = "FL (K=10, IID)",
    title: str = "FL (K=10, IID) vs centralized baseline",
) -> dict[str, float | int | Path]:
    """Plot one FL run against the mean ± std of centralized seeds."""
    fl_path = Path(fl_csv).expanduser()
    if not fl_path.exists():
        raise FileNotFoundError(
            f"Missing {fl_path}. Run `python main.py --exp fl` first."
        )
    fl_rounds, fl_series = _read_fl_csv(fl_path)

    metrics_root = Path(metrics_dir).expanduser()
    seeds = tuple(int(seed) for seed in seeds)
    central_epochs: np.ndarray | None = None
    central_stacked: dict[str, list[np.ndarray]] = {
        name: [] for name in CENTRAL_METRICS
    }
    for seed in seeds:
        path = metrics_root / f"central_seed{seed}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing centralized CSV: {path}")
        epochs, series = _read_central_csv(path)
        if central_epochs is None:
            central_epochs = epochs
        elif not np.array_equal(central_epochs, epochs):
            raise ValueError("All centralized seeds must have the same epochs.")
        for name in CENTRAL_METRICS:
            central_stacked[name].append(series[name])

    assert central_epochs is not None
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=False)
    panels = [
        ("train_loss", "Train loss"),
        ("test_loss", "Test loss"),
        ("train_acc", "Train accuracy"),
        ("test_acc", "Test accuracy"),
    ]

    for ax, (name, label) in zip(axes.flat, panels):
        for seed, series in zip(seeds, central_stacked[name]):
            ax.plot(
                central_epochs,
                series,
                color="gray",
                alpha=0.2,
                linewidth=0.8,
                label=f"central seed {seed}",
            )

        central_values = np.stack(central_stacked[name], axis=0)
        central_mean = central_values.mean(axis=0)
        central_std = central_values.std(axis=0)
        ax.plot(
            central_epochs,
            central_mean,
            color="tab:blue",
            linewidth=1.6,
            label="central mean",
        )
        if len(seeds) > 1:
            ax.fill_between(
                central_epochs,
                central_mean - central_std,
                central_mean + central_std,
                color="tab:blue",
                alpha=0.15,
                label="central ±1 std",
            )

        ax.plot(
            fl_rounds,
            fl_series[name],
            color="tab:orange",
            linewidth=1.8,
            marker="o",
            markersize=3,
            label=fl_label,
        )
        ax.set_title(label)
        ax.set_xlabel("Communication round / centralized epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if "acc" in name:
            ax.set_ylim(0.0, 1.0)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    keep_labels = {"central mean", "central ±1 std", fl_label}
    keep = [
        (handle, label)
        for handle, label in zip(handles, labels)
        if label in keep_labels
    ]
    fig.legend(
        [item[0] for item in keep],
        [item[1] for item in keep],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.01),
        frameon=False,
    )
    fig.suptitle(title)
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.96))

    output = Path(output_path).expanduser()
    ensure_dir(output.parent)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    central_final = float(
        np.stack(central_stacked["test_acc"], axis=0).mean(axis=0)[-1]
    )
    fl_final = float(fl_series["test_acc"][-1])
    return {
        "output_path": output,
        "fl_final_test_acc": fl_final,
        "central_final_test_acc": central_final,
        "gap": central_final - fl_final,
        "fl_rounds": int(fl_rounds.size),
        "central_epochs": int(central_epochs.size),
    }


FL_PANELS = [
    ("train_loss", "Train loss"),
    ("test_loss", "Test loss"),
    ("train_acc", "Train accuracy"),
    ("test_acc", "Test accuracy"),
]

# Okabe-Ito colour-blind-safe categorical palette. The first three colours pass
# the lightness, chroma, CVD-separation and contrast checks on a light surface.
FL_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9")


def _load_fl_group(
    paths: Sequence[str | Path],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load several FL runs with the same round sequence."""
    if not paths:
        raise ValueError("Each group needs at least one FL CSV.")

    rounds_reference: np.ndarray | None = None
    stacked: dict[str, list[np.ndarray]] = {name: [] for name, _ in FL_PANELS}

    for path in paths:
        path = Path(path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Missing FL CSV: {path}")
        rounds, series = _read_fl_csv(path)
        if rounds_reference is None:
            rounds_reference = rounds
        elif not np.array_equal(rounds_reference, rounds):
            raise ValueError("All runs in a group must have the same rounds.")

        for name, _ in FL_PANELS:
            stacked[name].append(series[name])

    assert rounds_reference is not None
    return rounds_reference, {
        name: np.stack(values, axis=0) for name, values in stacked.items()
    }


def plot_fl_group_curves(
    groups: Sequence[tuple[str, Sequence[str | Path]]],
    output_path: str | Path,
    xlabel: str = "Communication round",
    title: str = "Federated learning curves",
    figsize: tuple[float, float] = (12.0, 8.0),
) -> Path:
    """Plot mean ± std train/test loss and accuracy for several FL groups.

    ``groups`` is a sequence of ``(label, csv_paths)`` pairs. Each CSV path is
    one seed; the mean and standard deviation are computed across seeds. All
    runs must use the same round sequence so the curves share an x-axis.
    """
    if not groups:
        raise ValueError("groups must not be empty.")
    if len(groups) > len(FL_COLORS):
        raise ValueError(
            f"At most {len(FL_COLORS)} groups can be plotted with distinct colours."
        )

    loaded: list[
        tuple[str, np.ndarray, dict[str, np.ndarray]]
    ] = []
    rounds_reference: np.ndarray | None = None

    for label, paths in groups:
        rounds, stacked = _load_fl_group(paths)
        if rounds_reference is None:
            rounds_reference = rounds
        elif not np.array_equal(rounds_reference, rounds):
            raise ValueError("All groups must have the same rounds.")
        loaded.append((label, rounds, stacked))

    assert rounds_reference is not None
    colors = FL_COLORS[: len(loaded)]
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)

    for ax, (name, panel_label) in zip(axes.flat, FL_PANELS):
        for (label, _, stacked), color in zip(loaded, colors):
            values = stacked[name]
            mean = values.mean(axis=0)
            std = values.std(axis=0)
            ax.plot(
                rounds_reference,
                mean,
                color=color,
                linewidth=1.8,
                marker="o",
                markersize=3,
                label=label,
            )
            if values.shape[0] > 1:
                ax.fill_between(
                    rounds_reference,
                    mean - std,
                    mean + std,
                    color=color,
                    alpha=0.15,
                    linewidth=0,
                )

        ax.set_title(panel_label)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(panel_label)
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if "acc" in name:
            ax.set_ylim(0.0, 1.0)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(len(loaded), 4),
        bbox_to_anchor=(0.5, -0.01),
        frameon=False,
    )
    fig.suptitle(title)
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.96))

    output = Path(output_path).expanduser()
    ensure_dir(output.parent)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_exp1_curves(
    metrics_dir: str | Path,
    output_path: str | Path,
    client_counts: Sequence[int] = (5, 10, 20),
    seeds: Sequence[int] = (0, 1, 2),
    figsize: tuple[float, float] = (12.0, 8.0),
) -> Path:
    """Plot experiment 1: IID FedAvg for several client counts."""
    metrics_root = Path(metrics_dir).expanduser()
    client_counts = tuple(int(k) for k in client_counts)
    seeds = tuple(int(seed) for seed in seeds)
    if not client_counts:
        raise ValueError("client_counts must not be empty.")
    if not seeds:
        raise ValueError("At least one seed is required.")

    groups = [
        (
            f"K={K}",
            [metrics_root / f"fl_K{K}_iid_seed{seed}.csv" for seed in seeds],
        )
        for K in client_counts
    ]
    return plot_fl_group_curves(
        groups,
        output_path,
        title=(
            "Experiment 1: IID FedAvg with "
            f"{len(seeds)} seed(s), mean ± std"
        ),
        figsize=figsize,
    )


def plot_exp2_curves(
    metrics_dir: str | Path,
    output_path: str | Path,
    num_clients: int = 10,
    seeds: Sequence[int] = (0, 1, 2),
    figsize: tuple[float, float] = (12.0, 8.0),
) -> Path:
    """Plot experiment 2: IID versus non-IID FedAvg at one client count."""
    metrics_root = Path(metrics_dir).expanduser()
    num_clients = int(num_clients)
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds:
        raise ValueError("At least one seed is required.")

    groups = [
        (
            "IID",
            [
                metrics_root / f"fl_K{num_clients}_iid_seed{seed}.csv"
                for seed in seeds
            ],
        ),
        (
            "Non-IID (2-shard)",
            [
                metrics_root / f"fl_K{num_clients}_shard_seed{seed}.csv"
                for seed in seeds
            ],
        ),
    ]
    return plot_fl_group_curves(
        groups,
        output_path,
        title=(
            f"Experiment 2: IID vs non-IID at K={num_clients}, "
            f"{len(seeds)} seed(s), mean ± std"
        ),
        figsize=figsize,
    )


def _read_per_class_csv(
    path: str | Path,
    num_classes: int,
) -> np.ndarray:
    """Read one ``*_per_class.csv`` file into an accuracy array."""
    with Path(path).expanduser().open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} contains no per-class rows.")
    missing = [name for name in ("class_id", "accuracy") if name not in rows[0]]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    accuracies = np.full(num_classes, np.nan, dtype=float)
    for row in rows:
        class_id = int(row["class_id"])
        if not 0 <= class_id < num_classes:
            raise ValueError(f"class_id {class_id} outside 0..{num_classes - 1}.")
        accuracies[class_id] = float(row["accuracy"])
    if np.isnan(accuracies).any():
        raise ValueError(f"{path} does not contain all {num_classes} classes.")
    return accuracies


def plot_per_class_accuracy(
    groups: Sequence[tuple[str, Sequence[str | Path]]],
    output_path: str | Path,
    num_classes: int = 10,
    title: str = "Per-class test accuracy",
    figsize: tuple[float, float] = (10.0, 5.0),
) -> Path:
    """Plot grouped per-class test accuracy with mean ± std across seeds."""
    if not groups:
        raise ValueError("groups must not be empty.")
    if len(groups) > len(FL_COLORS):
        raise ValueError(
            f"At most {len(FL_COLORS)} groups can be plotted with distinct colours."
        )

    loaded: list[tuple[str, np.ndarray, np.ndarray]] = []
    has_multiple_seeds = False
    for label, paths in groups:
        if not paths:
            raise ValueError(f"Group {label!r} has no per-class CSVs.")
        values = np.stack(
            [_read_per_class_csv(path, num_classes) for path in paths],
            axis=0,
        )
        has_multiple_seeds = has_multiple_seeds or values.shape[0] > 1
        loaded.append((label, values.mean(axis=0), values.std(axis=0)))

    x = np.arange(num_classes)
    width = 0.8 / len(loaded)
    fig, ax = plt.subplots(figsize=figsize)

    for index, ((label, mean, std), color) in enumerate(zip(loaded, FL_COLORS)):
        offset = (index - (len(loaded) - 1) / 2) * width
        ax.bar(
            x + offset,
            mean,
            width=width * 0.92,
            color=color,
            label=label,
            yerr=std if has_multiple_seeds else None,
            capsize=2,
            error_kw={"elinewidth": 0.8, "ecolor": "#444444"},
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(class_id) for class_id in range(num_classes)])
    ax.set_xlabel("Digit")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()

    output = Path(output_path).expanduser()
    ensure_dir(output.parent)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_exp2_per_class(
    metrics_dir: str | Path,
    output_path: str | Path,
    num_clients: int = 10,
    seeds: Sequence[int] = (0, 1, 2),
    num_classes: int = 10,
    include_iid: bool = True,
    iid_metrics_dir: str | Path | None = None,
    figsize: tuple[float, float] = (10.0, 5.0),
) -> Path:
    """Plot experiment 2 per-class accuracy: IID vs non-IID.

    ``iid_metrics_dir`` allows the IID reference to live in another results
    directory (for example when per-class metrics were added after the main
    experiment was already run).
    """
    metrics_root = Path(metrics_dir).expanduser()
    iid_root = (
        Path(iid_metrics_dir).expanduser()
        if iid_metrics_dir is not None
        else metrics_root
    )
    num_clients = int(num_clients)
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds:
        raise ValueError("At least one seed is required.")

    group_specs: list[tuple[str, Path, str]] = []
    if include_iid:
        group_specs.append(("IID", iid_root, "iid"))
    group_specs.append(("Non-IID (2-shard)", metrics_root, "shard"))

    groups = [
        (
            label,
            [
                root
                / f"fl_K{num_clients}_{partition}_seed{seed}_per_class.csv"
                for seed in seeds
            ],
        )
        for label, root, partition in group_specs
    ]
    return plot_per_class_accuracy(
        groups,
        output_path,
        num_classes=num_classes,
        title=(
            f"Experiment 2: per-class test accuracy at K={num_clients} "
            f"({len(seeds)} seed(s), mean ± std)"
        ),
        figsize=figsize,
    )


def _load_class_counts(path: str | Path, num_classes: int = 10) -> np.ndarray:
    """Load and validate cached class counts from a partition JSON."""
    partition = load_partition(path)
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    class_counts = payload.get("class_counts")
    if class_counts is None:
        raise ValueError(
            f"{path} has no class_counts; regenerate it with "
            "save_partition(..., labels=...)."
        )

    counts = _validate_counts(class_counts, num_classes)
    if counts.shape[0] != partition.num_clients:
        raise ValueError("class_counts does not match num_clients.")
    if not np.array_equal(counts.sum(axis=1), np.asarray(partition.sizes)):
        raise ValueError("class_counts do not sum to client sizes.")
    return counts


def plot_partition_files(
    partition_dir: str | Path,
    figure_dir: str | Path,
    seed: int = 0,
    num_classes: int = 10,
) -> dict[str, Path]:
    """Create individual and combined distribution figures from cached JSONs."""
    partition_root = Path(partition_dir).expanduser()
    figure_root = ensure_dir(Path(figure_dir).expanduser())

    specs = [
        ("iid_k5", f"K5_iid_seed{seed}.json", "IID, K=5", "partition_iid_K5.png"),
        ("iid_k10", f"K10_iid_seed{seed}.json", "IID, K=10", "partition_iid_K10.png"),
        ("iid_k20", f"K20_iid_seed{seed}.json", "IID, K=20", "partition_iid_K20.png"),
        (
            "noniid_k10",
            f"K10_shard_seed{seed}.json",
            "Non-IID (2-shard), K=10",
            "partition_noniid_K10.png",
        ),
    ]

    outputs: dict[str, Path] = {}
    grid_items: list[tuple[str, np.ndarray]] = []

    for key, filename, title, out_name in specs:
        path = partition_root / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run `python -m src.data --prepare` first."
            )
        counts = _load_class_counts(path, num_classes=num_classes)
        output = figure_root / out_name
        plot_label_distribution(
            counts,
            output,
            title=title,
            num_classes=num_classes,
        )
        outputs[key] = output
        grid_items.append((title, counts))

    combined = figure_root / "partition_distributions.png"
    plot_partition_grid(
        grid_items,
        combined,
        num_classes=num_classes,
    )
    outputs["combined"] = combined
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot partition distributions or centralized curves."
    )
    parser.add_argument(
        "--central",
        action="store_true",
        help="Plot centralized curves instead of partition distributions.",
    )
    parser.add_argument(
        "--fl-vs-central",
        action="store_true",
        help="Plot one FL run against the centralized mean.",
    )
    parser.add_argument(
        "--exp1",
        action="store_true",
        help="Plot experiment 1 curves (IID, K=5/10/20).",
    )
    parser.add_argument(
        "--exp2",
        action="store_true",
        help="Plot experiment 2 curves (IID vs non-IID, K=10).",
    )
    parser.add_argument(
        "--exp2-per-class",
        action="store_true",
        help="Plot experiment 2 per-class accuracy (needs *_per_class.csv).",
    )
    parser.add_argument(
        "--no-iid",
        action="store_true",
        help="For --exp2-per-class, plot only the non-IID group.",
    )
    parser.add_argument(
        "--iid-metrics",
        default=None,
        help="Optional metrics directory for the IID per-class reference.",
    )
    parser.add_argument(
        "--client-counts",
        type=int,
        nargs="+",
        default=(5, 10, 20),
        help="Client counts shown by --exp1.",
    )
    parser.add_argument(
        "--clients",
        type=int,
        default=10,
        help="Number of clients shown by --exp2.",
    )
    parser.add_argument(
        "--fl",
        default=str(PROJECT_ROOT / "results" / "metrics" / "fl_K10_iid_seed0.csv"),
        help="FL CSV used by --fl-vs-central.",
    )
    parser.add_argument(
        "--partitions",
        default=str(PROJECT_ROOT / "results" / "partitions"),
        help="Directory containing partition JSON files.",
    )
    parser.add_argument(
        "--metrics",
        default=str(PROJECT_ROOT / "results" / "metrics"),
        help="Directory containing centralized metrics CSV files.",
    )
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "results" / "figures"),
        help="Directory for generated figures.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Partition seed to plot.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=(0, 1, 2),
        help="Seeds used for centralized curves.",
    )
    parser.add_argument("--num-classes", type=int, default=10, help="Number of classes.")
    args = parser.parse_args(argv)

    if args.exp1:
        output = plot_exp1_curves(
            metrics_dir=args.metrics,
            output_path=Path(args.out) / "exp1_curves.png",
            client_counts=args.client_counts,
            seeds=args.seeds,
        )
        print(f"exp1_curves: {output}")
        return 0

    if args.exp2:
        output = plot_exp2_curves(
            metrics_dir=args.metrics,
            output_path=Path(args.out) / "exp2_curves.png",
            num_clients=args.clients,
            seeds=args.seeds,
        )
        print(f"exp2_curves: {output}")
        return 0

    if args.exp2_per_class:
        output = plot_exp2_per_class(
            metrics_dir=args.metrics,
            output_path=Path(args.out) / "exp2_per_class.png",
            num_clients=args.clients,
            seeds=args.seeds,
            include_iid=not args.no_iid,
            iid_metrics_dir=args.iid_metrics,
        )
        print(f"exp2_per_class: {output}")
        return 0

    if args.fl_vs_central:
        summary = plot_fl_vs_central(
            fl_csv=args.fl,
            metrics_dir=args.metrics,
            output_path=Path(args.out) / "fl_vs_central_iid.png",
            seeds=args.seeds,
        )
        print(f"fl_vs_central: {summary['output_path']}")
        print(
            "fl_final_test_acc="
            f"{summary['fl_final_test_acc']:.4f} "
            "central_final_test_acc="
            f"{summary['central_final_test_acc']:.4f} "
            f"gap={summary['gap']:+.4f}"
        )
        return 0

    if args.central:
        output = plot_centralized_curves(
            metrics_dir=args.metrics,
            output_path=Path(args.out) / "central_curves.png",
            seeds=args.seeds,
        )
        print(f"central_curves: {output}")
        return 0

    outputs = plot_partition_files(
        partition_dir=args.partitions,
        figure_dir=args.out,
        seed=args.seed,
        num_classes=args.num_classes,
    )
    for key, path in outputs.items():
        print(f"{key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
