"""Plotting utilities for partitions and experiment results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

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
        description="Plot cached client label distributions."
    )
    parser.add_argument(
        "--partitions",
        default=str(PROJECT_ROOT / "results" / "partitions"),
        help="Directory containing partition JSON files.",
    )
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "results" / "figures"),
        help="Directory for generated figures.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Partition seed to plot.")
    parser.add_argument("--num-classes", type=int, default=10, help="Number of classes.")
    args = parser.parse_args(argv)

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
