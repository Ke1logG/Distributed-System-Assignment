"""Centralized MNIST baseline."""

from __future__ import annotations

import logging
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import Config
from .data import load_mnist_datasets, make_loader
from .metrics import evaluate
from .model import build_model, count_parameters
from .utils import CSVLogger, resolve_device, seed_everything

logger = logging.getLogger(__name__)

CSV_FIELDS = [
    "run_id",
    "exp",
    "seed",
    "epoch",
    "train_loss",
    "train_acc",
    "test_loss",
    "test_acc",
    "epoch_time_s",
    "cum_time_s",
    "n_train",
    "n_test",
    "lr",
    "batch_size",
    "model_params",
]

SUMMARY_FIELDS = [
    "run_id",
    "seed",
    "epochs",
    "final_train_acc",
    "final_test_acc",
    "best_test_acc",
    "csv_path",
]


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device | str,
) -> tuple[float, float]:
    """Run one training epoch and return sample-weighted loss and accuracy."""
    device = torch.device(device)
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += batch_size

    if total == 0:
        raise ValueError("Cannot train on an empty dataset.")

    return total_loss / total, correct / total


def train_one_seed(config: Config, seed: int) -> dict[str, Any]:
    """Train and evaluate the centralized baseline for one seed."""
    device = resolve_device(config.device)
    seed_everything(seed)

    model = build_model(
        input_dim=config.input_dim,
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes,
    ).to(device)
    n_params = count_parameters(model)

    train_set, test_set = load_mnist_datasets(config.data_root)
    train_loader = make_loader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        seed=seed,
        num_workers=config.num_workers,
    )
    test_loader = make_loader(
        test_set,
        batch_size=config.eval_batch_size,
        shuffle=False,
        seed=seed,
        num_workers=config.num_workers,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )

    run_id = f"central_seed{seed}"
    csv_path = config.metrics_dir / f"{run_id}.csv"
    best_test_acc = 0.0
    final_test_acc = 0.0
    final_train_acc = 0.0
    start_time = time.perf_counter()

    with CSVLogger(csv_path, CSV_FIELDS) as csv_logger:
        for epoch in range(1, config.train_epochs + 1):
            epoch_start = time.perf_counter()
            train_loss, train_acc = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
            )
            test_result = evaluate(model, test_loader, device, criterion)
            epoch_time = time.perf_counter() - epoch_start
            cumulative_time = time.perf_counter() - start_time

            final_train_acc = train_acc
            final_test_acc = test_result.accuracy
            best_test_acc = max(best_test_acc, final_test_acc)

            csv_logger.log(
                {
                    "run_id": run_id,
                    "exp": config.exp,
                    "seed": seed,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "test_loss": test_result.loss,
                    "test_acc": test_result.accuracy,
                    "epoch_time_s": epoch_time,
                    "cum_time_s": cumulative_time,
                    "n_train": len(train_set),
                    "n_test": len(test_set),
                    "lr": config.lr,
                    "batch_size": config.batch_size,
                    "model_params": n_params,
                }
            )
            logger.info(
                "seed=%d epoch=%d train_loss=%.4f train_acc=%.4f "
                "test_loss=%.4f test_acc=%.4f",
                seed,
                epoch,
                train_loss,
                train_acc,
                test_result.loss,
                test_result.accuracy,
            )

    return {
        "seed": seed,
        "csv_path": csv_path,
        "epochs": config.train_epochs,
        "final_train_acc": final_train_acc,
        "final_test_acc": final_test_acc,
        "best_test_acc": best_test_acc,
    }


def summarize_results(
    results: Sequence[dict[str, Any]],
) -> dict[str, float | int]:
    """Aggregate final/best test accuracy across seeds."""
    if not results:
        raise ValueError("No centralized results to summarise.")

    final_accuracies = [float(result["final_test_acc"]) for result in results]
    best_accuracies = [float(result["best_test_acc"]) for result in results]
    return {
        "n_seeds": len(results),
        "final_test_acc_mean": statistics.fmean(final_accuracies),
        "final_test_acc_std": (
            statistics.pstdev(final_accuracies) if len(final_accuracies) > 1 else 0.0
        ),
        "best_test_acc_mean": statistics.fmean(best_accuracies),
        "best_test_acc_std": (
            statistics.pstdev(best_accuracies) if len(best_accuracies) > 1 else 0.0
        ),
    }


def write_summary(results: Sequence[dict[str, Any]], path: str | Path) -> Path:
    """Write one row per seed to a summary CSV."""
    output_path = Path(path)
    with CSVLogger(output_path, SUMMARY_FIELDS) as csv_logger:
        for result in results:
            csv_logger.log(
                {
                    "run_id": f"central_seed{result['seed']}",
                    "seed": result["seed"],
                    "epochs": result["epochs"],
                    "final_train_acc": result["final_train_acc"],
                    "final_test_acc": result["final_test_acc"],
                    "best_test_acc": result["best_test_acc"],
                    "csv_path": str(result["csv_path"]),
                }
            )
    return output_path


def train_centralized(config: Config) -> list[dict[str, Any]]:
    """Run the centralized baseline for every configured seed."""
    config.prepare_dirs()
    config.save()

    results: list[dict[str, Any]] = []
    for seed in config.seeds:
        logger.info("Starting centralized baseline for seed=%d", seed)
        results.append(train_one_seed(config, seed))

    summary_path = write_summary(
        results,
        config.metrics_dir / "central_summary.csv",
    )
    logger.info("Wrote summary to %s", summary_path)
    return results
