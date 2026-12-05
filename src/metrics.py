"""Evaluation metrics for classification models."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class EvalResult:
    """Loss and top-1 accuracy over a dataset."""

    loss: float
    accuracy: float
    n_samples: int


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    criterion: nn.Module | None = None,
) -> EvalResult:
    """Evaluate a model on ``loader`` without updating parameters.

    The returned loss is the sample-weighted mean cross-entropy across all
    batches, so the last (possibly smaller) batch does not dominate.
    """
    device = torch.device(device)
    criterion = criterion or nn.CrossEntropyLoss()

    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += batch_size

    if total == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    return EvalResult(
        loss=total_loss / total,
        accuracy=correct / total,
        n_samples=total,
    )


def per_class_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    num_classes: int,
) -> dict[int, dict[str, float | int]]:
    """Return per-class correct counts and accuracies on ``loader``.

    Classes with no samples in ``loader`` are reported with ``total=0`` and
    ``accuracy=0.0``; the caller can treat that as undefined rather than as a
    real zero-accuracy measurement.
    """
    if num_classes < 1:
        raise ValueError("num_classes must be positive.")

    device = torch.device(device)
    correct = torch.zeros(num_classes, dtype=torch.long)
    total = torch.zeros(num_classes, dtype=torch.long)

    model.eval()
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            predictions = model(inputs).argmax(dim=1)

            for class_id in range(num_classes):
                mask = targets == class_id
                total[class_id] += int(mask.sum().item())
                correct[class_id] += int(
                    (predictions[mask] == class_id).sum().item()
                )

    if int(total.sum().item()) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    results: dict[int, dict[str, float | int]] = {}
    for class_id in range(num_classes):
        n_total = int(total[class_id].item())
        n_correct = int(correct[class_id].item())
        results[class_id] = {
            "correct": n_correct,
            "total": n_total,
            "accuracy": n_correct / n_total if n_total else 0.0,
        }
    return results
