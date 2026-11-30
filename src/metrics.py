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
