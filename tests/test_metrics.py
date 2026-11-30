"""Tests for evaluation metrics."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.metrics import EvalResult, evaluate


def test_evaluate_perfect_classifier() -> None:
    inputs = torch.eye(4)
    targets = torch.arange(4)
    model = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(4))

    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
    result = evaluate(model, loader, torch.device("cpu"))

    assert isinstance(result, EvalResult)
    assert result.n_samples == 4
    assert result.accuracy == 1.0
    assert result.loss > 0.0


def test_evaluate_rejects_empty_dataset() -> None:
    model = nn.Linear(4, 4)
    loader = DataLoader(
        TensorDataset(torch.empty(0, 4), torch.empty(0, dtype=torch.long)),
        batch_size=2,
    )
    with pytest.raises(ValueError):
        evaluate(model, loader, torch.device("cpu"))
