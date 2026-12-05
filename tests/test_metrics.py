"""Tests for evaluation metrics."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.metrics import EvalResult, evaluate, per_class_accuracy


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


def test_per_class_accuracy_perfect_classifier() -> None:
    inputs = torch.eye(4)
    targets = torch.arange(4)
    model = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(4))

    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
    results = per_class_accuracy(model, loader, torch.device("cpu"), 4)

    assert set(results) == {0, 1, 2, 3}
    for class_id in range(4):
        assert results[class_id]["correct"] == 1
        assert results[class_id]["total"] == 1
        assert results[class_id]["accuracy"] == 1.0


def test_per_class_accuracy_reports_missing_class() -> None:
    inputs = torch.eye(4)[:2]
    targets = torch.zeros(2, dtype=torch.long)
    model = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        model.weight.zero_()

    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
    results = per_class_accuracy(model, loader, torch.device("cpu"), 4)

    assert results[0]["total"] == 2
    assert results[1]["total"] == 0
    assert results[1]["accuracy"] == 0.0


def test_evaluate_rejects_empty_dataset() -> None:
    model = nn.Linear(4, 4)
    loader = DataLoader(
        TensorDataset(torch.empty(0, 4), torch.empty(0, dtype=torch.long)),
        batch_size=2,
    )
    with pytest.raises(ValueError):
        evaluate(model, loader, torch.device("cpu"))
