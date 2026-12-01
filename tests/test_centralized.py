"""Tests for the centralized training loop."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.centralized import (
    CSV_FIELDS,
    summarize_results,
    train_centralized,
    train_one_epoch,
)
from src.config import Config
from src.utils import PROJECT_ROOT


def test_train_one_epoch_updates_parameters() -> None:
    torch.manual_seed(0)
    inputs = torch.randn(32, 4)
    targets = torch.randint(0, 2, (32,))
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=8, shuffle=True)

    model = nn.Linear(4, 2)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    criterion = nn.CrossEntropyLoss()

    loss, accuracy = train_one_epoch(
        model,
        loader,
        optimizer,
        criterion,
        torch.device("cpu"),
    )

    assert loss >= 0.0
    assert 0.0 <= accuracy <= 1.0
    after = [parameter.detach() for parameter in model.parameters()]
    assert any(not torch.equal(old, new) for old, new in zip(before, after))


def test_train_centralized_short_run(tmp_path) -> None:
    config = Config(
        exp="central",
        seeds=(0,),
        data_root=PROJECT_ROOT / "data",
        output_root=tmp_path,
        device="cpu",
        train_epochs=1,
        batch_size=128,
        eval_batch_size=1000,
        num_workers=0,
    )

    results = train_centralized(config)

    assert len(results) == 1
    result = results[0]
    assert result["epochs"] == 1

    csv_path = Path(result["csv_path"])
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert set(CSV_FIELDS).issubset(rows[0].keys())
    assert 0.0 <= float(rows[0]["test_acc"]) <= 1.0

    config_path = tmp_path / "configs" / "central_seed0.json"
    assert config_path.exists()

    summary_path = tmp_path / "metrics" / "central_summary.csv"
    assert summary_path.exists()
    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert len(summary_rows) == 1
    assert summary_rows[0]["seed"] == "0"


def test_summarize_results() -> None:
    summary = summarize_results(
        [
            {"final_test_acc": 0.97, "best_test_acc": 0.98},
            {"final_test_acc": 0.98, "best_test_acc": 0.99},
        ]
    )
    assert summary["n_seeds"] == 2
    assert summary["final_test_acc_mean"] == pytest.approx(0.975)
    assert summary["best_test_acc_mean"] == pytest.approx(0.985)
    assert summary["final_test_acc_std"] > 0.0
