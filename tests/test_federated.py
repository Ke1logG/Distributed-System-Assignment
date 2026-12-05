"""Tests for the federated communication-round loop."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from src.config import Config
from src.data import partition_iid
from src.federated import (
    FL_CSV_FIELDS,
    PER_CLASS_CSV_FIELDS,
    run_federated,
)


def test_run_federated_two_clients_two_rounds(tmp_path) -> None:
    torch.manual_seed(0)
    train_set = TensorDataset(
        torch.randn(40, 4),
        torch.randint(0, 2, (40,)),
    )
    test_set = TensorDataset(
        torch.randn(20, 4),
        torch.randint(0, 2, (20,)),
    )
    partition = partition_iid(40, num_clients=2, seed=0)

    config = Config(
        exp="fl",
        seeds=(0,),
        data_root=tmp_path / "data",
        output_root=tmp_path / "results",
        device="cpu",
        num_clients=2,
        rounds=2,
        local_epochs=1,
        batch_size=8,
        eval_batch_size=10,
        lr=0.05,
        train_epochs=1,
        input_dim=4,
        hidden_dims=(8,),
        num_classes=2,
        num_workers=0,
    )

    result = run_federated(
        config,
        seed=0,
        partition=partition,
        train_set=train_set,
        test_set=test_set,
    )

    assert result["rounds"] == 2
    assert result["K"] == 2
    assert result["partition"] == "iid"
    assert 0.0 <= result["final_test_acc"] <= 1.0
    assert result["comm_bytes_total"] > 0
    assert result["n_params"] > 0

    csv_path = Path(result["csv_path"])
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    assert set(FL_CSV_FIELDS).issubset(rows[0].keys())
    assert [int(row["round"]) for row in rows] == [1, 2]
    assert all(float(row["test_acc"]) >= 0.0 for row in rows)
    assert (
        tmp_path / "results" / "configs" / "fl_K2_iid_seed0.json"
    ).exists()

    per_class_path = Path(result["per_class_path"])
    assert per_class_path.exists()
    with per_class_path.open("r", encoding="utf-8", newline="") as handle:
        per_class_rows = list(csv.DictReader(handle))
    assert len(per_class_rows) == 2
    assert set(PER_CLASS_CSV_FIELDS).issubset(per_class_rows[0].keys())
    assert {int(row["class_id"]) for row in per_class_rows} == {0, 1}
    assert sum(int(row["total"]) for row in per_class_rows) == 20
