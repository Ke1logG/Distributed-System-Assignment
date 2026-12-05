"""Tests for experiment planning, reuse and summaries."""

from __future__ import annotations

import pytest

import src.experiments as experiments
from src.config import Config
from src.federated import FL_CSV_FIELDS
from src.utils import CSVLogger


def _write_fake_fl_csv(path, run_id: str, K: int, partition: str, seed: int) -> None:
    with CSVLogger(path, FL_CSV_FIELDS) as csv_logger:
        for round_id, test_acc in ((1, 0.8), (2, 0.9)):
            csv_logger.log(
                {
                    "run_id": run_id,
                    "exp": "fl",
                    "seed": seed,
                    "K": K,
                    "partition": partition,
                    "round": round_id,
                    "local_epochs": 1,
                    "batch_size": 64,
                    "lr": 0.01,
                    "train_loss": 0.5,
                    "train_acc": 0.85,
                    "test_loss": 0.4,
                    "test_acc": test_acc,
                    "round_time_s": 5.0,
                    "cum_time_s": 5.0 * round_id,
                    "comm_bytes_round": 100,
                    "comm_bytes_cum": 100 * round_id,
                    "n_params": 10,
                    "n_samples": 100,
                }
            )


def test_experiment_plans() -> None:
    config = Config(
        exp="exp1",
        seeds=(0, 1),
        client_counts=(5, 10),
        num_clients=10,
    )

    exp1 = experiments.experiment_plan(config, "exp1")
    exp2 = experiments.experiment_plan(config, "exp2")
    all_plan = experiments.experiment_plan(config, "all")

    assert len(exp1) == 4
    assert len(exp2) == 4
    assert len(all_plan) == 8
    assert {(K, seed) for K, _, seed in exp1} == {(5, 0), (5, 1), (10, 0), (10, 1)}
    assert {partition for _, partition, _ in exp2} == {"iid", "shard"}


def test_summary_row_from_csv(tmp_path) -> None:
    path = tmp_path / "fl_K5_iid_seed0.csv"
    _write_fake_fl_csv(path, "fl_K5_iid_seed0", K=5, partition="iid", seed=0)

    row = experiments.summary_row_from_csv(
        path,
        exp_label="exp1",
        K=5,
        partition="iid",
        seed=0,
        reused=True,
    )

    assert row["run_id"] == "fl_K5_iid_seed0"
    assert row["rounds"] == 2
    assert row["final_test_acc"] == pytest.approx(0.9)
    assert row["best_test_acc"] == pytest.approx(0.9)
    assert row["wall_time_s"] == pytest.approx(10.0)
    assert row["comm_bytes_total"] == 200
    assert row["n_params"] == 10
    assert row["reused"] == 1


def test_aggregate_records_mean_and_std() -> None:
    records = [
        {
            "run_id": "a",
            "exp": "exp1",
            "K": 5,
            "partition": "iid",
            "rounds": 2,
            "final_test_acc": 0.90,
            "best_test_acc": 0.92,
            "wall_time_s": 10.0,
            "comm_bytes_total": 100,
        },
        {
            "run_id": "b",
            "exp": "exp1",
            "K": 5,
            "partition": "iid",
            "rounds": 2,
            "final_test_acc": 0.94,
            "best_test_acc": 0.95,
            "wall_time_s": 12.0,
            "comm_bytes_total": 200,
        },
        {
            "run_id": "c",
            "exp": "exp1",
            "K": 10,
            "partition": "iid",
            "rounds": 2,
            "final_test_acc": 0.92,
            "best_test_acc": 0.93,
            "wall_time_s": 11.0,
            "comm_bytes_total": 300,
        },
    ]

    rows = experiments.aggregate_records(records)

    assert [(row["K"], row["n_seeds"]) for row in rows] == [(5, 2), (10, 1)]
    assert rows[0]["final_test_acc_mean"] == pytest.approx(0.92)
    assert rows[0]["final_test_acc_std"] == pytest.approx(0.02)
    assert rows[0]["comm_bytes_total_mean"] == pytest.approx(150.0)
    assert rows[1]["final_test_acc_std"] == pytest.approx(0.0)


def test_run_exp1_skips_existing_result(tmp_path, monkeypatch) -> None:
    config = Config(
        exp="exp1",
        seeds=(0,),
        client_counts=(5,),
        num_clients=5,
        output_root=tmp_path / "results",
    )
    config.prepare_dirs()
    path = experiments.fl_csv_path(config, 5, "iid", 0)
    _write_fake_fl_csv(path, "fl_K5_iid_seed0", K=5, partition="iid", seed=0)

    def must_not_run(*args, **kwargs):
        raise AssertionError("run_federated should not be called for an existing result")

    monkeypatch.setattr(experiments, "run_federated", must_not_run)

    records = experiments.run_exp1(config)

    assert len(records) == 1
    assert records[0]["reused"] == 1
    assert (config.metrics_dir / "exp1_summary.csv").exists()


def test_run_exp1_dry_run_does_not_train(tmp_path, monkeypatch) -> None:
    config = Config(
        exp="exp1",
        seeds=(0,),
        client_counts=(5,),
        num_clients=5,
        output_root=tmp_path / "results",
        dry_run=True,
    )

    def must_not_run(*args, **kwargs):
        raise AssertionError("run_federated should not be called in dry-run mode")

    monkeypatch.setattr(experiments, "run_federated", must_not_run)

    records = experiments.run_exp1(config)

    assert records == []
    assert not (config.metrics_dir / "exp1_summary.csv").exists()


def test_run_exp1_runs_missing_result(tmp_path, monkeypatch) -> None:
    config = Config(
        exp="exp1",
        seeds=(0,),
        client_counts=(5,),
        num_clients=5,
        output_root=tmp_path / "results",
    )

    calls: list[tuple[int, str, int]] = []

    def fake_run_federated(run_config, seed, partition=None, train_set=None, test_set=None):
        calls.append((run_config.num_clients, run_config.partition, seed))
        path = experiments.fl_csv_path(
            run_config,
            run_config.num_clients,
            run_config.partition,
            seed,
        )
        _write_fake_fl_csv(
            path,
            f"fl_K{run_config.num_clients}_{run_config.partition}_seed{seed}",
            K=run_config.num_clients,
            partition=run_config.partition,
            seed=seed,
        )
        return {
            "run_id": f"fl_K{run_config.num_clients}_{run_config.partition}_seed{seed}",
            "seed": seed,
            "K": run_config.num_clients,
            "partition": run_config.partition,
            "rounds": 2,
            "final_test_acc": 0.9,
            "best_test_acc": 0.9,
            "wall_time_s": 10.0,
            "comm_bytes_total": 200,
            "n_params": 10,
            "csv_path": path,
        }

    monkeypatch.setattr(experiments, "run_federated", fake_run_federated)

    records = experiments.run_exp1(config)

    assert calls == [(5, "iid", 0)]
    assert len(records) == 1
    assert records[0]["reused"] == 0
    assert (config.metrics_dir / "exp1_summary.csv").exists()
