"""Experiment orchestration and summary tables."""

from __future__ import annotations

import csv
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .centralized import train_centralized
from .config import Config
from .federated import run_federated
from .utils import CSVLogger, make_run_id

logger = logging.getLogger(__name__)

SUMMARY_FIELDS = [
    "run_id",
    "exp",
    "seed",
    "K",
    "partition",
    "rounds",
    "final_test_acc",
    "best_test_acc",
    "wall_time_s",
    "comm_bytes_total",
    "n_params",
    "csv_path",
    "reused",
]


def fl_csv_path(config: Config, K: int, partition: str, seed: int) -> Path:
    """Path of one FL run's per-round CSV."""
    return config.metrics_dir / f"{make_run_id('fl', K, partition, seed)}.csv"


def experiment_plan(
    config: Config,
    experiment: str,
) -> list[tuple[int, str, int]]:
    """Return ``(K, partition, seed)`` combinations for an experiment."""
    if experiment == "exp1":
        return [
            (K, "iid", seed)
            for K in config.client_counts
            for seed in config.seeds
        ]
    if experiment == "exp2":
        return [
            (config.num_clients, partition, seed)
            for partition in ("iid", "shard")
            for seed in config.seeds
        ]
    if experiment == "all":
        return experiment_plan(config, "exp1") + experiment_plan(config, "exp2")
    raise ValueError(f"Unknown experiment: {experiment!r}")


def summary_row_from_csv(
    path: str | Path,
    exp_label: str,
    K: int,
    partition: str,
    seed: int,
    reused: bool,
) -> dict[str, Any]:
    """Build a summary row from an existing per-round FL CSV."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} contains no rounds.")

    last = rows[-1]
    return {
        "run_id": last["run_id"],
        "exp": exp_label,
        "seed": seed,
        "K": K,
        "partition": partition,
        "rounds": int(last["round"]),
        "final_test_acc": float(last["test_acc"]),
        "best_test_acc": max(float(row["test_acc"]) for row in rows),
        "wall_time_s": float(last["cum_time_s"]),
        "comm_bytes_total": int(float(last["comm_bytes_cum"])),
        "n_params": int(last["n_params"]),
        "csv_path": str(path),
        "reused": int(reused),
    }


def summary_row_from_result(
    result: dict[str, Any],
    exp_label: str,
    reused: bool = False,
) -> dict[str, Any]:
    """Build a summary row from a fresh :func:`run_federated` result."""
    return {
        "run_id": result["run_id"],
        "exp": exp_label,
        "seed": result["seed"],
        "K": result["K"],
        "partition": result["partition"],
        "rounds": result["rounds"],
        "final_test_acc": result["final_test_acc"],
        "best_test_acc": result["best_test_acc"],
        "wall_time_s": result["wall_time_s"],
        "comm_bytes_total": result["comm_bytes_total"],
        "n_params": result["n_params"],
        "csv_path": str(result["csv_path"]),
        "reused": int(reused),
    }


def write_summary(records: list[dict[str, Any]], path: str | Path) -> Path:
    """Write one summary CSV."""
    output = Path(path)
    with CSVLogger(output, SUMMARY_FIELDS) as csv_logger:
        for record in records:
            csv_logger.log(record)
    return output


AGGREGATE_FIELDS = [
    "exp",
    "K",
    "partition",
    "n_seeds",
    "final_test_acc_mean",
    "final_test_acc_std",
    "best_test_acc_mean",
    "best_test_acc_std",
    "rounds_mean",
    "wall_time_s_mean",
    "wall_time_s_std",
    "comm_bytes_total_mean",
    "comm_bytes_total_std",
]


def aggregate_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate per-run summaries into mean ± std over seeds.

    Runs are grouped by ``(exp, K, partition)`` and sorted by ``K`` and
    ``partition`` so the resulting table is stable across calls.
    """
    if not records:
        return []

    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for record in records:
        key = (str(record["exp"]), int(record["K"]), str(record["partition"]))
        grouped.setdefault(key, []).append(record)

    aggregated: list[dict[str, Any]] = []
    for key in sorted(grouped, key=lambda item: (item[0], item[1], item[2])):
        group = grouped[key]
        exp_label, K, partition = key

        def mean_std(field: str) -> tuple[float, float]:
            values = np.array([float(item[field]) for item in group], dtype=float)
            return float(values.mean()), float(values.std())

        final_mean, final_std = mean_std("final_test_acc")
        best_mean, best_std = mean_std("best_test_acc")
        rounds_mean, _ = mean_std("rounds")
        time_mean, time_std = mean_std("wall_time_s")
        bytes_mean, bytes_std = mean_std("comm_bytes_total")

        aggregated.append(
            {
                "exp": exp_label,
                "K": K,
                "partition": partition,
                "n_seeds": len(group),
                "final_test_acc_mean": final_mean,
                "final_test_acc_std": final_std,
                "best_test_acc_mean": best_mean,
                "best_test_acc_std": best_std,
                "rounds_mean": rounds_mean,
                "wall_time_s_mean": time_mean,
                "wall_time_s_std": time_std,
                "comm_bytes_total_mean": bytes_mean,
                "comm_bytes_total_std": bytes_std,
            }
        )
    return aggregated


def write_aggregate_summary(
    records: list[dict[str, Any]],
    path: str | Path,
) -> Path:
    """Write a mean ± std summary grouped by experiment, K and partition."""
    output = Path(path)
    with CSVLogger(output, AGGREGATE_FIELDS) as csv_logger:
        for record in aggregate_records(records):
            csv_logger.log(record)
    return output


def _print_plan(config: Config, specs: list[tuple[int, str, int]]) -> None:
    for K, partition, seed in specs:
        path = fl_csv_path(config, K, partition, seed)
        if path.exists() and not config.force:
            print(f"[skip] K={K} partition={partition} seed={seed} ({path.name})")
        else:
            print(f"[run]  K={K} partition={partition} seed={seed} ({path.name})")


def _run_or_reuse(
    config: Config,
    exp_label: str,
    K: int,
    partition: str,
    seed: int,
) -> dict[str, Any]:
    path = fl_csv_path(config, K, partition, seed)
    if path.exists() and not config.force:
        logger.info("Reusing existing FL result: %s", path)
        return summary_row_from_csv(
            path,
            exp_label=exp_label,
            K=K,
            partition=partition,
            seed=seed,
            reused=True,
        )

    run_config = replace(
        config,
        exp=exp_label,
        num_clients=K,
        partition=partition,
        seeds=(seed,),
        fast=False,
    )
    result = run_federated(run_config, seed)
    return summary_row_from_result(result, exp_label=exp_label)


def run_exp1(config: Config) -> list[dict[str, Any]]:
    """Run or reuse experiment 1: K=5/10/20, IID, 3 seeds."""
    specs = experiment_plan(config, "exp1")
    if config.dry_run:
        print("Experiment 1 plan:")
        _print_plan(config, specs)
        return []

    config.prepare_dirs()
    records = [
        _run_or_reuse(config, "exp1", K, partition, seed)
        for K, partition, seed in specs
    ]
    write_summary(records, config.metrics_dir / "exp1_summary.csv")
    write_aggregate_summary(records, config.metrics_dir / "exp1_summary_mean.csv")
    return records


def run_exp2(config: Config) -> list[dict[str, Any]]:
    """Run or reuse experiment 2: K=10, IID vs non-IID shard."""
    specs = experiment_plan(config, "exp2")
    if config.dry_run:
        print("Experiment 2 plan:")
        _print_plan(config, specs)
        return []

    config.prepare_dirs()
    records = [
        _run_or_reuse(config, "exp2", K, partition, seed)
        for K, partition, seed in specs
    ]
    write_summary(records, config.metrics_dir / "exp2_summary.csv")
    write_aggregate_summary(records, config.metrics_dir / "exp2_summary_mean.csv")
    return records


def run_all(config: Config) -> dict[str, Any]:
    """Run centralized (if needed), experiment 1 and experiment 2."""
    central_summary = config.metrics_dir / "central_summary.csv"
    if config.dry_run:
        print(
            "[skip] centralized baseline"
            if central_summary.exists() and not config.force
            else "[run]  centralized baseline"
        )
        run_exp1(config)
        run_exp2(config)
        return {}

    config.prepare_dirs()
    if central_summary.exists() and not config.force:
        logger.info("Reusing existing centralized summary: %s", central_summary)
    else:
        train_centralized(config)

    exp1_records = run_exp1(config)
    exp2_records = run_exp2(config)

    unique: dict[str, dict[str, Any]] = {}
    for record in exp1_records + exp2_records:
        unique.setdefault(record["run_id"], record)
    all_summary = write_summary(
        list(unique.values()),
        config.metrics_dir / "all_summary.csv",
    )
    write_aggregate_summary(
        list(unique.values()),
        config.metrics_dir / "all_summary_mean.csv",
    )
    return {
        "exp1": exp1_records,
        "exp2": exp2_records,
        "all_summary": all_summary,
    }
