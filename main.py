"""Command-line entry point for the JC4001 FedAvg project.

The default smoke run performs a centralized epoch and a short FedAvg run
(K=5, 5 rounds) under ``results/smoke``. The full experiment orchestration is
wired in later steps.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import torch

from src.config import Config, parse_config
from src.data import (
    load_mnist_datasets,
    load_partition,
    make_loader,
    partition_iid,
)
from src.model import build_model, count_parameters
from src.utils import configure_logging, resolve_device, seed_everything

logger = logging.getLogger(__name__)


def run_smoke(config: Config) -> int:
    """Run centralized 1 epoch and FedAvg K=5 for 5 rounds.

    Smoke outputs go to ``<output_root>/smoke`` so they never overwrite the
    full 3-seed / 20-round results.
    """
    seed = config.seeds[0]
    device = resolve_device(config.device)
    seed_everything(seed)

    model = build_model(
        input_dim=config.input_dim,
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes,
    ).to(device)
    n_params = count_parameters(model)

    train_set, test_set = load_mnist_datasets(config.data_root)
    loader = make_loader(
        train_set,
        batch_size=config.batch_size,
        shuffle=False,
        seed=seed,
        num_workers=config.num_workers,
    )
    images, labels = next(iter(loader))

    model.eval()
    with torch.no_grad():
        logits = model(images.to(device))

    print(f"Experiment:       {config.exp}")
    print(f"Smoke seed:       {seed}")
    print(f"Device:           {device}")
    print(f"Model parameters: {n_params:,}")
    print(f"Train samples:    {len(train_set):,}")
    print(f"Test samples:     {len(test_set):,}")
    print(f"Batch:            {tuple(images.shape)} -> logits {tuple(logits.shape)}")
    print(f"Batch labels:     {tuple(labels[:8].tolist())} ...")

    smoke_config = replace(
        config,
        exp="smoke",
        seeds=(seed,),
        num_clients=5,
        partition="iid",
        rounds=5,
        train_epochs=1,
        fast=False,
        output_root=config.output_root / "smoke",
    )

    partition_path = config.partitions_dir / f"K5_iid_seed{seed}.json"
    if partition_path.exists():
        partition = load_partition(partition_path)
    else:
        partition = partition_iid(len(train_set), num_clients=5, seed=seed)

    from src.centralized import train_centralized
    from src.federated import run_federated
    from src.plotting import plot_fl_vs_central

    central_results = train_centralized(smoke_config)
    fl_result = run_federated(
        smoke_config,
        seed=seed,
        partition=partition,
        train_set=train_set,
        test_set=test_set,
    )
    comparison = plot_fl_vs_central(
        fl_csv=fl_result["csv_path"],
        metrics_dir=smoke_config.metrics_dir,
        output_path=smoke_config.figures_dir / "fl_vs_central_smoke.png",
        seeds=(seed,),
        fl_label="FedAvg (K=5, IID)",
        title="Smoke: centralized 1 epoch vs FedAvg 5 rounds",
    )

    print(
        f"Smoke central test acc: {central_results[0]['final_test_acc']:.4f}"
    )
    print(f"Smoke FL test acc:      {fl_result['final_test_acc']:.4f}")
    print(f"Smoke figure:           {comparison['output_path']}")
    print(f"Smoke outputs:          {smoke_config.output_root}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, configure logging and dispatch the requested run."""
    config = parse_config(argv)
    configure_logging(config.log_level)
    logger.info(
        "Configuration: exp=%s seeds=%s device=%s",
        config.exp,
        config.seeds,
        config.device,
    )

    if config.exp == "smoke":
        return run_smoke(config)

    if config.exp == "central":
        from src.centralized import summarize_results, train_centralized
        from src.plotting import plot_centralized_curves

        results = train_centralized(config)
        for result in results:
            print(
                f"central seed {result['seed']}: "
                f"final_test_acc={result['final_test_acc']:.4f} "
                f"best_test_acc={result['best_test_acc']:.4f} "
                f"epochs={result['epochs']} "
                f"csv={result['csv_path']}"
            )

        summary = summarize_results(results)
        print(
            "central mean final test acc: "
            f"{summary['final_test_acc_mean']:.4f} "
            f"± {summary['final_test_acc_std']:.4f}"
        )
        if summary["final_test_acc_mean"] < 0.97:
            logger.warning(
                "Mean centralized test accuracy %.4f is below the 0.97 target.",
                summary["final_test_acc_mean"],
            )

        curve_path = plot_centralized_curves(
            metrics_dir=config.metrics_dir,
            output_path=config.figures_dir / "central_curves.png",
            seeds=config.seeds,
        )
        print(f"central_curves={curve_path}")
        return 0

    if config.exp == "fl":
        from src.federated import run_federated

        for seed in config.seeds:
            result = run_federated(config, seed)
            print(
                f"fl seed {result['seed']}: K={result['K']} "
                f"partition={result['partition']} "
                f"final_test_acc={result['final_test_acc']:.4f} "
                f"best_test_acc={result['best_test_acc']:.4f} "
                f"rounds={result['rounds']} "
                f"csv={result['csv_path']}"
            )
        return 0

    if config.exp in {"exp1", "exp2", "all"}:
        from src.experiments import run_all, run_exp1, run_exp2

        if config.exp == "exp1":
            records = run_exp1(config)
            if config.dry_run:
                return 0
            print(
                f"exp1: {len(records)} runs -> "
                f"{config.metrics_dir / 'exp1_summary.csv'}"
            )
            return 0

        if config.exp == "exp2":
            records = run_exp2(config)
            if config.dry_run:
                return 0
            print(
                f"exp2: {len(records)} runs -> "
                f"{config.metrics_dir / 'exp2_summary.csv'}"
            )
            return 0

        result = run_all(config)
        if config.dry_run:
            return 0
        print(
            f"all: exp1={len(result['exp1'])} records, "
            f"exp2={len(result['exp2'])} records, "
            f"summary={result['all_summary']}"
        )
        return 0

    logger.error("Experiment %r is not implemented.", config.exp)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
