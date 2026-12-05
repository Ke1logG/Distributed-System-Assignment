"""Federated communication-round simulation."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from .client import Client
from .config import Config
from .data import (
    ClientPartition,
    load_mnist_datasets,
    load_partition,
    make_loader,
    partition_filename,
)
from .metrics import evaluate, per_class_accuracy
from .model import build_model, clone_state_dict, count_parameters
from .server import FedAvgServer
from .utils import CSVLogger, make_run_id, resolve_device, seed_everything

logger = logging.getLogger(__name__)

FL_CSV_FIELDS = [
    "run_id",
    "exp",
    "seed",
    "K",
    "partition",
    "round",
    "local_epochs",
    "batch_size",
    "lr",
    "train_loss",
    "train_acc",
    "test_loss",
    "test_acc",
    "round_time_s",
    "cum_time_s",
    "comm_bytes_round",
    "comm_bytes_cum",
    "n_params",
    "n_samples",
]

PER_CLASS_CSV_FIELDS = [
    "run_id",
    "exp",
    "seed",
    "K",
    "partition",
    "class_id",
    "correct",
    "total",
    "accuracy",
]


class FederatedSimulator:
    """Run FedAvg rounds over a fixed set of simulated clients."""

    def __init__(
        self,
        config: Config,
        seed: int,
        partition: ClientPartition,
        train_set: Dataset,
        test_set: Dataset,
    ) -> None:
        if partition.num_clients != config.num_clients:
            raise ValueError(
                "Partition and config disagree on the number of clients: "
                f"{partition.num_clients} vs {config.num_clients}."
            )

        self.config = config
        self.seed = int(seed)
        self.partition = partition
        self.device = resolve_device(config.device)
        seed_everything(self.seed)

        def model_factory():
            return build_model(
                input_dim=config.input_dim,
                hidden_dims=config.hidden_dims,
                num_classes=config.num_classes,
            )

        self.model = model_factory().to(self.device)
        self.n_params = count_parameters(self.model)
        self.server = FedAvgServer()
        self.clients = [
            Client(
                client_id=client_id,
                indices=partition.indices[client_id],
                dataset=train_set,
                model_fn=model_factory,
                device=self.device,
                seed=self.seed,
                num_workers=config.num_workers,
            )
            for client_id in range(partition.num_clients)
        ]

        self.train_eval_loader = make_loader(
            train_set,
            batch_size=config.eval_batch_size,
            shuffle=False,
            seed=seed,
            num_workers=config.num_workers,
        )
        self.test_loader = make_loader(
            test_set,
            batch_size=config.eval_batch_size,
            shuffle=False,
            seed=seed,
            num_workers=config.num_workers,
        )
        self.n_train = len(train_set)
        self.n_test = len(test_set)

    def run(self) -> dict[str, Any]:
        """Run all configured rounds and write one CSV row per round."""
        config = self.config
        config.prepare_dirs()

        run_id = make_run_id("fl", config.num_clients, config.partition, self.seed)
        csv_path = config.metrics_dir / f"{run_id}.csv"

        global_state = clone_state_dict(self.model.state_dict())
        self.model.load_state_dict(global_state)

        comm_bytes_round = 2 * config.num_clients * self.n_params * 4
        comm_bytes_cum = 0
        best_test_acc = 0.0
        final_test_acc = 0.0
        start_time = time.perf_counter()

        with CSVLogger(csv_path, FL_CSV_FIELDS) as csv_logger:
            for round_id in range(1, config.rounds + 1):
                round_start = time.perf_counter()
                updates = [
                    client.local_train(
                        global_state,
                        local_epochs=config.local_epochs,
                        batch_size=config.batch_size,
                        lr=config.lr,
                        momentum=config.momentum,
                        weight_decay=config.weight_decay,
                    )
                    for client in self.clients
                ]
                global_state = self.server.aggregate(updates)
                self.model.load_state_dict(global_state)

                train_result = evaluate(
                    self.model,
                    self.train_eval_loader,
                    self.device,
                )
                test_result = evaluate(
                    self.model,
                    self.test_loader,
                    self.device,
                )
                round_time = time.perf_counter() - round_start
                cumulative_time = time.perf_counter() - start_time
                comm_bytes_cum += comm_bytes_round

                final_test_acc = test_result.accuracy
                best_test_acc = max(best_test_acc, final_test_acc)

                csv_logger.log(
                    {
                        "run_id": run_id,
                        "exp": config.exp,
                        "seed": self.seed,
                        "K": config.num_clients,
                        "partition": config.partition,
                        "round": round_id,
                        "local_epochs": config.local_epochs,
                        "batch_size": config.batch_size,
                        "lr": config.lr,
                        "train_loss": train_result.loss,
                        "train_acc": train_result.accuracy,
                        "test_loss": test_result.loss,
                        "test_acc": test_result.accuracy,
                        "round_time_s": round_time,
                        "cum_time_s": cumulative_time,
                        "comm_bytes_round": comm_bytes_round,
                        "comm_bytes_cum": comm_bytes_cum,
                        "n_params": self.n_params,
                        "n_samples": self.partition.total_samples,
                    }
                )
                logger.info(
                    "seed=%d round=%d train_loss=%.4f train_acc=%.4f "
                    "test_loss=%.4f test_acc=%.4f",
                    self.seed,
                    round_id,
                    train_result.loss,
                    train_result.accuracy,
                    test_result.loss,
                    test_result.accuracy,
                )

        per_class = per_class_accuracy(
            self.model,
            self.test_loader,
            self.device,
            config.num_classes,
        )
        per_class_path = config.metrics_dir / f"{run_id}_per_class.csv"
        with CSVLogger(per_class_path, PER_CLASS_CSV_FIELDS) as csv_logger:
            for class_id, values in per_class.items():
                csv_logger.log(
                    {
                        "run_id": run_id,
                        "exp": config.exp,
                        "seed": self.seed,
                        "K": config.num_clients,
                        "partition": config.partition,
                        "class_id": class_id,
                        "correct": values["correct"],
                        "total": values["total"],
                        "accuracy": values["accuracy"],
                    }
                )

        wall_time = time.perf_counter() - start_time
        return {
            "seed": self.seed,
            "run_id": run_id,
            "csv_path": csv_path,
            "per_class_path": per_class_path,
            "rounds": config.rounds,
            "K": config.num_clients,
            "partition": config.partition,
            "final_test_acc": final_test_acc,
            "best_test_acc": best_test_acc,
            "wall_time_s": wall_time,
            "comm_bytes_total": comm_bytes_cum,
            "n_params": self.n_params,
            "n_train": self.n_train,
            "n_test": self.n_test,
        }


def run_federated(
    config: Config,
    seed: int,
    partition: ClientPartition | None = None,
    train_set: Dataset | None = None,
    test_set: Dataset | None = None,
) -> dict[str, Any]:
    """Load the cached partition (unless supplied) and run FedAvg."""
    if partition is None:
        partition_path = config.partitions_dir / partition_filename(
            config.partition,
            config.num_clients,
            seed,
        )
        if not partition_path.exists():
            raise FileNotFoundError(
                f"Missing {partition_path}. Run `python -m src.data --prepare` first."
            )
        partition = load_partition(partition_path)

    if train_set is None or test_set is None:
        train_set, test_set = load_mnist_datasets(config.data_root)

    config.prepare_dirs()
    config.save(
        config.configs_dir
        / f"{config.exp}_K{config.num_clients}_{config.partition}_seed{seed}.json"
    )
    simulator = FederatedSimulator(
        config=config,
        seed=seed,
        partition=partition,
        train_set=train_set,
        test_set=test_set,
    )
    return simulator.run()
