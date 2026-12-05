"""Experiment configuration and command-line parsing."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from .utils import PROJECT_ROOT, ensure_dir, get_git_commit, save_json

ALLOWED_EXPS = ("smoke", "central", "fl", "exp1", "exp2", "all")
ALLOWED_PARTITIONS = ("iid", "shard")
ALLOWED_DEVICES = ("cpu", "cuda", "auto")


@dataclass
class Config:
    """All hyper-parameters and paths used by one experiment run.

    Defaults follow the project plan: MLP 784-256-128-10, SGD with momentum,
    batch size 64, one local epoch per round and 50 communication rounds.
    Values can be overridden from the command line; ``--fast`` is a debugging
    shortcut that reduces the number of rounds and seeds.
    """

    exp: str = "smoke"
    seeds: tuple[int, ...] = (0, 1, 2)

    data_root: Path = PROJECT_ROOT / "data"
    output_root: Path = PROJECT_ROOT / "results"

    device: str = "cpu"
    num_clients: int = 10
    client_counts: tuple[int, ...] = (5, 10, 20)
    partition: str = "iid"
    shards_per_client: int = 2

    rounds: int = 20
    local_epochs: int = 1
    batch_size: int = 64
    eval_batch_size: int = 1000
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 0.0
    train_epochs: int = 20

    input_dim: int = 784
    hidden_dims: tuple[int, ...] = (256, 128)
    num_classes: int = 10
    num_workers: int = 0

    fast: bool = False
    force: bool = False
    dry_run: bool = False
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        # argparse returns strings/lists; normalise to the types used in code.
        self.data_root = Path(self.data_root).expanduser()
        self.output_root = Path(self.output_root).expanduser()
        self.seeds = tuple(int(seed) for seed in self.seeds)
        self.client_counts = tuple(int(k) for k in self.client_counts)
        self.hidden_dims = tuple(int(h) for h in self.hidden_dims)

        if not self.seeds:
            raise ValueError("At least one seed is required.")

        if self.fast:
            # Debug mode: one seed, short schedules.
            self.seeds = (self.seeds[0],)
            self.rounds = 10
            self.train_epochs = min(self.train_epochs, 10)

        self.validate()

    def validate(self) -> None:
        if self.exp not in ALLOWED_EXPS:
            raise ValueError(f"Unknown experiment {self.exp!r}; choose from {ALLOWED_EXPS}.")
        if self.partition not in ALLOWED_PARTITIONS:
            raise ValueError(
                f"Unknown partition {self.partition!r}; choose from {ALLOWED_PARTITIONS}."
            )
        if self.device not in ALLOWED_DEVICES:
            raise ValueError(f"Unknown device {self.device!r}; choose from {ALLOWED_DEVICES}.")
        if self.num_clients < 1:
            raise ValueError("num_clients must be positive.")
        if any(k < 1 for k in self.client_counts):
            raise ValueError("client_counts must all be positive.")
        if self.shards_per_client < 1:
            raise ValueError("shards_per_client must be positive.")
        if self.rounds < 1:
            raise ValueError("rounds must be positive.")
        if self.local_epochs < 1:
            raise ValueError("local_epochs must be positive.")
        if self.train_epochs < 1:
            raise ValueError("train_epochs must be positive.")
        if self.batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("batch sizes must be positive.")
        if self.lr <= 0:
            raise ValueError("lr must be positive.")
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum must be in [0, 1).")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        if self.input_dim < 1:
            raise ValueError("input_dim must be positive.")
        if not self.hidden_dims or any(h < 1 for h in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive integers.")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")
        if self.log_level.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise ValueError(f"Unknown log level: {self.log_level!r}.")

    @property
    def metrics_dir(self) -> Path:
        return self.output_root / "metrics"

    @property
    def figures_dir(self) -> Path:
        return self.output_root / "figures"

    @property
    def configs_dir(self) -> Path:
        return self.output_root / "configs"

    @property
    def partitions_dir(self) -> Path:
        return self.output_root / "partitions"

    def prepare_dirs(self) -> None:
        """Create the output sub-directories used by experiments."""
        for directory in (
            self.metrics_dir,
            self.figures_dir,
            self.configs_dir,
            self.partitions_dir,
        ):
            ensure_dir(directory)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the configuration."""
        payload = asdict(self)
        for key, value in payload.items():
            if isinstance(value, Path):
                payload[key] = str(value)
            elif isinstance(value, tuple):
                payload[key] = list(value)
        return payload

    def save(self, path: str | Path | None = None) -> Path:
        """Save the resolved configuration and current git commit as JSON."""
        self.prepare_dirs()
        if path is None:
            path = self.configs_dir / f"{self.exp}_seed{self.seeds[0]}.json"
        payload = {
            "config": self.as_dict(),
            "git_commit": get_git_commit(),
        }
        return save_json(path, payload)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser used by ``main.py``."""
    parser = argparse.ArgumentParser(
        description="FedAvg on MNIST (JC4001 coursework).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--exp", choices=ALLOWED_EXPS, default="smoke",
                        help="Which experiment to run; default is a short smoke demo.")
    parser.add_argument("--seed", dest="seed_arg", type=int, default=None,
                        help="Run a single seed (overrides --seeds).")
    parser.add_argument("--seeds", dest="seeds_arg", type=int, nargs="+", default=None,
                        help="Seeds used for repeated runs, e.g. --seeds 0 1 2.")
    parser.add_argument("--data-root", dest="data_root", default=str(PROJECT_ROOT / "data"),
                        help="Directory containing MNIST (data/MNIST/raw).")
    parser.add_argument("--out", dest="output_root", default=str(PROJECT_ROOT / "results"),
                        help="Directory for metrics, figures and configs.")
    parser.add_argument("--device", choices=ALLOWED_DEVICES, default="cpu",
                        help="Execution device; CPU is the safe default.")
    parser.add_argument("--clients", dest="num_clients", type=int, default=10,
                        help="Number of clients for a single FL run.")
    parser.add_argument("--client-counts", dest="client_counts", type=int, nargs="+",
                        default=(5, 10, 20), help="Client counts used by experiment 1.")
    parser.add_argument("--partition", choices=ALLOWED_PARTITIONS, default="iid",
                        help="Data partition mode.")
    parser.add_argument("--shards-per-client", dest="shards_per_client", type=int, default=2,
                        help="Shards per client for the non-IID shard partition.")
    parser.add_argument("--rounds", type=int, default=20,
                        help="Communication rounds for FL experiments.")
    parser.add_argument("--local-epochs", dest="local_epochs", type=int, default=1,
                        help="Local epochs per client per round.")
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=64,
                        help="Mini-batch size for local/centralized training.")
    parser.add_argument("--eval-batch-size", dest="eval_batch_size", type=int, default=1000,
                        help="Batch size used when evaluating the global model.")
    parser.add_argument("--lr", type=float, default=0.01,
                        help="SGD learning rate.")
    parser.add_argument("--momentum", type=float, default=0.9,
                        help="SGD momentum.")
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=0.0,
                        help="SGD weight decay.")
    parser.add_argument("--train-epochs", dest="train_epochs", type=int, default=20,
                        help="Epochs for the centralized baseline.")
    parser.add_argument("--hidden-dims", dest="hidden_dims", type=int, nargs=2,
                        default=(256, 128), help="Two hidden-layer widths.")
    parser.add_argument("--num-workers", dest="num_workers", type=int, default=0,
                        help="DataLoader workers; keep 0 on Windows.")
    parser.add_argument("--fast", action="store_true",
                        help="Debug mode: 10 rounds and one seed.")
    parser.add_argument("--force", action="store_true",
                        help="Re-run experiments even if their CSV already exists.")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true",
                        help="Print the experiment plan without running anything.")
    parser.add_argument("--log-level", dest="log_level",
                        choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO",
                        help="Logging verbosity.")
    return parser


def parse_config(argv: list[str] | None = None) -> Config:
    """Parse command-line arguments into a validated :class:`Config`."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.seed_arg is not None and args.seeds_arg is not None:
        parser.error("Use either --seed or --seeds, not both.")

    if args.seed_arg is not None:
        seeds = (args.seed_arg,)
    elif args.seeds_arg is not None:
        seeds = tuple(args.seeds_arg)
    else:
        seeds = (0, 1, 2)

    field_names = {field.name for field in fields(Config)}
    payload = {key: value for key, value in vars(args).items() if key in field_names}
    payload["seeds"] = seeds
    return Config(**payload)
