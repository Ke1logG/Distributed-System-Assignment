"""Shared utilities: reproducibility, device selection, paths, logging and CSV output."""

from __future__ import annotations

import csv
import json
import logging
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch RNGs.

    Args:
        seed: Seed used by every random-number generator.
        deterministic: If True, ask PyTorch to use deterministic kernels where
            possible. This is mainly relevant on CUDA; CPU is already
            deterministic for the operations used in this project.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            # The flag is not available in every PyTorch build; CPU training
            # remains deterministic without it.
            pass


def resolve_device(preference: str = "cpu") -> torch.device:
    """Resolve ``cpu``, ``cuda`` or ``auto`` into a ``torch.device``.

    The project defaults to CPU because the MLP is small and this keeps the
    submission runnable on machines without a GPU.
    """
    pref = preference.lower().strip()
    if pref not in {"cpu", "cuda", "auto"}:
        raise ValueError(f"Unknown device preference: {preference!r}")

    if pref == "auto":
        pref = "cuda" if torch.cuda.is_available() else "cpu"

    if pref == "cuda" and not torch.cuda.is_available():
        logging.getLogger(__name__).warning(
            "CUDA requested but not available; falling back to CPU."
        )
        return torch.device("cpu")

    return torch.device(pref)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and its parents) if needed, then return it."""
    directory = Path(path).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def timestamp(fmt: str = "%Y%m%d_%H%M%S") -> str:
    """Return a timestamp suitable for run identifiers."""
    return time.strftime(fmt)


def make_run_id(
    exp: str,
    num_clients: int,
    partition: str,
    seed: int,
    suffix: str = "",
) -> str:
    """Build a stable identifier used in CSV/JSON filenames."""
    base = f"{exp}_K{num_clients}_{partition}_seed{seed}"
    return f"{base}_{suffix}" if suffix else base


def configure_logging(level: str = "INFO") -> None:
    """Configure a consistent log format for the whole program."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def save_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write a JSON file, creating its parent directory if needed."""
    output_path = Path(path).expanduser()
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return output_path


def get_git_commit() -> str | None:
    """Return the current short git commit, or ``None`` if unavailable."""
    try:
        result = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return result.strip() or None
    except Exception:
        return None


class CSVLogger:
    """Small context-managed CSV writer for per-round metrics."""

    def __init__(self, path: str | Path, fieldnames: Sequence[str]) -> None:
        self.path = Path(path).expanduser()
        ensure_dir(self.path.parent)
        self.fieldnames = list(fieldnames)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.fieldnames)
        self._writer.writeheader()

    def log(self, row: Mapping[str, Any]) -> None:
        """Write one row; missing fields are written as empty strings."""
        self._writer.writerow({key: row.get(key, "") for key in self.fieldnames})
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> "CSVLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
