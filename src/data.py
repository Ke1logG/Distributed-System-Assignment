"""MNIST loading utilities.

This module only handles loading and batching the dataset. Client partitioning
(IID and non-IID shards) is added in the next step.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import MNIST

from .utils import PROJECT_ROOT

logger = logging.getLogger(__name__)

# Standard MNIST normalisation constants.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def _flatten(tensor: torch.Tensor) -> torch.Tensor:
    """Flatten a [1, 28, 28] image into a 784-element vector."""
    return tensor.view(-1)


def build_transform(flatten: bool = True) -> transforms.Compose:
    """Build the standard MNIST transform.

    Args:
        flatten: If True, each sample is returned as a 784-element vector.
            The model also accepts [1, 28, 28] images, but flattening here
            makes the data layout explicit and keeps client code simple.
    """
    steps: list = [
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ]
    if flatten:
        steps.append(transforms.Lambda(_flatten))
    return transforms.Compose(steps)


def load_mnist(
    data_root: str | Path,
    train: bool,
    download: bool = False,
    flatten: bool = True,
) -> MNIST:
    """Load one MNIST split.

    The project bundles the four raw ``.gz`` files under
    ``data/MNIST/raw``. ``download=False`` requires the decompressed ``.idx``
    files, so if they are missing we fall back to ``download=True``; when the
    local ``.gz`` files exist and their MD5 matches, torchvision extracts them
    without contacting the network.

    Args:
        data_root: Directory containing (or receiving) the ``MNIST`` folder.
        train: True for the 60k training split, False for the 10k test split.
        download: Passed to torchvision. The default is offline-first.
        flatten: Return 784-element samples instead of 28x28 images.
    """
    root = Path(data_root).expanduser()
    transform = build_transform(flatten=flatten)

    try:
        return MNIST(
            root=str(root),
            train=train,
            transform=transform,
            download=download,
        )
    except RuntimeError:
        if download:
            raise
        logger.warning(
            "MNIST raw .idx files not found under %s; retrying with "
            "download=True (local .gz is used without network access if present).",
            root,
        )
        return MNIST(
            root=str(root),
            train=train,
            transform=transform,
            download=True,
        )


def load_mnist_datasets(
    data_root: str | Path,
    download: bool = False,
    flatten: bool = True,
) -> tuple[MNIST, MNIST]:
    """Load the MNIST training and test splits with a shared transform."""
    train_set = load_mnist(data_root, train=True, download=download, flatten=flatten)
    test_set = load_mnist(data_root, train=False, download=download, flatten=flatten)
    return train_set, test_set


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = False,
    seed: int = 0,
    num_workers: int = 0,
) -> DataLoader:
    """Create a deterministic DataLoader.

    A per-loader ``torch.Generator`` makes shuffling reproducible even when
    several clients are trained in sequence.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        drop_last=False,
    )


if __name__ == "__main__":
    # Quick manual check: python -m src.data
    train_set, test_set = load_mnist_datasets(PROJECT_ROOT / "data")
    print(f"train: {len(train_set)}")
    print(f"test:  {len(test_set)}")
    print(f"sample shape: {tuple(train_set[0][0].shape)}")
    print(f"sample label: {train_set[0][1]}")
