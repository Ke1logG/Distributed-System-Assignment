"""MNIST loading and client-partition utilities.

The loader handles offline-first data access. The IID partition is implemented
here; the non-IID shard partition will be added next.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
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


def _labels_to_numpy(
    labels: Sequence[int] | np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Convert labels from a list/NumPy array/torch tensor to a 1-D NumPy array."""
    if isinstance(labels, torch.Tensor):
        labels_array = labels.detach().cpu().numpy()
    else:
        labels_array = np.asarray(labels)

    if labels_array.ndim != 1:
        raise ValueError("labels must be a one-dimensional sequence.")
    if labels_array.size == 0:
        raise ValueError("labels must not be empty.")
    return labels_array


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


@dataclass(frozen=True)
class ClientPartition:
    """Immutable mapping from a client id to dataset indices."""

    mode: str
    num_clients: int
    seed: int
    indices: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        # Accept lists for convenience, but store immutable tuples.
        object.__setattr__(
            self,
            "indices",
            tuple(tuple(int(index) for index in chunk) for chunk in self.indices),
        )
        if self.mode not in {"iid", "shard"}:
            raise ValueError(f"Unknown partition mode: {self.mode!r}")
        if self.num_clients != len(self.indices):
            raise ValueError(
                "num_clients does not match the number of client index lists."
            )
        if any(len(chunk) == 0 for chunk in self.indices):
            raise ValueError("Every client must receive at least one sample.")
        if self.total_samples == 0:
            raise ValueError("A partition must contain at least one sample.")

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(len(chunk) for chunk in self.indices)

    @property
    def total_samples(self) -> int:
        return sum(len(chunk) for chunk in self.indices)

    def class_counts(
        self,
        labels: Sequence[int] | np.ndarray | torch.Tensor,
        num_classes: int = 10,
    ) -> list[list[int]]:
        """Count each class for every client.

        Args:
            labels: Label for every dataset index, e.g. ``train_set.targets``.
            num_classes: Number of classes in the label space.
        """
        labels_array = _labels_to_numpy(labels)
        if int(labels_array.min()) < 0 or int(labels_array.max()) >= num_classes:
            raise ValueError("labels contain values outside [0, num_classes).")

        counts: list[list[int]] = []
        for chunk in self.indices:
            if chunk and max(chunk) >= labels_array.size:
                raise ValueError("An index is outside the labels array.")
            chunk_array = np.fromiter(chunk, dtype=np.int64, count=len(chunk))
            counts.append(
                np.bincount(labels_array[chunk_array], minlength=num_classes).tolist()
            )
        return counts

    def __repr__(self) -> str:
        return (
            f"ClientPartition(mode={self.mode!r}, num_clients={self.num_clients}, "
            f"seed={self.seed}, sizes={self.sizes})"
        )


def validate_partition(
    partition: ClientPartition,
    num_samples: int | None = None,
) -> None:
    """Validate index range, uniqueness and (optionally) full coverage."""
    if partition.num_clients != len(partition.indices):
        raise ValueError("num_clients does not match the index lists.")
    if partition.total_samples == 0:
        raise ValueError("The partition is empty.")

    if num_samples is not None:
        if num_samples < 1:
            raise ValueError("num_samples must be positive.")
        if partition.total_samples != num_samples:
            raise ValueError(
                f"Expected {num_samples} samples in total, got {partition.total_samples}."
            )

        seen = np.zeros(num_samples, dtype=bool)
        for chunk in partition.indices:
            indices = np.asarray(chunk, dtype=np.int64)
            if indices.ndim != 1 or indices.size == 0:
                raise ValueError("Each client must have a one-dimensional index list.")
            if indices.min() < 0 or indices.max() >= num_samples:
                raise ValueError("An index is outside [0, num_samples).")
            if seen[indices].any():
                raise ValueError("The same index occurs more than once.")
            seen[indices] = True
        if not bool(seen.all()):
            raise ValueError("The partition does not cover every sample.")
        return

    flat = np.fromiter(
        (index for chunk in partition.indices for index in chunk),
        dtype=np.int64,
    )
    if flat.min() < 0:
        raise ValueError("Indices must be non-negative.")
    if np.unique(flat).size != flat.size:
        raise ValueError("The same index occurs more than once.")


def partition_iid(
    num_samples: int,
    num_clients: int,
    seed: int,
) -> ClientPartition:
    """Partition ``num_samples`` indices into IID client subsets.

    The permutation uses a dedicated ``numpy`` generator seeded with ``seed``;
    it deliberately does not touch PyTorch's global RNG, so data partitioning
    cannot change model initialisation or shuffling.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")
    if num_clients < 1:
        raise ValueError("num_clients must be positive.")
    if num_clients > num_samples:
        raise ValueError("num_clients cannot exceed num_samples.")

    rng = np.random.default_rng(seed)
    permuted = rng.permutation(num_samples)
    chunks = np.array_split(permuted, num_clients)
    indices = tuple(tuple(int(index) for index in chunk) for chunk in chunks)

    partition = ClientPartition(
        mode="iid",
        num_clients=num_clients,
        seed=seed,
        indices=indices,
    )
    validate_partition(partition, num_samples=num_samples)
    return partition


def partition_shard(
    labels: Sequence[int] | np.ndarray | torch.Tensor,
    num_clients: int,
    seed: int,
    shards_per_client: int = 2,
) -> ClientPartition:
    """Create a non-IID partition using the sorted-shard method.

    Indices are sorted by label, divided into ``num_clients *
    shards_per_client`` equal shards, and each client receives
    ``shards_per_client`` shards. This follows the pathological MNIST
    partition used by McMahan et al. (2017).

    Shard boundaries can fall inside a class when class counts are not
    multiples of the shard size, so a client may receive samples from more
    than ``shards_per_client`` classes. For the MNIST K=10/20 settings a
    shard is smaller than every class, so it touches at most two classes; for
    K=5 the 6000-sample shards can touch three classes. This is expected and
    is why the report describes the partition as highly skewed rather than
    exactly two-class.
    """
    labels_array = _labels_to_numpy(labels)
    num_samples = int(labels_array.size)

    if num_clients < 1:
        raise ValueError("num_clients must be positive.")
    if shards_per_client < 1:
        raise ValueError("shards_per_client must be positive.")

    total_shards = num_clients * shards_per_client
    if total_shards > num_samples:
        raise ValueError("num_clients * shards_per_client cannot exceed num_samples.")
    if num_samples % total_shards != 0:
        raise ValueError(
            "num_samples must be divisible by "
            "num_clients * shards_per_client for equal-sized shards."
        )

    sorted_indices = np.argsort(labels_array, kind="stable")
    shards = np.array_split(sorted_indices, total_shards)

    rng = np.random.default_rng(seed)
    shard_order = rng.permutation(total_shards)

    client_indices: list[tuple[int, ...]] = []
    for client_id in range(num_clients):
        start = client_id * shards_per_client
        assigned = shard_order[start:start + shards_per_client]
        client_chunk = np.concatenate([shards[shard_id] for shard_id in assigned])
        client_indices.append(tuple(int(index) for index in client_chunk))

    partition = ClientPartition(
        mode="shard",
        num_clients=num_clients,
        seed=seed,
        indices=tuple(client_indices),
    )
    validate_partition(partition, num_samples=num_samples)
    return partition


if __name__ == "__main__":
    # Quick manual check: python -m src.data
    train_set, test_set = load_mnist_datasets(PROJECT_ROOT / "data")
    print(f"train: {len(train_set)}")
    print(f"test:  {len(test_set)}")
    print(f"sample shape: {tuple(train_set[0][0].shape)}")
    print(f"sample label: {train_set[0][1]}")

    iid = partition_iid(len(train_set), num_clients=10, seed=0)
    validate_partition(iid, num_samples=len(train_set))
    print(f"iid K=10 sizes: {iid.sizes[:3]} ... total={iid.total_samples}")
    print(f"iid K=10 client 0 class counts: {iid.class_counts(train_set.targets)[0]}")

    shard = partition_shard(train_set.targets, num_clients=10, seed=0)
    validate_partition(shard, num_samples=len(train_set))
    shard_counts = shard.class_counts(train_set.targets)
    print(f"shard K=10 sizes: {shard.sizes[:3]} ... total={shard.total_samples}")
    print(f"shard K=10 client 0 class counts: {shard_counts[0]}")
    print(
        "shard K=10 classes per client: "
        f"{[sum(1 for count in row if count > 0) for row in shard_counts]}"
    )
