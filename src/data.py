"""MNIST loading and client-partition utilities.

The loader handles offline-first data access. The IID partition is implemented
here; the non-IID shard partition will be added next.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import MNIST

from .utils import PROJECT_ROOT, ensure_dir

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
    shards_per_client: int | None = None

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
        if self.shards_per_client is not None and self.shards_per_client < 1:
            raise ValueError("shards_per_client must be positive when provided.")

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
        extra = (
            f", shards_per_client={self.shards_per_client}"
            if self.shards_per_client is not None
            else ""
        )
        return (
            f"ClientPartition(mode={self.mode!r}, num_clients={self.num_clients}, "
            f"seed={self.seed}, sizes={self.sizes}{extra})"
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
        shards_per_client=shards_per_client,
    )
    validate_partition(partition, num_samples=num_samples)
    return partition


def partition_filename(mode: str, num_clients: int, seed: int) -> str:
    """Return the canonical filename for a cached partition."""
    return f"K{num_clients}_{mode}_seed{seed}.json"


def save_partition(
    partition: ClientPartition,
    path: str | Path,
    labels: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    num_classes: int = 10,
) -> Path:
    """Save a partition as compact JSON.

    The label-derived class counts are optional but useful for quick checks.
    """
    output_path = Path(path).expanduser()
    ensure_dir(output_path.parent)

    payload = {
        "schema_version": 1,
        "mode": partition.mode,
        "num_clients": partition.num_clients,
        "seed": partition.seed,
        "shards_per_client": partition.shards_per_client,
        "total_samples": partition.total_samples,
        "client_sizes": list(partition.sizes),
        "class_counts": (
            partition.class_counts(labels, num_classes=num_classes)
            if labels is not None
            else None
        ),
        "indices": [list(chunk) for chunk in partition.indices],
    }
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
    return output_path


def load_partition(path: str | Path) -> ClientPartition:
    """Load and validate a partition JSON file."""
    input_path = Path(path).expanduser()
    with input_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    version = payload.get("schema_version", 1)
    if version != 1:
        raise ValueError(f"Unsupported partition schema version: {version!r}")

    try:
        mode = str(payload["mode"])
        num_clients = int(payload["num_clients"])
        seed = int(payload["seed"])
        indices = payload["indices"]
    except KeyError as exc:
        raise ValueError(f"Missing partition field: {exc.args[0]}") from exc

    shards_per_client = payload.get("shards_per_client")
    if shards_per_client is not None:
        shards_per_client = int(shards_per_client)

    partition = ClientPartition(
        mode=mode,
        num_clients=num_clients,
        seed=seed,
        indices=tuple(tuple(int(index) for index in chunk) for chunk in indices),
        shards_per_client=shards_per_client,
    )

    total_samples = payload.get("total_samples")
    if total_samples is not None and int(total_samples) != partition.total_samples:
        raise ValueError(
            f"total_samples mismatch: file says {total_samples}, "
            f"indices contain {partition.total_samples}."
        )

    client_sizes = payload.get("client_sizes")
    if client_sizes is not None:
        if [int(size) for size in client_sizes] != list(partition.sizes):
            raise ValueError("client_sizes does not match the indices.")

    class_counts = payload.get("class_counts")
    if class_counts is not None:
        if len(class_counts) != partition.num_clients:
            raise ValueError("class_counts does not match num_clients.")
        for row, size in zip(class_counts, partition.sizes):
            if sum(int(count) for count in row) != size:
                raise ValueError("class_counts do not sum to client sizes.")

    validate_partition(partition, num_samples=partition.total_samples)
    return partition


def prepare_partitions(
    data_root: str | Path,
    output_root: str | Path,
    seeds: Sequence[int] = (0, 1, 2),
    client_counts: Sequence[int] = (5, 10, 20),
    non_iid_client_counts: Sequence[int] = (10,),
    shards_per_client: int = 2,
    num_classes: int = 10,
) -> list[Path]:
    """Generate the cached IID and non-IID partitions used by the experiments."""
    train_set = load_mnist(data_root, train=True)
    labels = train_set.targets
    partition_dir = ensure_dir(Path(output_root).expanduser() / "partitions")

    seeds = tuple(int(seed) for seed in seeds)
    client_counts = tuple(int(k) for k in client_counts)
    non_iid_client_counts = tuple(int(k) for k in non_iid_client_counts)

    written: list[Path] = []
    combinations = (
        ("iid", client_counts),
        ("shard", non_iid_client_counts),
    )
    for mode, counts in combinations:
        for num_clients in counts:
            for seed in seeds:
                if mode == "iid":
                    partition = partition_iid(len(train_set), num_clients, seed)
                else:
                    partition = partition_shard(
                        labels,
                        num_clients=num_clients,
                        seed=seed,
                        shards_per_client=shards_per_client,
                    )
                path = partition_dir / partition_filename(mode, num_clients, seed)
                save_partition(partition, path, labels=labels, num_classes=num_classes)
                written.append(path)
                logger.info("wrote %s", path)

    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MNIST data and partition utilities.")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Write cached IID/non-IID partition JSON files.",
    )
    parser.add_argument(
        "--data-root",
        default=str(PROJECT_ROOT / "data"),
        help="Directory containing MNIST.",
    )
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "results"),
        help="Output root for results/partitions.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=(0, 1, 2),
        help="Seeds to generate.",
    )
    parser.add_argument(
        "--client-counts",
        type=int,
        nargs="+",
        default=(5, 10, 20),
        help="Client counts for IID partitions.",
    )
    parser.add_argument(
        "--non-iid-counts",
        type=int,
        nargs="+",
        default=(10,),
        help="Client counts for shard partitions.",
    )
    parser.add_argument(
        "--shards-per-client",
        type=int,
        default=2,
        help="Shards per client for non-IID partitions.",
    )
    args = parser.parse_args()

    if args.prepare:
        paths = prepare_partitions(
            data_root=args.data_root,
            output_root=args.out,
            seeds=args.seeds,
            client_counts=args.client_counts,
            non_iid_client_counts=args.non_iid_counts,
            shards_per_client=args.shards_per_client,
        )
        print(f"wrote {len(paths)} partition files to {Path(args.out) / 'partitions'}")
        for path in paths:
            print(f"  {path.name}")
        raise SystemExit(0)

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
