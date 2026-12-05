# JC4001 Distributed Systems Coursework — Federated Learning on MNIST

Individual coursework implementation of **Federated Averaging (FedAvg)** on
MNIST, with a centralized baseline and experiments on the number of clients and
on IID versus non-IID data.

> **Status (2026-12-05): work in progress.**
> Implemented so far: CPU environment, configuration, MLP model, MNIST loading,
> offline-data fallback, a real default smoke run (centralized 1 epoch + FedAvg
> K=5 for 5 rounds), IID/non-IID partitioners with validation and tests, cached
> partition JSON generation, partition distribution figures, the 3-seed
> centralized baseline (98.36% ± 0.05% final test accuracy) with curves and CSV
> output, FedAvg client/server/round-loop implementation, the IID FL sanity run
> (97.47% vs 98.36% centralized, gap 0.89 pp), experiment orchestration with
> dry-run, result reuse and summary tables, and experiment 1 (K=5/10/20, 9 runs;
> final test accuracy 98.05% / 97.48% / 96.30%). Still to come: experiment 2,
> Part 5 and the report.

---

## 1. Overview

The project simulates a federated learning system:

- a **server** holds the global model and coordinates communication rounds;
- several **clients** each hold a local subset of MNIST and train locally;
- after local training, clients upload only model parameters and their local
  sample count;
- the server aggregates the updates with FedAvg,
  `w = Σ (n_k / N) w_k`, where `n_k` is the number of samples on client `k` and
  `N = Σ n_k`;
- the global model is evaluated on the fixed test set after each round.

The final experiments will compare:

1. **Experiment 1:** 5, 10 and 20 clients under IID data;
2. **Experiment 2:** IID versus non-IID (2-shard) data at 10 clients;
3. **Part 5:** federated learning versus centralized training in terms of final
   accuracy and the number of epochs/communication rounds needed to converge.

## 2. Requirements

- Python 3.10 or newer (tested with Python 3.12.0)
- CPU-only PyTorch: `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`
- NumPy, Matplotlib, pytest
- No GPU is required. `--device auto` can use CUDA if a compatible GPU is
  available, but the default is CPU.

The exact versions used during development are pinned in
[`requirements.txt`](requirements.txt).

## 3. Installation

Create a virtual environment and install the pinned dependencies:

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# If PowerShell blocks the activation script:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
# Windows cmd
# .venv\Scripts\activate.bat
# macOS / Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

The `--index-url` flag is required because `requirements.txt` pins the
`+cpu` PyTorch builds. Verify the installation with:

```bash
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print('cuda:', torch.cuda.is_available())"
```

Expected on a CPU-only setup:

```text
2.15.0+cpu 0.29.2+cpu
cuda: False
```

## 4. MNIST data and offline use

The project expects the standard MNIST files under:

```text
data/MNIST/raw/
```

At minimum, keep the four compressed files:

```text
train-images-idx3-ubyte.gz
train-labels-idx1-ubyte.gz
t10k-images-idx3-ubyte.gz
t10k-labels-idx1-ubyte.gz
```

The loader first tries `download=False`. If the decompressed `.idx` files are
not present, it falls back to `download=True`; when the local `.gz` files exist
and their MD5 checksums match, torchvision extracts them **without contacting
the network**. This means the submission can run offline with only the four
`.gz` files.

If the files are absent entirely, torchvision will download them from its
dataset mirror on the first run.

Quick data check:

```bash
python -m src.data
```

Expected output:

```text
train: 60000
test:  10000
sample shape: (784,)
```

`data/` is intentionally ignored by git, but the raw `.gz` files must be
included in the submitted zip archive.

## 5. Current quick checks

These commands work with the current code:

```bash
# Default smoke: centralized 1 epoch + FedAvg K=5 for 5 rounds (~90 s)
python main.py

# Model parameter count (expected: 235,146)
python -m src.model

# Load MNIST and report split sizes (expected: 60000 / 10000)
python -m src.data

# Generate cached partition JSON files (IID K=5/10/20; shard K=10; 12 files)
python -m src.data --prepare

# Plot client label distributions from the cached partitions
python -m src.plotting

# Plot experiment 1 (IID, K=5/10/20) and experiment 2 (IID vs non-IID)
python -m src.plotting --exp1
python -m src.plotting --exp2
```

`python -m src.data` also builds an IID K=10 partition and prints its client
sizes and client-0 class counts as a quick sanity check.

`python -m src.data --prepare` writes the cached partitions used by the
experiments to `results/partitions/` (about 4.1 MB in total). Each file is
validated again when it is loaded.

`python -m src.plotting` writes four individual distribution figures and one
2×2 combined figure to `results/figures/` for seed 0. The IID panels are
approximately uniform, while the non-IID panel is strongly skewed.

`python main.py` currently performs a sanity check only; it does not train.
Expected output includes:

```text
Model parameters: 235,146
Train samples:    60,000
Test samples:     10,000
Batch:            (64, 784) -> logits (64, 10)
```

## 6. Usage (current and planned)

The default command and the centralized baseline are available now:

```bash
python main.py                                      # smoke: central 1 epoch + FL K=5, 5 rounds
python main.py --exp central --seed 0 --train-epochs 1   # one-epoch check
python main.py --exp central                        # 3 seeds x 20 epochs
python main.py --exp fl --seed 0 --rounds 2         # short real FL check
python main.py --exp fl                             # 3 seeds x 20 rounds
python main.py --fast                               # debug: 10 rounds, one seed
python main.py --seed 0                             # one seed
python main.py --seeds 0 1 2                        # several seeds
python main.py --device auto                        # GPU if available, otherwise CPU
```

The experiment orchestration is available now:

```bash
python main.py --exp exp1 --dry-run   # show the 9-run plan, run nothing
python main.py --exp exp2 --dry-run   # show the 6-run plan (IID reused)
python main.py --exp all --dry-run    # centralized + exp1 + exp2 plan
python main.py --exp exp1             # run/reuse K=5/10/20 (IID)
python main.py --exp exp2             # run/reuse IID vs non-IID (K=10)
python main.py --exp all              # run/reuse the full 15-run matrix
python main.py --exp all --force      # force re-running existing results
```

Existing per-run CSVs are reused by default; `--force` re-runs them. The
default smoke run takes about 90 seconds and writes its outputs to
`results/smoke/` so that the full results are never overwritten.

On the CPU used for development, the 3-seed, 20-epoch centralized baseline
took about 17 minutes (roughly 5.5 minutes per seed). The 20-round FL sanity
run (K=10, IID) took about 3.8 minutes (~11.5 s per round at steady state).
The full 15-run suite is therefore roughly one hour. `--fast` is available for
quick checks. The report will state the exact settings used for the submitted
results.

## 7. Project structure

```text
Distributed_System/
├── main.py                  # CLI entry point (smoke + central + FL dispatch)
├── src/
│   ├── __init__.py
│   ├── config.py            # implemented: Config dataclass + argparse
│   ├── model.py             # implemented: MLP 784-256-128-10
│   ├── data.py              # implemented: MNIST loading, partitions, JSON cache
│   ├── utils.py             # implemented: seeding, device, JSON/CSV helpers
│   ├── fl_types.py          # implemented: ClientUpdate contract
│   ├── training.py          # implemented: shared single-epoch training loop
│   ├── client.py            # implemented: local FedAvg client
│   ├── server.py            # implemented: FedAvg weighted aggregation
│   ├── federated.py         # implemented: communication-round loop
│   ├── centralized.py       # implemented: centralized training loop
│   ├── metrics.py           # implemented: loss and accuracy
│   ├── plotting.py          # implemented: partition distribution figures
│   ├── experiments.py       # implemented: exp1/exp2/all orchestration + summaries
│   └── ...
├── tests/                   # unit tests (partitions, plots, baseline)
├── results/
│   ├── metrics/             # per-round CSV files
│   ├── figures/             # generated PNG figures
│   ├── configs/             # resolved JSON configs + git commit
│   └── partitions/          # cached partition JSONs (--prepare)
├── report/                  # Part 1 PDF and final report PDF
├── data/MNIST/raw/          # local MNIST files (git-ignored)
├── requirements.txt
└── README.md
```

## 8. Default configuration

The defaults in `src/config.py` follow the project plan:

| Setting | Default |
|---|---|
| Model | MLP 784 → 256 → 128 → 10, ReLU |
| Trainable parameters | 235,146 |
| Optimizer | SGD, momentum 0.9, lr 0.01, weight decay 0 |
| Batch size | 64 |
| Local epochs per round | 1 |
| Communication rounds | 20 |
| Centralized epochs | 20 |
| Seeds | 0, 1, 2 |
| Client counts (Experiment 1) | 5, 10, 20 |
| non-IID partition | 2 shards per client |
| Device | CPU |
| DataLoader workers | 0 (Windows-safe) |

The model has no BatchNorm or Dropout, so FedAvg only has to aggregate
floating-point parameters (no buffers).

With the standard sorted-shard method, shard boundaries can fall inside a
class. At K=10 each client receives 6000 samples and usually sees 2–3 classes
(at most 4), rather than exactly two; the partition is still strongly skewed.

## 9. Reproducibility

- `src.utils.seed_everything()` seeds Python, NumPy and PyTorch.
- Client DataLoaders use a per-loader `torch.Generator` so shuffling is
  reproducible.
- Each run will save a resolved `config.json` together with the current git
  commit under `results/configs/`.
- Results will be reported as mean ± standard deviation over seeds 0, 1 and 2,
  rather than from a single run.

## 10. Results layout

Generated outputs will be written to:

```text
results/
├── metrics/       # one CSV per run, one row per communication round
├── figures/       # accuracy/loss curves, data distributions, comparison plots
├── configs/       # resolved experiment configuration
└── partitions/    # cached partition JSONs, reused across methods
```

The output directories under `results/` are created at runtime by
`Config.prepare_dirs()`, `prepare_partitions()` and the plotting helpers; no
`.gitkeep` placeholders are tracked. `report/` is created when the PDF
deliverables are added.

The partition figures are already generated:

```text
results/figures/partition_iid_K5.png
results/figures/partition_iid_K10.png
results/figures/partition_iid_K20.png
results/figures/partition_noniid_K10.png
results/figures/partition_distributions.png   # 2x2 combined
```

The centralized baseline is complete for seeds 0, 1 and 2 (20 epochs each):

| Seed | Final test accuracy |
|---|---|
| 0 | 0.9838 |
| 1 | 0.9829 |
| 2 | 0.9841 |
| **Mean ± std** | **0.9836 ± 0.0005** |

Outputs:

```text
results/metrics/central_seed0.csv
results/metrics/central_seed1.csv
results/metrics/central_seed2.csv
results/metrics/central_summary.csv
results/configs/central_seed0.json
results/figures/central_curves.png
```

The curves show test accuracy plateauing around 98.3% after a few epochs, while
test loss starts to increase slightly after roughly epoch 11 (mild overfitting).

The IID FL sanity run is also complete:

| Method | K | Partition | Rounds/epochs | Final test acc |
|---|---|---|---|---|
| Centralized (mean of 3 seeds) | – | all data | 20 | 0.9836 |
| FedAvg | 10 | IID | 20 | 0.9747 |

The FL–centralized gap is **0.89 percentage points**, inside the 2-point
sanity target. Outputs:

```text
results/metrics/fl_K10_iid_seed0.csv   # 21 rows
results/configs/fl_seed0.json
results/figures/fl_vs_central_iid.png
```

FL converges more slowly and has a higher train loss than centralized training,
but the final test accuracy is close under IID data.

Experiment 1 is complete: 9 runs (K=5/10/20, IID, 3 seeds, 20 rounds). The
K=10 seed-0 sanity run was reused.

| K | Final test accuracy (mean ± std) | Wall-clock (mean ± std) | Communication per run |
|---|---|---|---|
| 5 | 0.9805 ± 0.0005 | 720 ± 188 s | 188.1 MB |
| 10 | 0.9748 ± 0.0007 | 656 ± 301 s | 376.2 MB |
| 20 | 0.9630 ± 0.0011 | 801 ± 54 s | 752.5 MB |

At a fixed 20-round budget, fewer clients reach a higher accuracy: each K=5
client performs about 188 local SGD steps per round, while each K=20 client
performs about 47, so the K=20 model is still improving when training stops.
The communication volume grows linearly with K
(`2 × K × 235,146 × 4` bytes per round). Wall-clock times are indicative only:
the runs shared the machine with other work, so they are not a controlled
timing benchmark.

Outputs:

```text
results/metrics/exp1_summary.csv
results/metrics/exp1_summary_mean.csv
results/figures/exp1_curves.png
```

## 11. Testing

Current tests cover:

- IID partition sizes, total coverage, determinism and invalid inputs;
- non-IID shard sizes, coverage, determinism and class skew for K=5/10/20;
- partition validation (duplicate and out-of-range indices);
- class-count shapes and MNIST IID class proportions;
- JSON save/load round-trips, malformed client sizes, and batch generation;
- plotting helpers and partition-file figure generation;
- evaluation metrics and one centralised training epoch;
- a short end-to-end centralized run with CSV/config output;
- FedAvg aggregation with unequal sample counts, zero-sample clients,
  key/shape/dtype checks and no input mutation;
- client local training with deep-copied global state, no input mutation,
  empty-client handling and deterministic seeds;
- a two-client, two-round federated integration test with CSV output;
- FL-vs-centralized comparison plotting;
- multi-K and IID-vs-non-IID FL curve plotting with mean ± std bands;
- experiment planning, dry-run, result reuse and summary CSV generation;
- mean ± std aggregation of per-run summaries.

Still planned:

- model output shape and parameter count.

Run the tests with:

```bash
pytest -q
```

At the time of writing, the 57 tests pass.

## 12. Troubleshooting

**`ModuleNotFoundError: No module named 'torch'`**  
The wrong Python interpreter is selected. Activate the virtual environment or
point the IDE at `.venv/Scripts/python.exe`.

**MNIST is not found**  
Place the four `.gz` files under `data/MNIST/raw/`, or allow the first run to
download them. The loader falls back to `download=True` when the decompressed
`.idx` files are missing.

**CUDA warning**  
The installed PyTorch build is CPU-only, so `torch.cuda.is_available()` is
`False`. This is expected; the project is designed to run on CPU.

**DataLoader errors on Windows**  
Keep `num_workers=0` (the default). The project does not require multiprocessing
for this workload.

## 13. Submission packaging

The final zip is expected to contain:

- `main.py`, `src/`, `tests/`, `requirements.txt`, `README.md`
- `report/report.pdf` and `report/Part1_Summary.pdf`
- `results/figures/` and `results/metrics/`
- `data/MNIST/raw/*.gz`

It should not contain `.venv/`, `.git/`, `__pycache__/`, model checkpoints or
temporary files. The archive will be named
`JC4001_Coursework_<StudentID>.zip`.

## References

- LeCun, Y., Bottou, L., Bengio, Y. and Haffner, P. (1998) 'Gradient-based
  learning applied to document recognition', *Proceedings of the IEEE*, 86(11),
  pp. 2278–2324.
- McMahan, H.B., Moore, E., Ramage, D., Hampson, S. and Agüera y Arcas, B.
  (2017) 'Communication-efficient learning of deep networks from decentralized
  data', *Proceedings of the 20th International Conference on Artificial
  Intelligence and Statistics (AISTATS)*, pp. 1273–1282.
- Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., et al.
  (2019) 'PyTorch: An imperative style, high-performance deep learning library',
  *Advances in Neural Information Processing Systems (NeurIPS)*, 32,
  pp. 8024–8035.
