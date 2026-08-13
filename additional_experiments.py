"""Reproducible paired-seed and deployment experiments for the revision.

The script keeps raw observations and writes separate statistical summaries.
Use a new output directory for every formal run.

Examples:
  python additional_experiments.py classification --dataset MNIST --seeds 0 1 2 3 4 5 6 7 8 9
  python additional_experiments.py classification --dataset FashionMNIST --seeds 0 1 2 3 4 5 6 7 8 9
  python additional_experiments.py analyze-classification
  python additional_experiments.py benchmark --device cuda --batch-size 128 --repeats 30
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torchvision
from scipy import stats
from statsmodels.stats.multitest import multipletests
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from oswish import OSwish


CLASSIFICATION_FIELDS = [
    "dataset",
    "activation",
    "seed",
    "test_accuracy_percent",
    "training_seconds",
    "device",
    "gpu_name",
    "epochs",
    "batch_size",
    "learning_rate",
    "torch_version",
    "torchvision_version",
    "completed_utc",
]

BENCHMARK_FIELDS = [
    "repeat_id",
    "order_index",
    "placement",
    "replaced_activation_count",
    "device",
    "gpu_name",
    "batch_size",
    "input_size",
    "num_classes",
    "warmup_iterations",
    "measured_iterations",
    "latency_ms_per_batch",
    "throughput_samples_per_s",
    "peak_memory_mb",
    "torch_version",
    "torchvision_version",
    "cuda_version",
    "cudnn_version",
    "completed_utc",
]


class GCU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.cos(x)


class Sine(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "elu": nn.ELU,
    "swish": Swish,
    "sine": Sine,
    "gcu": GCU,
    "oswish": OSwish,
}


class _NullProgress:
    def update(self, n: int = 1) -> None:
        return None

    def set_postfix(self, *args, **kwargs) -> None:
        return None

    def close(self) -> None:
        return None


def make_progress(*args, **kwargs):
    if tqdm is None:
        return _NullProgress()
    return tqdm(*args, **kwargs)


class MLP(nn.Module):
    def __init__(self, activation: str) -> None:
        super().__init__()
        make_activation = ACTIVATIONS[activation]
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            make_activation(),
            nn.Linear(256, 128),
            make_activation(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def gpu_name(device: torch.device) -> str:
    if device.type != "cuda":
        return ""
    return torch.cuda.get_device_name(device)


def read_existing_keys(
    path: Path, fieldnames: list[str], key_fields: Iterable[str]
) -> set[tuple[str, ...]]:
    if not path.exists():
        return set()
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fieldnames:
            raise ValueError(
                f"CSV schema mismatch in {path}. Use a new output path for this version."
            )
        return {
            tuple(str(row[field]) for field in key_fields)
            for row in reader
        }


def append_unique_row(
    path: Path,
    fieldnames: list[str],
    key_fields: tuple[str, ...],
    row: dict[str, object],
) -> None:
    existing = read_existing_keys(path, fieldnames, key_fields)
    key = tuple(str(row[field]) for field in key_fields)
    if key in existing:
        raise ValueError(f"Duplicate observation {key} in {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def build_loaders(
    dataset_name: str,
    data_root: Path,
    batch_size: int,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> tuple[DataLoader, DataLoader]:
    dataset_type = getattr(datasets, dataset_name)
    transform = transforms.ToTensor()
    train_set = dataset_type(data_root, train=True, download=True, transform=transform)
    test_set = dataset_type(data_root, train=False, download=True, transform=transform)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader


def train_and_evaluate(
    args: argparse.Namespace, activation: str, seed: int
) -> tuple[float, float]:
    set_seed(seed)
    device = torch.device(args.device)
    train_loader, test_loader = build_loaders(
        args.dataset,
        Path(args.data_root),
        args.batch_size,
        seed,
        args.num_workers,
        device.type == "cuda",
    )
    model = MLP(activation).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()

    synchronize(device)
    started = time.perf_counter()
    model.train()
    progress = make_progress(
        total=args.epochs * len(train_loader),
        desc=f"{args.dataset}/{activation}/seed={seed}",
        dynamic_ncols=True,
        leave=False,
        unit="batch",
    )
    for epoch in range(args.epochs):
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            progress.update()
            progress.set_postfix(epoch=epoch + 1, loss=f"{loss.item():.4f}")
    progress.close()
    synchronize(device)
    training_seconds = time.perf_counter() - started

    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for inputs, labels in test_loader:
            predictions = model(inputs.to(device, non_blocking=True)).argmax(dim=1).cpu()
            correct += int((predictions == labels).sum())
            total += labels.numel()
    return 100.0 * correct / total, training_seconds


def run_classification(args: argparse.Namespace) -> None:
    output = Path(args.output)
    existing = read_existing_keys(
        output, CLASSIFICATION_FIELDS, ("dataset", "activation", "seed")
    )
    total_runs = len(args.seeds) * len(args.activations)
    completed = 0
    for seed in args.seeds:
        for activation in args.activations:
            key = (args.dataset, activation, str(seed))
            completed += 1
            if key in existing:
                print(f"[{completed}/{total_runs}] skip existing {key}", flush=True)
                continue
            print(
                f"[{completed}/{total_runs}] dataset={args.dataset} "
                f"activation={activation} seed={seed}",
                flush=True,
            )
            accuracy, training_seconds = train_and_evaluate(args, activation, seed)
            device = torch.device(args.device)
            append_unique_row(
                output,
                CLASSIFICATION_FIELDS,
                ("dataset", "activation", "seed"),
                {
                    "dataset": args.dataset,
                    "activation": activation,
                    "seed": seed,
                    "test_accuracy_percent": f"{accuracy:.6f}",
                    "training_seconds": f"{training_seconds:.6f}",
                    "device": str(device),
                    "gpu_name": gpu_name(device),
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "torch_version": torch.__version__,
                    "torchvision_version": torchvision.__version__,
                    "completed_utc": utc_now(),
                },
            )
            existing.add(key)


def bootstrap_mean_ci(
    differences: np.ndarray, samples: int, rng: np.random.Generator
) -> tuple[float, float]:
    indices = rng.integers(0, len(differences), size=(samples, len(differences)))
    means = differences[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def paired_rank_biserial(differences: np.ndarray) -> float:
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero))
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / float(ranks.sum())


def paired_wilcoxon(differences: np.ndarray) -> tuple[float, float]:
    if np.allclose(differences, 0.0):
        return 0.0, 1.0
    result = stats.wilcoxon(
        differences,
        alternative="two-sided",
        zero_method="wilcox",
        method="auto",
    )
    return float(result.statistic), float(result.pvalue)


def write_dataframe(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.10g")
    print(f"wrote {path}")


def run_classification_analysis(args: argparse.Namespace) -> None:
    source = Path(args.input)
    frame = pd.read_csv(source)
    required = {"dataset", "activation", "seed", "test_accuracy_percent"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {source}: {sorted(missing)}")
    duplicate_mask = frame.duplicated(["dataset", "activation", "seed"], keep=False)
    if duplicate_mask.any():
        duplicates = frame.loc[duplicate_mask, ["dataset", "activation", "seed"]]
        raise ValueError(f"Duplicate seed observations found:\n{duplicates.to_string(index=False)}")

    output_dir = Path(args.output_dir)
    descriptive_rows: list[dict[str, object]] = []
    primary_rows: list[dict[str, object]] = []
    omnibus_rows: list[dict[str, object]] = []
    posthoc_rows: list[dict[str, object]] = []

    datasets_in_order = list(dict.fromkeys(frame["dataset"].astype(str)))
    rng = np.random.default_rng(args.bootstrap_seed)
    for dataset_name in datasets_in_order:
        subset = frame.loc[frame["dataset"].astype(str) == dataset_name].copy()
        pivot = subset.pivot(
            index="seed", columns="activation", values="test_accuracy_percent"
        ).sort_index()
        if pivot.isna().any().any():
            raise ValueError(f"Incomplete activation-by-seed grid for {dataset_name}")
        if "oswish" not in pivot or "relu" not in pivot:
            raise ValueError(f"{dataset_name} requires both oswish and relu columns")

        for activation in pivot.columns:
            values = pivot[activation].to_numpy(dtype=float)
            descriptive_rows.append(
                {
                    "dataset": dataset_name,
                    "activation": activation,
                    "n_seeds": len(values),
                    "mean_accuracy_percent": values.mean(),
                    "sample_sd_percent": values.std(ddof=1),
                }
            )

        primary_diff = (
            pivot["oswish"].to_numpy(dtype=float)
            - pivot["relu"].to_numpy(dtype=float)
        )
        ci_low, ci_high = bootstrap_mean_ci(primary_diff, args.bootstrap_samples, rng)
        statistic, raw_p = paired_wilcoxon(primary_diff)
        primary_rows.append(
            {
                "dataset": dataset_name,
                "comparison": "oswish-relu",
                "n_pairs": len(primary_diff),
                "mean_difference_percentage_points": primary_diff.mean(),
                "sample_sd_difference": primary_diff.std(ddof=1),
                "bootstrap_95_ci_low": ci_low,
                "bootstrap_95_ci_high": ci_high,
                "wilcoxon_statistic": statistic,
                "wilcoxon_raw_p": raw_p,
                "rank_biserial": paired_rank_biserial(primary_diff),
            }
        )

        activation_names = list(pivot.columns)
        if len(activation_names) >= 3:
            friedman = stats.friedmanchisquare(
                *(pivot[name].to_numpy(dtype=float) for name in activation_names)
            )
            omnibus_rows.append(
                {
                    "dataset": dataset_name,
                    "n_seeds": len(pivot),
                    "n_methods": len(activation_names),
                    "methods": ";".join(activation_names),
                    "friedman_chi_square": float(friedman.statistic),
                    "friedman_p": float(friedman.pvalue),
                }
            )

            dataset_posthoc: list[dict[str, object]] = []
            for activation in activation_names:
                if activation == "oswish":
                    continue
                differences = (
                    pivot["oswish"].to_numpy(dtype=float)
                    - pivot[activation].to_numpy(dtype=float)
                )
                statistic, raw_p = paired_wilcoxon(differences)
                dataset_posthoc.append(
                    {
                        "dataset": dataset_name,
                        "comparison": f"oswish-{activation}",
                        "n_pairs": len(differences),
                        "mean_difference_percentage_points": differences.mean(),
                        "wilcoxon_statistic": statistic,
                        "wilcoxon_raw_p": raw_p,
                        "rank_biserial": paired_rank_biserial(differences),
                    }
                )
            adjusted = multipletests(
                [row["wilcoxon_raw_p"] for row in dataset_posthoc], method="holm"
            )[1]
            for row, adjusted_p in zip(dataset_posthoc, adjusted):
                row["holm_adjusted_p_within_dataset"] = float(adjusted_p)
            posthoc_rows.extend(dataset_posthoc)

    primary_adjusted = multipletests(
        [row["wilcoxon_raw_p"] for row in primary_rows], method="holm"
    )[1]
    for row, adjusted_p in zip(primary_rows, primary_adjusted):
        row["holm_adjusted_p_across_primary_datasets"] = float(adjusted_p)

    write_dataframe(pd.DataFrame(descriptive_rows), output_dir / "classification_descriptive.csv")
    write_dataframe(pd.DataFrame(primary_rows), output_dir / "classification_primary.csv")
    write_dataframe(pd.DataFrame(omnibus_rows), output_dir / "classification_friedman.csv")
    write_dataframe(pd.DataFrame(posthoc_rows), output_dir / "classification_posthoc.csv")


def build_vgg13(num_classes: int) -> nn.Module:
    model = models.vgg13(weights=None)
    final_layer = model.classifier[-1]
    if not isinstance(final_layer, nn.Linear):
        raise TypeError("Unexpected torchvision VGG-13 classifier")
    model.classifier[-1] = nn.Linear(final_layer.in_features, num_classes)
    return model


def replace_relu(module: nn.Module, placement: str) -> int:
    feature_relus = [
        name for name, child in module.features.named_children() if isinstance(child, nn.ReLU)
    ]
    classifier_relus = [
        name for name, child in module.classifier.named_children() if isinstance(child, nn.ReLU)
    ]
    targets: list[tuple[nn.Sequential, str]] = []
    if placement in {"F", "FL", "all"}:
        targets.append((module.features, feature_relus[0]))
    if placement in {"L", "FL"}:
        targets.append((module.classifier, classifier_relus[-1]))
    if placement == "FC":
        targets.extend((module.classifier, name) for name in classifier_relus)
    if placement == "all":
        targets.extend((module.features, name) for name in feature_relus[1:])
        targets.extend((module.classifier, name) for name in classifier_relus)

    for parent, name in targets:
        parent[int(name)] = OSwish()
    return len(targets)


def benchmark_once(args: argparse.Namespace) -> dict[str, object]:
    set_seed(args.repeat_id)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA benchmark requested but CUDA is unavailable")
    model = build_vgg13(args.num_classes)
    replaced = 0
    if args.placement != "ReLU":
        replaced = replace_relu(model, args.placement)
    model = model.to(device).eval()
    inputs = torch.randn(
        args.batch_size,
        3,
        args.input_size,
        args.input_size,
        device=device,
    )

    with torch.inference_mode():
        for _ in range(args.warmup):
            model(inputs)
        synchronize(device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        for _ in range(args.iterations):
            model(inputs)
        synchronize(device)
        elapsed = time.perf_counter() - started

    samples = args.batch_size * args.iterations
    peak_memory_mb: object = ""
    if device.type == "cuda":
        peak_memory_mb = f"{torch.cuda.max_memory_allocated(device) / 2**20:.6f}"
    return {
        "repeat_id": args.repeat_id,
        "order_index": args.order_index,
        "placement": args.placement,
        "replaced_activation_count": replaced,
        "device": str(device),
        "gpu_name": gpu_name(device),
        "batch_size": args.batch_size,
        "input_size": args.input_size,
        "num_classes": args.num_classes,
        "warmup_iterations": args.warmup,
        "measured_iterations": args.iterations,
        "latency_ms_per_batch": f"{1000.0 * elapsed / args.iterations:.6f}",
        "throughput_samples_per_s": f"{samples / elapsed:.6f}",
        "peak_memory_mb": peak_memory_mb,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_version": torch.version.cuda or "",
        "cudnn_version": torch.backends.cudnn.version() or "",
        "completed_utc": utc_now(),
    }


def run_benchmark_worker(args: argparse.Namespace) -> None:
    row = benchmark_once(args)
    append_unique_row(
        Path(args.output),
        BENCHMARK_FIELDS,
        ("repeat_id", "placement"),
        row,
    )


def mean_sd_ci(values: pd.Series) -> dict[str, float]:
    array = values.to_numpy(dtype=float)
    mean = float(array.mean())
    sd = float(array.std(ddof=1)) if len(array) > 1 else float("nan")
    if len(array) > 1:
        half_width = float(stats.t.ppf(0.975, len(array) - 1) * sd / np.sqrt(len(array)))
        low, high = mean - half_width, mean + half_width
    else:
        low = high = float("nan")
    return {"mean": mean, "sd": sd, "ci_low": low, "ci_high": high}


def analyze_benchmark(source: Path, output: Path, placements: list[str]) -> None:
    frame = pd.read_csv(source)
    duplicate_mask = frame.duplicated(["repeat_id", "placement"], keep=False)
    if duplicate_mask.any():
        raise ValueError("Duplicate repeat_id/placement rows in deployment benchmark")
    rows: list[dict[str, object]] = []
    for placement in placements:
        subset = frame.loc[frame["placement"] == placement]
        if subset.empty:
            raise ValueError(f"No deployment observations for {placement}")
        latency = mean_sd_ci(subset["latency_ms_per_batch"])
        throughput = mean_sd_ci(subset["throughput_samples_per_s"])
        memory = mean_sd_ci(subset["peak_memory_mb"])
        row: dict[str, object] = {"placement": placement, "n_repeats": len(subset)}
        for prefix, summary in (
            ("latency_ms_per_batch", latency),
            ("throughput_samples_per_s", throughput),
            ("peak_memory_mb", memory),
        ):
            for suffix, value in summary.items():
                row[f"{prefix}_{suffix}"] = value
        rows.append(row)
    write_dataframe(pd.DataFrame(rows), output)


def collect_environment(args: argparse.Namespace) -> dict[str, object]:
    device = torch.device(args.device)
    gpu: dict[str, object] = {}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        gpu = {
            "name": properties.name,
            "total_memory_mb": properties.total_memory / 2**20,
            "compute_capability": f"{properties.major}.{properties.minor}",
        }
    try:
        driver = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        driver = ""
    return {
        "created_utc": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "nvidia_driver": driver,
        "gpu": gpu,
        "benchmark": {
            "device": args.device,
            "batch_size": args.batch_size,
            "input_size": args.input_size,
            "num_classes": args.num_classes,
            "warmup_iterations": args.warmup,
            "measured_iterations": args.iterations,
            "repeats": args.repeats,
            "placements": args.placements,
            "order_seed": args.order_seed,
        },
    }


def run_benchmark(args: argparse.Namespace) -> None:
    output = Path(args.output).resolve()
    summary = Path(args.summary_output).resolve()
    environment = Path(args.environment_output).resolve()
    if output.exists() and not args.resume:
        raise FileExistsError(
            f"{output} already exists. Use a new run directory or pass --resume."
        )
    existing = read_existing_keys(
        output, BENCHMARK_FIELDS, ("repeat_id", "placement")
    )
    environment.parent.mkdir(parents=True, exist_ok=True)
    environment.write_text(
        json.dumps(collect_environment(args), indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print(f"wrote {environment}")

    total = args.repeats * len(args.placements)
    completed = 0
    for repeat_id in range(args.repeats):
        order = list(args.placements)
        random.Random(args.order_seed + repeat_id).shuffle(order)
        for order_index, placement in enumerate(order):
            completed += 1
            key = (str(repeat_id), placement)
            if key in existing:
                print(f"[{completed}/{total}] skip existing repeat={repeat_id} {placement}")
                continue
            print(f"[{completed}/{total}] repeat={repeat_id} placement={placement}", flush=True)
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "_benchmark-worker",
                "--device",
                args.device,
                "--batch-size",
                str(args.batch_size),
                "--input-size",
                str(args.input_size),
                "--num-classes",
                str(args.num_classes),
                "--warmup",
                str(args.warmup),
                "--iterations",
                str(args.iterations),
                "--placement",
                placement,
                "--repeat-id",
                str(repeat_id),
                "--order-index",
                str(order_index),
                "--output",
                str(output),
            ]
            subprocess.run(command, check=True)
            existing.add(key)

    analyze_benchmark(output, summary, list(args.placements))


def add_benchmark_measurement_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--input-size", type=int, default=32)
    parser.add_argument("--num-classes", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    classification = subparsers.add_parser(
        "classification", help="run matched-seed MNIST or Fashion-MNIST experiments"
    )
    classification.add_argument(
        "--dataset", choices=["MNIST", "FashionMNIST"], required=True
    )
    classification.add_argument("--data-root", default="data")
    classification.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    classification.add_argument("--epochs", type=int, default=15)
    classification.add_argument("--batch-size", type=int, default=512)
    classification.add_argument("--learning-rate", type=float, default=0.004)
    classification.add_argument("--num-workers", type=int, default=0)
    classification.add_argument("--seeds", type=int, nargs="+", required=True)
    classification.add_argument(
        "--activations",
        nargs="+",
        choices=sorted(ACTIVATIONS),
        default=sorted(ACTIVATIONS),
    )
    classification.add_argument(
        "--output", default="results/classification_seed_results.csv"
    )
    classification.set_defaults(func=run_classification)

    analysis = subparsers.add_parser(
        "analyze-classification", help="compute paired and multi-method statistics"
    )
    analysis.add_argument("--input", default="results/classification_seed_results.csv")
    analysis.add_argument("--output-dir", default="results")
    analysis.add_argument("--bootstrap-samples", type=int, default=20000)
    analysis.add_argument("--bootstrap-seed", type=int, default=20260810)
    analysis.set_defaults(func=run_classification_analysis)

    benchmark = subparsers.add_parser(
        "benchmark", help="run isolated repeated VGG-13 deployment measurements"
    )
    add_benchmark_measurement_args(benchmark)
    benchmark.add_argument("--repeats", type=int, default=30)
    benchmark.add_argument(
        "--placements",
        nargs="+",
        choices=["ReLU", "F", "L", "FL", "FC", "all"],
        default=["ReLU", "F", "FL", "all"],
    )
    benchmark.add_argument("--order-seed", type=int, default=20260810)
    benchmark.add_argument("--output", default="results/deployment_benchmark_raw.csv")
    benchmark.add_argument(
        "--summary-output", default="results/deployment_benchmark_summary.csv"
    )
    benchmark.add_argument(
        "--environment-output", default="results/deployment_environment.json"
    )
    benchmark.add_argument("--resume", action="store_true")
    benchmark.set_defaults(func=run_benchmark)

    worker = subparsers.add_parser("_benchmark-worker", help=argparse.SUPPRESS)
    add_benchmark_measurement_args(worker)
    worker.add_argument("--placement", choices=["ReLU", "F", "L", "FL", "FC", "all"], required=True)
    worker.add_argument("--repeat-id", type=int, required=True)
    worker.add_argument("--order-index", type=int, required=True)
    worker.add_argument("--output", required=True)
    worker.set_defaults(func=run_benchmark_worker)

    return parser.parse_args()


if __name__ == "__main__":
    parsed_args = parse_args()
    parsed_args.func(parsed_args)
