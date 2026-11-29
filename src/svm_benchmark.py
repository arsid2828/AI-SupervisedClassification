import csv
import json
import os
import sys
from argparse import ArgumentParser
from datetime import UTC, datetime

import numpy as np
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_info, threadpool_limits

from .dataset import load_preprocessed_fashion_mnist_training
from .evaluation import classification_accuracy, create_cv_splits, time_call
from .result_io import RESULTS_DIR
from .svm import create_model, predict_labels, train_model


BENCHMARK_PATH = RESULTS_DIR / "svm" / "benchmark.csv"
SAMPLE_SIZES = (2_000, 5_000, 10_000)
SEED = 42
CACHE_SIZE_MB = 200
THREAD_LIMIT = 1
CONFIGURATIONS = (
    {"kernel": "linear", "C": 1.0},
    {"kernel": "poly", "C": 1.0, "degree": 2, "gamma": "scale", "coef0": 1.0},
    {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
)


# Shuffle each class once and take longer prefixes for larger subsets
def create_balanced_subsets(
    y: np.ndarray, train_indices: np.ndarray
) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(SEED)
    train_labels = y[train_indices]
    by_class = [rng.permutation(train_indices[train_labels == label]) for label in range(10)]
    if min(map(len, by_class)) < max(SAMPLE_SIZES) // 10:
        raise ValueError("The training fold needs at least 1,000 samples of each class.")
    return {
        size: np.sort(np.concatenate([indices[:size // 10] for indices in by_class]))
        for size in SAMPLE_SIZES
    }


# Record the active native thread pools and their environment settings
def thread_settings() -> dict[str, object]:
    variables = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    return {
        "logical_cpus": os.cpu_count(),
        "thread_limit": THREAD_LIMIT,
        "thread_environment": json.dumps({name: os.environ.get(name) for name in variables}),
        "thread_pools": json.dumps([
            {key: value for key, value in pool.items() if key != "filepath"}
            for pool in threadpool_info()
        ]),
    }


# Append one completed experiment and close the file before the next fit
def save_result(row: dict[str, object]) -> None:
    with BENCHMARK_PATH.open("a", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=tuple(row))
        if output.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


# Time fit and prediction separately on the first stratified fold
def main(*, full_fold: bool = False) -> None:
    X, y = load_preprocessed_fashion_mnist_training()
    train_indices, validation_indices = create_cv_splits(y)[0]
    if len(validation_indices) != 6_000:
        raise ValueError("The benchmark requires the complete 6,000-sample validation fold.")
    if full_fold:
        if len(train_indices) != 54_000:
            raise ValueError("The benchmark requires the complete 54,000-sample training fold.")
        subsets = {len(train_indices): train_indices}
    else:
        subsets = create_balanced_subsets(y, train_indices)
    X_validation, y_validation = X[validation_indices], y[validation_indices]
    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(UTC).isoformat()
    total = len(subsets) * len(CONFIGURATIONS)
    experiment = failures = 0

    with threadpool_limits(limits=THREAD_LIMIT):
        threads = thread_settings()
        print(f"SVC cache size {CACHE_SIZE_MB} MB. Thread settings {threads}", flush=True)
        for size, indices in subsets.items():
            X_fit, y_fit = X[indices], y[indices]
            for configuration in CONFIGURATIONS:
                experiment += 1
                parameters = dict(configuration, cache_size=CACHE_SIZE_MB)
                kernel = parameters["kernel"]
                prefix = f"[{experiment}/{total}] {kernel}, n={size:,}"
                print(f"{prefix} starting with {parameters}", flush=True)
                try:
                    model = create_model(parameters)
                    _, training_seconds = time_call(train_model, model, X_fit, y_fit)
                    predictions, prediction_seconds = time_call(predict_labels, model, X_validation)
                    accuracy = classification_accuracy(y_validation, predictions)
                    support_vectors = int(model.n_support_.sum())
                except Exception as error:
                    failures += 1
                    print(f"{prefix} failed: {type(error).__name__}: {error}",
                          file=sys.stderr, flush=True)
                    continue

                save_result({
                    "run_id": run_id,
                    "kernel": kernel,
                    "hyperparameters": json.dumps(parameters, sort_keys=True),
                    "cache_size_mb": CACHE_SIZE_MB,
                    "training_samples": size,
                    "validation_samples": len(validation_indices),
                    "validation_accuracy": accuracy,
                    "training_seconds": training_seconds,
                    "prediction_seconds": prediction_seconds,
                    "support_vectors": support_vectors,
                    "sklearn_version": sklearn_version,
                    **threads,
                })
                print(f"{prefix} saved: accuracy={accuracy:.4f}, fit={training_seconds:.3f}s, "
                      f"predict={prediction_seconds:.3f}s, support vectors={support_vectors:,}",
                      flush=True)

    if failures:
        raise SystemExit(f"{failures}/{total} experiments failed. Completed rows are in {BENCHMARK_PATH}.")


if __name__ == "__main__":
    parser = ArgumentParser(description="Benchmark baseline SVM kernels on the first CV fold.")
    parser.add_argument("--full-fold", action="store_true", help="Use all 54,000 fold training samples.")
    main(full_fold=parser.parse_args().full_fold)
