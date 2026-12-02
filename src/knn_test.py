import csv
import json

import numpy as np
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_info, threadpool_limits

from .dataset import load_preprocessed_fashion_mnist
from .evaluation import as_label_vector, evaluate_test
from .knn import create_model, predict_labels, train_model
from .knn_experiment import NEIGHBOR_COUNTS
from .result_io import RESULTS_DIR, save_test_result


CLASSIFIER_FAMILY = "knn"


# Select and verify the winner from the saved CV summary
def read_winner() -> tuple[dict[str, int], float]:
    path = RESULTS_DIR / CLASSIFIER_FAMILY / "cv_summary.csv"
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source, strict=True)
        candidates = [
            (json.loads(row["hyperparameters"]), float(row["accuracy_mean"])) for row in rows
        ]

    candidates.sort(key=lambda candidate: candidate[0]["n_neighbors"])
    if tuple(configuration["n_neighbors"] for configuration, _ in candidates) != NEIGHBOR_COUNTS:
        raise ValueError("Expected one CV result for each k-NN candidate.")
    if not all(0 <= accuracy <= 1 for _, accuracy in candidates):
        raise ValueError("Expected valid mean CV accuracies.")

    # Keep the first candidate in ascending neighbor count when accuracies tie
    configuration, cv_accuracy = max(candidates, key=lambda candidate: candidate[1])
    if configuration != {"n_neighbors": 5} or cv_accuracy != 0.85645:
        raise ValueError(f"Unexpected CV winner {configuration!r} with mean accuracy {cv_accuracy!r}.")
    return configuration, cv_accuracy


# Fit and evaluate the verified configuration once on the official splits
def main() -> None:
    configuration, cv_accuracy = read_winner()
    print(f"Verified CV winner {configuration!r}. Mean accuracy {cv_accuracy!r}.", flush=True)
    X_train, y_train, X_test, y_test = load_preprocessed_fashion_mnist(download=False)
    if (X_train.shape, y_train.shape, X_test.shape, y_test.shape) != (
        (60_000, 784), (60_000,), (10_000, 784), (10_000,),
    ):
        raise ValueError("Expected the complete official Fashion-MNIST training and test splits.")
    for name, features, labels in (("Training", X_train, y_train), ("Test", X_test, y_test)):
        print(f"{name} features {features.shape}, labels {labels.shape}.", flush=True)
        print(
            f"{name} input array storage {(features.nbytes + labels.nbytes) / 2**20:.2f} MiB "
            f"(features {features.nbytes:,} bytes, labels {labels.nbytes:,} bytes).",
            flush=True,
        )

    with threadpool_limits(limits=1):
        native_threads = [pool["num_threads"] for pool in threadpool_info()]
        if any(threads != 1 for threads in native_threads):
            raise RuntimeError("Expected one thread per native pool.")
        print(f"scikit-learn {sklearn_version}. Native pool thread counts {native_threads}.", flush=True)
        print(f"Evaluating {configuration!r} on the official splits.", flush=True)
        model, predictions, accuracy, fit_seconds, predict_seconds = evaluate_test(
            X_train, y_train, X_test, y_test, configuration,
            create_model, train_model, predict_labels,
        )

    if (model.n_neighbors, model.weights, model.n_jobs) != (configuration["n_neighbors"], "uniform", 1):
        raise RuntimeError("Expected the selected neighbor count, uniform weights, and n_jobs=1.")
    search_algorithm, distance_metric = model._fit_method, model.effective_metric_
    if (search_algorithm, distance_metric) != ("brute", "euclidean"):
        raise RuntimeError("Expected brute-force search and Euclidean distance after fitting.")
    predictions = as_label_vector(predictions)
    if predictions.shape != (10_000,) or not np.isin(predictions, np.arange(10)).all():
        raise ValueError("Expected one class label in 0 through 9 for each test sample.")
    correct = int(np.count_nonzero(predictions == y_test))
    if accuracy != correct / len(y_test):
        raise RuntimeError("Test accuracy does not match the number of correct predictions.")

    metrics = {
        "cv_accuracy_mean": cv_accuracy,
        "training_samples": len(y_train),
        "test_samples": len(y_test),
        "correct_samples": correct,
        "incorrect_samples": len(y_test) - correct,
        "effective_search_algorithm": search_algorithm,
        "effective_distance_metric": distance_metric,
        "estimator_parameters": json.dumps(model.get_params(), sort_keys=True),
    }
    configuration_id = save_test_result(
        CLASSIFIER_FAMILY, configuration, y_test, predictions, accuracy, fit_seconds, predict_seconds,
        extra_metrics=metrics,
    )
    print(f"Saved test results for configuration {configuration_id}.", flush=True)
    print(f"Test accuracy {accuracy!r} ({accuracy:.4%}). "
          f"{correct:,} correct, {metrics['incorrect_samples']:,} incorrect.", flush=True)
    print(f"Fit {fit_seconds:.6f}s, predict {predict_seconds:.6f}s.", flush=True)
    print(f"Mean batch prediction cost {1_000 * predict_seconds / len(y_test):.6f} ms/sample.", flush=True)
    print(f"Effective search algorithm {search_algorithm}. Effective distance metric {distance_metric}.",
          flush=True)
    print(f"Estimator parameters {metrics['estimator_parameters']}.", flush=True)


if __name__ == "__main__":
    main()
