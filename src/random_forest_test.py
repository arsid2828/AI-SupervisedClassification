import csv
import json
from statistics import mean

import numpy as np
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_info, threadpool_limits

from .dataset import load_preprocessed_fashion_mnist
from .evaluation import as_label_vector, evaluate_test
from .random_forest import create_model, predict_labels, train_model
from .random_forest_experiment import TREE_COUNTS
from .result_io import RESULTS_DIR, save_test_result


CLASSIFIER_FAMILY = "random_forest"


# Select and verify the winner from the saved CV summary
def read_winner() -> tuple[dict[str, int], float]:
    path = RESULTS_DIR / CLASSIFIER_FAMILY / "cv_summary.csv"
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source, strict=True)
        candidates = [
            (json.loads(row["hyperparameters"]), float(row["accuracy_mean"])) for row in rows
        ]

    candidates.sort(key=lambda candidate: candidate[0]["n_estimators"])
    if tuple(configuration["n_estimators"] for configuration, _ in candidates) != TREE_COUNTS:
        raise ValueError("Expected one CV result for each Random Forest candidate.")
    if not all(0 <= accuracy <= 1 for _, accuracy in candidates):
        raise ValueError("Expected valid mean CV accuracies.")

    # Keep the first candidate in ascending tree count when accuracies tie
    configuration, cv_accuracy = max(candidates, key=lambda candidate: candidate[1])
    if configuration != {"n_estimators": 200} or cv_accuracy != 0.88625:
        raise ValueError(f"Unexpected CV winner {configuration!r} with mean accuracy {cv_accuracy!r}.")
    return configuration, cv_accuracy


# Fit and evaluate the verified configuration once on the official splits
def main() -> None:
    configuration, cv_accuracy = read_winner()
    print(f"Verified CV winner {configuration!r}. Mean accuracy {cv_accuracy!r}.", flush=True)
    X_train, y_train, X_test, y_test = load_preprocessed_fashion_mnist(download=False)
    if X_train.shape != (60_000, 784) or X_test.shape != (10_000, 784):
        raise ValueError("Expected the complete official Fashion-MNIST training and test splits.")
    print(f"Training features {X_train.shape}. Test features {X_test.shape}.", flush=True)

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

    if model.n_jobs != 1 or model.random_state != 42:
        raise RuntimeError("Expected n_jobs=1 and random_state=42.")
    trees = model.estimators_
    if len(trees) != configuration["n_estimators"]:
        raise RuntimeError("The fitted tree count does not match the selected configuration.")
    predictions = as_label_vector(predictions)
    if predictions.shape != (10_000,) or not np.isin(predictions, np.arange(10)).all():
        raise ValueError("Expected one class label in 0 through 9 for each test sample.")
    correct = int(np.count_nonzero(predictions == y_test))
    if accuracy != correct / len(y_test):
        raise RuntimeError("Test accuracy does not match the number of correct predictions.")

    depths = [tree.get_depth() for tree in trees]
    node_counts = [tree.tree_.node_count for tree in trees]
    metrics = {
        "cv_accuracy_mean": cv_accuracy,
        "training_samples": len(y_train),
        "test_samples": len(y_test),
        "correct_samples": correct,
        "incorrect_samples": len(y_test) - correct,
        "fitted_trees": len(trees),
        "mean_tree_depth": mean(depths),
        "max_tree_depth": max(depths),
        "mean_node_count": mean(node_counts),
        "total_node_count": sum(node_counts),
        "estimator_parameters": json.dumps(model.get_params(), sort_keys=True),
    }
    save_test_result(
        CLASSIFIER_FAMILY, configuration, y_test, predictions, accuracy, fit_seconds, predict_seconds,
        extra_metrics=metrics,
    )
    print(f"Saved test results. Accuracy {accuracy!r} ({accuracy:.4%}), "
          f"{correct:,}/{len(y_test):,} correct.", flush=True)
    print(f"Fit {fit_seconds:.6f}s, predict {predict_seconds:.6f}s.", flush=True)
    print(f"Fitted trees {len(trees)}. Depth mean {metrics['mean_tree_depth']}, max {max(depths)}. "
          f"Nodes per tree mean {metrics['mean_node_count']}, total {metrics['total_node_count']:,}.",
          flush=True)


if __name__ == "__main__":
    main()
