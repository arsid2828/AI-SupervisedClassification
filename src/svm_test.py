import csv
import json

import numpy as np
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

from .dataset import load_preprocessed_fashion_mnist
from .evaluation import evaluate_test
from .result_io import save_test_result
from .svm import CACHE_SIZE_MB, create_model, predict_labels, train_model
from .svm_benchmark import THREAD_LIMIT, thread_settings
from .svm_experiment import SVM_RESULTS_DIR


EXPECTED_WINNERS = {
    "linear": {"kernel": "linear", "C": 0.1, "cache_size": CACHE_SIZE_MB},
    "poly": {
        "kernel": "poly", "C": 10.0, "degree": 2, "gamma": "scale",
        "coef0": 1.0, "cache_size": CACHE_SIZE_MB,
    },
    "rbf": {"kernel": "rbf", "C": 10.0, "gamma": 0.03, "cache_size": CACHE_SIZE_MB},
}


# Read the first full-precision CV winner and confirm the expected settings
def read_winner(kernel: str) -> dict[str, object]:
    path = SVM_RESULTS_DIR / kernel / "cv_summary.csv"
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, strict=True))
    selected = max(rows, key=lambda row: float(row["accuracy_mean"]))
    configuration = json.loads(selected["hyperparameters"])
    if configuration != EXPECTED_WINNERS[kernel]:
        raise ValueError(f"Unexpected CV winner for {kernel}: {configuration!r}")
    print(f"Verified CV winner {configuration!r}. Mean accuracy {selected['accuracy_mean']}.", flush=True)
    return configuration


# Fit and evaluate each verified configuration once on the official splits
def main() -> None:
    selected = {kernel: read_winner(kernel) for kernel in EXPECTED_WINNERS}
    X_train, y_train, X_test, y_test = load_preprocessed_fashion_mnist(download=False)
    if X_train.shape != (60_000, 784) or X_test.shape != (10_000, 784):
        raise ValueError("Expected the complete official Fashion-MNIST training and test splits.")

    with threadpool_limits(limits=THREAD_LIMIT):
        print(f"scikit-learn {sklearn_version}. Thread settings {thread_settings()}", flush=True)
        for kernel, configuration in selected.items():
            print(f"Evaluating {configuration!r}", flush=True)
            model, predictions, accuracy, fit_seconds, predict_seconds = evaluate_test(
                X_train, y_train, X_test, y_test, configuration,
                create_model, train_model, predict_labels,
            )
            correct = int(np.count_nonzero(predictions == y_test))
            metrics = {
                "training_samples": len(y_train),
                "test_samples": len(y_test),
                "correct_samples": correct,
                "incorrect_samples": len(y_test) - correct,
                "support_vectors": int(model.n_support_.sum()),
                "effective_gamma": None if kernel == "linear" else float(model._gamma),
                "estimator_parameters": json.dumps(model.get_params(), sort_keys=True),
            }
            save_test_result(
                kernel, configuration, y_test, predictions, accuracy, fit_seconds, predict_seconds,
                results_root=SVM_RESULTS_DIR, extra_metrics=metrics,
            )
            print(f"Saved {kernel}. Accuracy {accuracy:.4%}, fit {fit_seconds:.3f}s, "
                  f"predict {predict_seconds:.3f}s. Details {metrics!r}", flush=True)
            del model, predictions


if __name__ == "__main__":
    main()
