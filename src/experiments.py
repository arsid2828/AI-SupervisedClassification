#the runner, this file decides which configurations to try, evaluation.py measures them, then picks the winners

import argparse
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from . import knn, mlp, random_forest, svm
from .dataset import load_preprocessed_fashion_mnist
from .evaluation import create_cv_splits, evaluate_cv, evaluate_test
from .result_io import save_cv_result, save_test_result


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "reproduced_results"
SVM_C = (0.1, 1.0, 10.0)
RBF_GAMMAS = (0.003, 0.03)
TREE_COUNTS = (10, 25, 50, 100, 200)
NEIGHBOR_COUNTS = (1, 3, 5, 7, 11, 15, 21)
HIDDEN_ARCHITECTURES = ((128,), (256,), (512,), (128, 128), (256, 256), (512, 512))

#tries each config
def evaluate_candidates(classifier, configurations, X_train, y_train, splits, directory):
    scores = []
    for configuration in configurations:
        print(f"Cross-validating {configuration}", flush=True)
        folds, summary = evaluate_cv(X_train, y_train, splits, classifier, configuration)
        save_cv_result(directory, configuration, folds, summary)
        scores.append((configuration, summary["accuracy"][0]))
    return scores


def best_configuration(scores):
    # With equal full-precision accuracies, max retains the first configuration.
    return max(scores, key=lambda score: score[1])

#for one classifier or kernel, calls evaluates_candidates to run cross-val, and then best_configuration to select winner
def run_model(classifier, configurations, data, splits, directory):
    X_train, y_train, X_test, y_test = data
    scores = evaluate_candidates(classifier, configurations, X_train, y_train, splits, directory)
    if classifier is svm and configurations[0]["kernel"] == "rbf":
        # Keep the best C from the scale sweep, then rank both stages together.
        best_scale, _ = best_configuration(scores)
        gamma_configurations = [dict(best_scale, gamma=gamma) for gamma in RBF_GAMMAS]
        scores.extend(
            evaluate_candidates(classifier, gamma_configurations, X_train, y_train, splits, directory)
        )

    selected, cv_accuracy = best_configuration(scores)
    model, predictions, accuracy, fit_seconds, predict_seconds = evaluate_test(
        X_train, y_train, X_test, y_test, classifier, selected,
    )
    correct = int(np.count_nonzero(predictions == y_test))
    metrics = {}
    if classifier is not svm:
        metrics["cv_accuracy_mean"] = cv_accuracy
    metrics.update(
        training_samples=len(y_train), test_samples=len(y_test),
        correct_samples=correct, incorrect_samples=len(y_test) - correct,
    )
    if classifier is mlp:
        metrics.update(mlp.test_metrics(
            model, X_train.nbytes + y_train.nbytes, X_test.nbytes + y_test.nbytes,
            predict_seconds, len(y_test),
        ))
    else:
        metrics.update(classifier.test_metrics(model))
    save_test_result(directory, selected, y_test, predictions, accuracy,
                     fit_seconds, predict_seconds, metrics)
    print(f"{directory.name} selected {selected} (CV {cv_accuracy:.4%}, test {accuracy:.4%})",
          flush=True)

#build the configurations
def run_experiments(model, data, splits, directory):
    with threadpool_limits(limits=1):
        if any(pool["num_threads"] != 1 for pool in threadpool_info()):
            raise RuntimeError("Expected one thread per native pool.")
        if model in ("all", "mlp") and (torch.get_num_threads(), torch.get_num_interop_threads()) != (1, 1):
            raise RuntimeError("Expected one intra-op and one inter-op PyTorch thread.")

        if model in ("all", "svm"):
            for kernel, settings in (
                ("linear", {}),
                ("poly", {"degree": 2, "coef0": 1.0, "gamma": "scale"}),
                ("rbf", {"gamma": "scale"}),
            ):
                configurations = [
                    dict(settings, kernel=kernel, C=value, cache_size=svm.CACHE_SIZE_MB)
                    for value in SVM_C
                ]
                run_model(svm, configurations, data, splits, directory / "svm" / kernel)
        if model in ("all", "random_forest"):
            configurations = [{"n_estimators": count} for count in TREE_COUNTS]
            run_model(random_forest, configurations, data, splits, directory / "random_forest")
        if model in ("all", "knn"):
            configurations = [{"n_neighbors": count} for count in NEIGHBOR_COUNTS]
            run_model(knn, configurations, data, splits, directory / "knn")
        if model in ("all", "mlp"):
            configurations = [{"hidden_sizes": list(sizes)} for sizes in HIDDEN_ARCHITECTURES]
            run_model(mlp, configurations, data, splits, directory / "mlp")

#creates the 10cross-val splits and pass everything to run_experiments
def main():
    parser = argparse.ArgumentParser(description="Run Fashion-MNIST cross-validation and testing.")
    parser.add_argument("--model", default="all", choices=("all", "svm", "random_forest", "knn", "mlp"))
    args = parser.parse_args()

    if args.model in ("all", "mlp"):
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.set_num_threads(1)

    data = load_preprocessed_fashion_mnist()
    if tuple(array.shape for array in data) != ((60_000, 784), (60_000,), (10_000, 784), (10_000,)):
        raise ValueError("Expected the complete official Fashion-MNIST training and test splits.")
    splits = create_cv_splits(data[1])
    if len(splits) != 10 or any((len(train), len(valid)) != (54_000, 6_000) for train, valid in splits):
        raise ValueError("Expected ten folds with 54,000 training and 6,000 validation samples each.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    directory = Path(mkdtemp(prefix=f"{args.model}-", dir=OUTPUT_DIR))
    print(f"Saving measurements to {directory}", flush=True)
    run_experiments(args.model, data, splits, directory)


if __name__ == "__main__":
    main()
