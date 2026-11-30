import time
from collections.abc import Callable, Iterable
from functools import partial
from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from torch import Tensor


# Generate ten reproducible stratified splits from the training labels
def create_cv_splits(y_train: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    sample_indices = np.arange(len(y_train))
    return list(splitter.split(sample_indices, y_train))


# Convert a NumPy-compatible sequence or PyTorch tensor of class labels to a vector
def as_label_vector(values: ArrayLike | Tensor) -> np.ndarray:
    if isinstance(values, Tensor):
        values = values.detach().cpu().numpy()
    labels = np.asarray(values)
    if labels.ndim != 1:
        raise ValueError("Expected a one-dimensional array of class labels.")
    return labels


# Return the fraction of correct predictions
def classification_accuracy(y_true: ArrayLike | Tensor, y_pred: ArrayLike | Tensor) -> float:
    true_labels, predicted_labels = as_label_vector(y_true), as_label_vector(y_pred)
    if true_labels.size == 0:
        raise ValueError("Accuracy requires at least one sample.")
    return float(accuracy_score(true_labels, predicted_labels))


# Summarize fold accuracies as fractions using the mean and population standard deviation
def summarize_cv_accuracy(scores: ArrayLike) -> tuple[float, float]:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Expected a non-empty one-dimensional sequence of accuracy scores.")
    if not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Accuracy scores must be finite values in [0, 1].")
    return float(values.mean()), float(values.std(ddof=0))


# Run one operation and return its result and elapsed wall-clock seconds
def time_call[**Parameters, Result](
    operation: Callable[Parameters, Result],
    /,
    *args: Parameters.args,
    **kwargs: Parameters.kwargs,
) -> tuple[Result, float]:
    start = time.perf_counter()
    result = operation(*args, **kwargs)
    return result, time.perf_counter() - start


# Evaluate one configuration on precomputed splits with a fresh model for each fold
# The training callback fits in place and the prediction callback returns class labels
def evaluate_cv[Model](
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    model_factory: Callable[[], Model],
    train_model: Callable[[Model, np.ndarray, np.ndarray], object],
    predict_labels: Callable[[Model, np.ndarray], ArrayLike | Tensor],
    *,
    show_fold_progress: bool = False,
    on_fold_complete: Callable[[int, Model], object] | None = None,
) -> tuple[list[dict[str, int | float]], dict[str, tuple[float, float]]]:
    if len(X_train) != len(y_train):
        raise ValueError("Training features and labels must have the same number of samples.")

    fold_results: list[dict[str, int | float]] = []
    validation_sizes: set[int] = set()
    for fold, (train_indices, validation_indices) in enumerate(cv_splits, start=1):
        if show_fold_progress:
            print(f"  Fold {fold} starting", flush=True)
        model = model_factory()
        X_fit, y_fit = X_train[train_indices], y_train[train_indices]
        X_validation, y_validation = X_train[validation_indices], y_train[validation_indices]
        validation_sizes.add(len(y_validation))

        training_seconds = time_call(train_model, model, X_fit, y_fit)[1]
        predictions, prediction_seconds = time_call(predict_labels, model, X_validation)
        accuracy = classification_accuracy(y_validation, predictions)
        fold_results.append({
            "fold": fold,
            "accuracy": accuracy,
            "training_seconds": training_seconds,
            "prediction_seconds": prediction_seconds,
        })
        if show_fold_progress:
            print(f"  Fold {fold} complete. Accuracy {accuracy:.4%}, "
                  f"fit {training_seconds:.3f}s, predict {prediction_seconds:.3f}s", flush=True)
        if on_fold_complete is not None:
            on_fold_complete(fold, model)
        #release the copied arrays and fitted model before allocating the next fold
        del model, X_fit, y_fit, X_validation, y_validation, predictions

    accuracies = [result["accuracy"] for result in fold_results]
    mean_accuracy, accuracy_std = summarize_cv_accuracy(accuracies)
    if len(validation_sizes) == 1:
        # same size folds can use integer counts to preserve exact ties in the mean
        fold_size = validation_sizes.pop()
        correct = sum(round(accuracy * fold_size) for accuracy in accuracies)
        mean_accuracy = correct / (len(accuracies) * fold_size)
    summary = {"accuracy": (mean_accuracy, accuracy_std)}
    for metric in ("training_seconds", "prediction_seconds"):
        values = np.array([result[metric] for result in fold_results])
        summary[metric] = float(values.mean()), float(values.std(ddof=0))

    return fold_results, summary


# Store fold results and metric summaries for one hyperparameter configuration
class CandidateResult[Configuration](TypedDict):
    configuration: Configuration
    folds: list[dict[str, int | float]]
    summary: dict[str, tuple[float, float]]


# Evaluate candidates in order and report each completed result
# Return the configuration with the highest mean validation accuracy and all candidate results
def select_hyperparameters[Configuration, Model](
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    candidates: Iterable[Configuration],
    model_factory: Callable[[Configuration], Model],
    train_model: Callable[[Model, np.ndarray, np.ndarray], object],
    predict_labels: Callable[[Model, np.ndarray], ArrayLike | Tensor],
    *,
    on_candidate_complete: Callable[[CandidateResult[Configuration]], object] | None = None,
    show_fold_progress: bool = False,
    on_fold_complete: Callable[[int, Model], object] | None = None,
) -> tuple[Configuration, list[CandidateResult[Configuration]]]:
    configurations = list(candidates)
    if not configurations:
        raise ValueError("At least one hyperparameter configuration is required.")

    shared_splits = tuple(cv_splits)
    results: list[CandidateResult[Configuration]] = []
    for number, configuration in enumerate(configurations, start=1):
        progress = f"[{number}/{len(configurations)}]"
        print(f"{progress} Evaluating {configuration!r}", flush=True)
        folds, summary = evaluate_cv(
            X_train,
            y_train,
            shared_splits,
            partial(model_factory, configuration),
            train_model,
            predict_labels,
            show_fold_progress=show_fold_progress,
            on_fold_complete=on_fold_complete,
        )
        result: CandidateResult[Configuration] = {
            "configuration": configuration, "folds": folds, "summary": summary,
        }
        results.append(result)
        if on_candidate_complete is not None:
            on_candidate_complete(result)
        print(f"{progress} Mean CV accuracy {summary['accuracy'][0]:.4f}", flush=True)

    #max keeps the first result when mean validation accuracies are exactly equal.
    best = max(results, key=lambda result: result["summary"]["accuracy"][0])
    return best["configuration"], results


# Fit a fresh model on the full training split and score its predictions on the official test split
# Return the model, predicted labels, accuracy, and separate training and prediction times
def evaluate_test[Configuration, Model](
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    selected_configuration: Configuration,
    model_factory: Callable[[Configuration], Model],
    train_model: Callable[[Model, np.ndarray, np.ndarray], object],
    predict_labels: Callable[[Model, np.ndarray], ArrayLike | Tensor],
) -> tuple[Model, ArrayLike | Tensor, float, float, float]:
    if len(X_train) != len(y_train):
        raise ValueError("Training features and labels must have the same number of samples.")
    if len(X_test) != len(y_test):
        raise ValueError("Test features and labels must have the same number of samples.")

    model = model_factory(selected_configuration)
    training_seconds = time_call(train_model, model, X_train, y_train)[1]
    predictions, prediction_seconds = time_call(predict_labels, model, X_test)
    accuracy = classification_accuracy(y_test, predictions)
    return model, predictions, accuracy, training_seconds, prediction_seconds
