import time
from collections.abc import Callable, Iterable
from functools import partial
from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from torch import Tensor


def create_cv_splits(y_train: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ten (training, validation) index pairs for the official training labels."""
    splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    sample_indices = np.arange(len(y_train))
    return list(splitter.split(sample_indices, y_train))


def classification_accuracy(y_true: ArrayLike | Tensor, y_pred: ArrayLike | Tensor) -> float:
    """Return the fraction of correct predictions for two sequences of class labels.

    For PyTorch logits, pass the predicted labels from logits.argmax(dim=1).
    """
    if isinstance(y_true, Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    if len(y_true) == 0:
        raise ValueError("Accuracy requires at least one sample.")
    return float(accuracy_score(y_true, y_pred))


def summarize_cv_accuracy(scores: ArrayLike) -> tuple[float, float]:
    """Return the unweighted mean and population standard deviation of fold accuracies.

    Each score is a fraction in [0, 1]. The standard deviation uses ddof=0,
    so the variance divides by the number of scores.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Expected a non-empty one-dimensional sequence of accuracy scores.")
    if not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Accuracy scores must be finite values in [0, 1].")
    return float(values.mean()), float(values.std(ddof=0))


def time_call[**Parameters, Result](
    operation: Callable[Parameters, Result],
    /,
    *args: Parameters.args,
    **kwargs: Parameters.kwargs,
) -> tuple[Result, float]:
    """Run an operation once and return its result and elapsed wall-clock seconds.

    Time training and prediction in separate calls. Keep dataset loading,
    shared preprocessing, metric calculation, and result saving outside them.
    """
    start = time.perf_counter()
    result = operation(*args, **kwargs)
    return result, time.perf_counter() - start


def evaluate_cv[Model](
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    model_factory: Callable[[], Model],
    train_model: Callable[[Model, np.ndarray, np.ndarray], object],
    predict_labels: Callable[[Model, np.ndarray], ArrayLike | Tensor],
) -> tuple[list[dict[str, int | float]], dict[str, tuple[float, float]]]:
    """Evaluate one configuration on precomputed splits of the training set.

    The factory creates a new model on each call. The training callable fits
    that model in place, and the prediction callable returns class labels.
    Return one result per fold and (mean, population std) for each metric.
    """
    if len(X_train) != len(y_train):
        raise ValueError("Training features and labels must have the same number of samples.")

    fold_results: list[dict[str, int | float]] = []
    for fold, (train_indices, validation_indices) in enumerate(cv_splits, start=1):
        model = model_factory()
        X_fit, y_fit = X_train[train_indices], y_train[train_indices]
        X_validation = X_train[validation_indices]
        y_validation = y_train[validation_indices]

        _, training_seconds = time_call(train_model, model, X_fit, y_fit)
        predictions, prediction_seconds = time_call(predict_labels, model, X_validation)
        fold_results.append({
            "fold": fold,
            "accuracy": classification_accuracy(y_validation, predictions),
            "training_seconds": training_seconds,
            "prediction_seconds": prediction_seconds,
        })

    summary = {
        "accuracy": summarize_cv_accuracy([result["accuracy"] for result in fold_results]),
    }
    for metric in ("training_seconds", "prediction_seconds"):
        values = np.array([result[metric] for result in fold_results])
        summary[metric] = float(values.mean()), float(values.std(ddof=0))

    return fold_results, summary


class CandidateResult[Configuration](TypedDict):
    """Cross-validation results for one hyperparameter configuration."""

    configuration: Configuration
    folds: list[dict[str, int | float]]
    summary: dict[str, tuple[float, float]]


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
) -> tuple[Configuration, list[CandidateResult[Configuration]]]:
    """Evaluate candidates in order and return the winner and all CV results.

    The factory receives a configuration and creates a new model for each fold.
    The highest mean validation accuracy wins, with exact ties resolved in
    favor of the first candidate. Progress is printed for each candidate.
    If provided, the callback receives each completed result before the next
    candidate starts.
    """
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
        )
        result: CandidateResult[Configuration] = {
            "configuration": configuration, "folds": folds, "summary": summary,
        }
        results.append(result)
        if on_candidate_complete is not None:
            on_candidate_complete(result)
        print(f"{progress} Mean CV accuracy {summary['accuracy'][0]:.4f}", flush=True)

    best = max(results, key=lambda result: result["summary"]["accuracy"][0])
    return best["configuration"], results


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
    """Fit a fresh model on the full training set and evaluate independent test labels.

    The training callable fits the model in place. Return the trained model,
    predicted labels, test accuracy, training seconds, and prediction seconds.
    """
    if len(X_train) != len(y_train):
        raise ValueError("Training features and labels must have the same number of samples.")
    if len(X_test) != len(y_test):
        raise ValueError("Test features and labels must have the same number of samples.")

    model = model_factory(selected_configuration)
    _, training_seconds = time_call(train_model, model, X_train, y_train)
    predictions, prediction_seconds = time_call(predict_labels, model, X_test)
    accuracy = classification_accuracy(y_test, predictions)
    return model, predictions, accuracy, training_seconds, prediction_seconds
