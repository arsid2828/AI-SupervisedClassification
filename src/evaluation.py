#how the project measures accuracy, training time and prediction time

from time import perf_counter
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from torch import Tensor

METRICS = ("accuracy", "training_seconds", "prediction_seconds")

#create 10 stratified folds using training labels, keeping class proportions
def create_cv_splits(y_train):
    splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    return list(splitter.split(np.arange(len(y_train)), y_train))


def as_label_vector(values):
    if isinstance(values, Tensor):
        values = values.detach().cpu().numpy()
    labels = np.asarray(values)
    if labels.ndim != 1:
        raise ValueError("Expected a one-dimensional array of class labels.")
    return labels

#compares labels
def classification_accuracy(y_true, y_pred):
    y_true = as_label_vector(y_true)
    y_pred = as_label_vector(y_pred)
    if y_true.size == 0:
        raise ValueError("Accuracy requires at least one sample.")
    return float(accuracy_score(y_true, y_pred))

#time elapsed
def time_call(operation, *args):
    start = perf_counter()
    result = operation(*args)
    return result, perf_counter() - start

#evaluate one configuration, for each fold creates a model
#returns folds containing accuracy and timing, and summary containing mean and std
def evaluate_cv(X_train, y_train, splits, classifier, configuration):
    if len(X_train) != len(y_train):
        raise ValueError("Training features and labels must have the same number of samples.")

    folds = []
    validation_sizes = set()
    for fold, (train_indices, validation_indices) in enumerate(splits, start=1):
        model = classifier.create_model(configuration)
        X_fit, y_fit = X_train[train_indices], y_train[train_indices]
        X_validation, y_validation = X_train[validation_indices], y_train[validation_indices]

        _, training_seconds = time_call(classifier.train_model, model, X_fit, y_fit)
        predictions, prediction_seconds = time_call(classifier.predict_labels, model, X_validation)
        folds.append({
            "fold": fold,
            "accuracy": classification_accuracy(y_validation, predictions),
            "training_seconds": training_seconds,
            "prediction_seconds": prediction_seconds,
        })
        validation_sizes.add(len(y_validation))
        del model, X_fit, y_fit, X_validation, y_validation, predictions

    if not folds:
        raise ValueError("Cross-validation requires at least one fold.")
    summary = {}
    for metric in METRICS:
        values = np.array([fold[metric] for fold in folds])
        summary[metric] = float(values.mean()), float(values.std(ddof=0))
    if len(validation_sizes) == 1:
        # Integer counts preserve exact accuracy ties between equally sized folds.
        fold_size = validation_sizes.pop()
        correct = sum(round(fold["accuracy"] * fold_size) for fold in folds)
        summary["accuracy"] = correct / (len(folds) * fold_size), summary["accuracy"][1]
    return folds, summary

#takes the config selected by experiments.py and build a fresh model and fits it on entire training set
def evaluate_test(X_train, y_train, X_test, y_test, classifier, configuration):
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError("Features and labels must have the same number of samples in each split.")

    model = classifier.create_model(configuration)
    _, training_seconds = time_call(classifier.train_model, model, X_train, y_train)
    predictions, prediction_seconds = time_call(classifier.predict_labels, model, X_test)
    accuracy = classification_accuracy(y_test, predictions)
    return model, predictions, accuracy, training_seconds, prediction_seconds
