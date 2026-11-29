import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.typing import ArrayLike
from torch import Tensor

from .evaluation import CandidateResult


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
METRICS = ("accuracy", "training_seconds", "prediction_seconds")


def save_cv_result[Configuration: Mapping[str, object]](
    classifier_family: str,
    result: CandidateResult[Configuration],
    *,
    results_root: Path = RESULTS_DIR,
) -> str:
    """Save one completed candidate and return its configuration ID.

    The summary stores the mean and population standard deviation for each
    metric. It is written after the folds. Re-saving replaces this candidate's
    rows. Hyperparameters must be JSON-compatible (NumPy scalars are supported).
    """
    fields = _configuration_fields(result["configuration"])
    configuration_id = fields["configuration_id"]
    summary: dict[str, object] = dict(fields)
    for metric in METRICS:
        mean, std = result["summary"][metric]
        summary[f"{metric}_mean"] = mean
        summary[f"{metric}_std"] = std

    directory = _family_directory(results_root, classifier_family)
    _save_rows(
        directory / "cv_folds.csv",
        ("configuration_id", "fold", *METRICS),
        configuration_id,
        (dict(fold, configuration_id=configuration_id) for fold in result["folds"]),
    )
    _save_rows(directory / "cv_summary.csv", tuple(summary), configuration_id, (summary,))
    return configuration_id


def save_test_result(
    classifier_family: str,
    configuration: Mapping[str, object],
    y_true: ArrayLike | Tensor,
    y_pred: ArrayLike | Tensor,
    accuracy: float,
    training_seconds: float,
    prediction_seconds: float,
    *,
    results_root: Path = RESULTS_DIR,
) -> str:
    """Save final test metrics and labels in input order, with zero-based sample indices."""
    true_labels, predicted_labels = _labels(y_true), _labels(y_pred)
    if len(true_labels) != len(predicted_labels):
        raise ValueError("True and predicted labels must have the same number of samples.")

    fields = _configuration_fields(configuration)
    configuration_id = fields["configuration_id"]
    metrics = dict(
        fields, accuracy=accuracy, training_seconds=training_seconds,
        prediction_seconds=prediction_seconds,
    )
    predictions = (
        {
            "configuration_id": configuration_id,
            "sample_index": index,
            "y_true": truth,
            "y_pred": prediction,
        }
        for index, (truth, prediction) in enumerate(zip(true_labels, predicted_labels, strict=True))
    )
    directory = _family_directory(results_root, classifier_family)
    _save_rows(
        directory / "test_predictions.csv",
        ("configuration_id", "sample_index", "y_true", "y_pred"),
        configuration_id,
        predictions,
    )
    _save_rows(directory / "test_results.csv", tuple(metrics), configuration_id, (metrics,))
    return configuration_id


def _configuration_fields(configuration: Mapping[str, object]) -> dict[str, str]:
    """Encode JSON-compatible hyperparameters and derive an ID independent of key order."""
    hyperparameters = json.dumps(
        dict(configuration),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        default=_numpy_scalar,
    )
    configuration_id = sha256(hyperparameters.encode("utf-8")).hexdigest()
    return {"configuration_id": configuration_id, "hyperparameters": hyperparameters}


def _numpy_scalar(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Hyperparameter value of type {type(value).__name__} is not JSON-compatible.")


def _labels(values: ArrayLike | Tensor) -> np.ndarray:
    if isinstance(values, Tensor):
        values = values.detach().cpu().numpy()
    labels = np.asarray(values)
    if labels.ndim != 1:
        raise ValueError("Expected a one-dimensional array of class labels.")
    return labels


def _family_directory(results_root: Path, classifier_family: str) -> Path:
    if classifier_family in ("", ".", "..") or Path(classifier_family).name != classifier_family:
        raise ValueError("Classifier family must be a single directory name.")
    directory = results_root / classifier_family
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _save_rows(
    path: Path,
    columns: Sequence[str],
    configuration_id: str,
    rows: Iterable[Mapping[str, object]],
) -> None:
    """Replace one configuration's rows and atomically publish the updated CSV."""
    retained = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != list(columns):
                raise ValueError(f"Unexpected CSV columns in {path}.")
            retained = [row for row in reader if row["configuration_id"] != configuration_id]

    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_path = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            writer.writerows(retained)
            writer.writerows(rows)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
