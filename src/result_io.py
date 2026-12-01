import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.typing import ArrayLike
from torch import Tensor

from .evaluation import CandidateResult, as_label_vector


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
METRICS = ("accuracy", "training_seconds", "prediction_seconds")


# Save one completed candidate's fold results and summary, then return its configuration ID
def save_cv_result[Configuration: Mapping[str, object]](
    classifier_family: str,
    result: CandidateResult[Configuration],
    *,
    results_root: Path = RESULTS_DIR,
) -> str:
    folds = result["folds"]
    if not folds or [fold["fold"] for fold in folds] != list(range(1, len(folds) + 1)):
        raise ValueError("CV results must contain sequential fold numbers starting at 1.")
    fields = _configuration_fields(result["configuration"])
    configuration_id = fields["configuration_id"]
    summary: dict[str, object] = dict(fields)
    for metric in METRICS:
        mean, std = result["summary"][metric]
        summary[f"{metric}_mean"] = mean
        summary[f"{metric}_std"] = std

    directory = _family_directory(results_root, classifier_family)
    _save_result(
        directory / "cv_folds.csv", directory / "cv_summary.csv",
        ("configuration_id", "fold", *METRICS),
        configuration_id,
        (dict(fold, configuration_id=configuration_id) for fold in folds), summary,
    )
    return configuration_id


# Save final test metrics and predictions in input order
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
    extra_metrics: Mapping[str, object] | None = None,
) -> str:
    true_labels, predicted_labels = as_label_vector(y_true), as_label_vector(y_pred)
    if true_labels.size == 0:
        raise ValueError("Test results require at least one sample.")
    if len(true_labels) != len(predicted_labels):
        raise ValueError("True and predicted labels must have the same number of samples.")

    fields = _configuration_fields(configuration)
    configuration_id = fields["configuration_id"]
    metrics = dict(
        fields, accuracy=accuracy, training_seconds=training_seconds,
        prediction_seconds=prediction_seconds,
    )
    if extra_metrics is not None:
        if metrics.keys() & extra_metrics.keys():
            raise ValueError("Extra test metrics must have unique names.")
        metrics.update(extra_metrics)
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
    _save_result(
        directory / "test_predictions.csv", directory / "test_results.csv",
        ("configuration_id", "sample_index", "y_true", "y_pred"),
        configuration_id, predictions, metrics,
    )
    return configuration_id


# Hash canonical JSON so reordering hyperparameter keys does not change the ID
def _configuration_fields(configuration: Mapping[str, object]) -> dict[str, str]:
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


# Convert NumPy scalars to JSON-compatible Python values
def _numpy_scalar(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Hyperparameter value of type {type(value).__name__} is not JSON-compatible.")


# Create the output directory for one classifier family
def _family_directory(results_root: Path, classifier_family: str) -> Path:
    if classifier_family in ("", ".", "..") or Path(classifier_family).name != classifier_family:
        raise ValueError("Classifier family must be a single directory name.")
    directory = results_root / classifier_family
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# Publish the summary last so only a completed set of detail rows is marked complete
def _save_result(
    detail_path: Path,
    summary_path: Path,
    detail_columns: Sequence[str],
    configuration_id: str,
    detail_rows: Iterable[Mapping[str, object]],
    summary: Mapping[str, object],
) -> None:
    summary_columns = tuple(summary)
    existing_summary = _read_rows(summary_path, summary_columns)
    existing_details = _read_rows(detail_path, detail_columns)
    retained_summary = [row for row in existing_summary if row["configuration_id"] != configuration_id]
    retained_details = [row for row in existing_details if row["configuration_id"] != configuration_id]

    # On replacement, withdraw the old summary before changing its detail rows
    if len(retained_summary) != len(existing_summary):
        _write_rows(summary_path, summary_columns, retained_summary)
    _write_rows(detail_path, detail_columns, retained_details, detail_rows)
    _write_rows(summary_path, summary_columns, retained_summary, (summary,))


# Validate the existing CSV before any file in the pair is replaced
def _read_rows(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    if not path.exists():
        return []

    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames != list(columns):
            raise ValueError(f"Unexpected CSV columns in {path}.")
        rows = []
        seen = set()
        for row in reader:
            if None in row or None in row.values() or not row["configuration_id"]:
                raise ValueError(f"Incomplete or malformed CSV row in {path} at line {reader.line_num}.")
            key = (row["configuration_id"], row.get("fold"), row.get("sample_index"))
            if key in seen:
                raise ValueError(f"Duplicate CSV record in {path} at line {reader.line_num}.")
            seen.add(key)
            rows.append(row)
        return rows


# Replace each CSV atomically using a temporary file in the same directory
def _write_rows(
    path: Path,
    columns: Sequence[str],
    existing_rows: Iterable[Mapping[str, object]],
    new_rows: Iterable[Mapping[str, object]] = (),
) -> None:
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
            writer.writerows(existing_rows)
            writer.writerows(new_rows)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
