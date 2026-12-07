import csv
import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from .evaluation import METRICS, as_label_vector

#one row per fold in cv_folds.csv, and one per row in cv_summary.csv
def save_cv_result(directory, configuration, folds, summary):
    if not folds or [fold["fold"] for fold in folds] != list(range(1, len(folds) + 1)):
        raise ValueError("CV results must contain sequential fold numbers starting at 1.")

    fields = _configuration_fields(configuration)
    configuration_id = fields["configuration_id"]
    for metric in METRICS:
        fields[f"{metric}_mean"], fields[f"{metric}_std"] = summary[metric]
    details = (dict(fold, configuration_id=configuration_id) for fold in folds)
    _save_result(directory, "cv_folds.csv", "cv_summary.csv",
                 ("configuration_id", "fold", *METRICS), details, fields)

#one row per test image in test_predictions.csv, and one row for selected config in test_results.csv
def save_test_result(directory, configuration, y_true, y_pred, accuracy,
                     training_seconds, prediction_seconds, extra_metrics):
    y_true, y_pred = as_label_vector(y_true), as_label_vector(y_pred)
    if not len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("Test labels and predictions must have the same nonzero length.")

    fields = _configuration_fields(configuration)
    configuration_id = fields["configuration_id"]
    fields.update(accuracy=accuracy, training_seconds=training_seconds,
                  prediction_seconds=prediction_seconds)
    if fields.keys() & extra_metrics.keys():
        raise ValueError("Extra test metrics must have unique names.")
    fields.update(extra_metrics)
    details = (
        dict(configuration_id=configuration_id, sample_index=index, y_true=truth, y_pred=prediction)
        for index, (truth, prediction) in enumerate(zip(y_true, y_pred))
    )
    _save_result(directory, "test_predictions.csv", "test_results.csv",
                 ("configuration_id", "sample_index", "y_true", "y_pred"), details, fields)


def _configuration_fields(configuration):
    hyperparameters = json.dumps(
        configuration, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
    )
    return {
        "configuration_id": sha256(hyperparameters.encode("utf-8")).hexdigest(),
        "hyperparameters": hyperparameters,
    }


def _save_result(directory, detail_name, summary_name, detail_columns, details, summary):
    directory.mkdir(parents=True, exist_ok=True)
    detail_path = directory / detail_name
    summary_path = directory / summary_name
    summary_columns = tuple(summary)
    configuration_id = summary["configuration_id"]
    saved_details = _read_rows(detail_path, detail_columns)
    saved_summaries = _read_rows(summary_path, summary_columns)
    other_details = [row for row in saved_details if row["configuration_id"] != configuration_id]
    other_summaries = [row for row in saved_summaries if row["configuration_id"] != configuration_id]

    # Publish the summary only after its detail rows are saved.
    if len(other_summaries) != len(saved_summaries):
        _write_rows(summary_path, summary_columns, other_summaries)
    _write_rows(detail_path, detail_columns, other_details, details)
    _write_rows(summary_path, summary_columns, other_summaries, (summary,))


def _read_rows(path, columns):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames != list(columns):
            raise ValueError(f"Unexpected CSV columns in {path}.")
        rows = list(reader)
        if any(None in row or None in row.values() or not row["configuration_id"] for row in rows):
            raise ValueError(f"Malformed CSV rows in {path}.")
        keys = {(row["configuration_id"], row.get("fold"), row.get("sample_index")) for row in rows}
        if len(keys) != len(rows):
            raise ValueError(f"Duplicate CSV records in {path}.")
        return rows


def _write_rows(path, columns, saved_rows, new_rows=()):
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, suffix=".tmp", delete=False,
        ) as output:
            temporary_path = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            writer.writerows(saved_rows)
            writer.writerows(new_rows)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
