import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .random_forest_analysis import plot_confusion
from .svm_analysis import (
    CV_STYLE, KERNELS, PROJECT_ROOT, SD_NOTE, STYLE, SVM_RESULTS,
    class_percentages, confusion_counts, read_csv,
)


RESULTS_DIR = PROJECT_ROOT / "results" / "knn"
FIGURES_DIR = PROJECT_ROOT / "figures" / "knn"
NEIGHBOR_COUNTS = (1, 3, 5, 7, 11, 15, 21)
FOLDS = 10
COLOR = "#0891B2"
ACCENT = "#155E75"
METRICS = (
    ("accuracy", "Accuracy", "%", 100),
    ("training_seconds", "Training time", "ms", 1_000),
    ("prediction_seconds", "Prediction time", "s", 1),
)


# Verify the CV summaries and select the highest full-precision accuracy
def validate_cv(validation_size: int) -> tuple[list[dict[str, str]], dict[str, str]]:
    rows = sorted(read_csv(RESULTS_DIR / "cv_summary.csv"),
                  key=lambda row: json.loads(row["hyperparameters"])["n_neighbors"])
    folds = read_csv(RESULTS_DIR / "cv_folds.csv")
    if len(rows) != len(NEIGHBOR_COUNTS) or len(folds) != len(NEIGHBOR_COUNTS) * FOLDS:
        raise ValueError("Expected seven CV configurations and 70 fold rows.")
    for k, row in zip(NEIGHBOR_COUNTS, rows, strict=True):
        canonical = json.dumps({"n_neighbors": k}, separators=(",", ":"))
        config_id = sha256(canonical.encode("utf-8")).hexdigest()
        if (row["hyperparameters"], row["configuration_id"]) != (canonical, config_id):
            raise ValueError(f"Unexpected configuration or SHA-256 ID for k={k}.")
        group = sorted((fold for fold in folds if fold["configuration_id"] == config_id),
                       key=lambda fold: int(fold["fold"]))
        if [int(fold["fold"]) for fold in group] != list(range(1, FOLDS + 1)):
            raise ValueError(f"Expected ten distinct folds for k={k}.")
        for metric, *_ in METRICS:
            values = np.array([float(fold[metric]) for fold in group])
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"Invalid {metric} values for k={k}.")
            mean = float(values.mean())
            if metric == "accuracy":
                correct = np.rint(values * validation_size)
                if np.any(values > 1) or not np.array_equal(values, correct / validation_size):
                    raise ValueError(f"Invalid fold accuracy for k={k}.")
                mean = int(correct.sum()) / (FOLDS * validation_size)
            elif np.any(values == 0):
                raise ValueError(f"Expected positive {metric} values for k={k}.")
            saved = float(row[f"{metric}_mean"]), float(row[f"{metric}_std"])
            if ((metric == "accuracy" and saved[0] != mean)
                    or not np.allclose(saved, (mean, values.std(ddof=0)), rtol=1e-12, atol=1e-12)):
                raise ValueError(f"CV summary disagrees with {metric} folds for k={k}.")
    return rows, max(rows, key=lambda row: float(row["accuracy_mean"]))


# Verify prediction indices and metrics, then count true and predicted labels
def test_counts(directory: Path, test: dict[str, str], support: np.ndarray) -> np.ndarray:
    rows = read_csv(directory / "test_predictions.csv")
    if len(rows) != 10_000 or len(rows) != int(test["test_samples"]):
        raise ValueError(f"{directory.name}: expected 10,000 independent test predictions.")
    if any(row["configuration_id"] != test["configuration_id"] or int(row["sample_index"]) != index
           for index, row in enumerate(rows)):
        raise ValueError(f"{directory.name}: prediction configuration or sample order disagrees.")
    labels = np.array([(int(row["y_true"]), int(row["y_pred"])) for row in rows])
    if np.any((labels < 0) | (labels >= len(support))):
        raise ValueError(f"{directory.name}: invalid Fashion-MNIST class ID.")
    counts = np.zeros((len(support), len(support)), dtype=int)
    np.add.at(counts, (labels[:, 0], labels[:, 1]), 1)
    correct = int(counts.trace())
    if (not np.array_equal(counts.sum(axis=1), support)
            or correct != int(test["correct_samples"])
            or len(rows) - correct != int(test["incorrect_samples"])
            or correct / len(rows) != float(test["accuracy"])):
        raise ValueError(f"{directory.name}: confusion counts disagree with saved test metrics.")
    return counts


# Plot three CV metrics and accuracy change on linear neighbor-count axes
def plot_cv(rows: list[dict[str, str]], selected: dict[str, str]) -> Figure:
    figure = Figure(figsize=(11, 8), layout="constrained")
    figure.suptitle("k-NN cross-validation on Fashion-MNIST", fontsize=16, fontweight="bold")
    winner = rows.index(selected)
    series = [
        (f"Mean {title.lower()}", f"{title} ({unit})",
         scale * np.array([float(row[f"{metric}_mean"]) for row in rows]),
         scale * np.array([float(row[f"{metric}_std"]) for row in rows]), metric != "accuracy")
        for metric, title, unit, scale in METRICS
    ]
    accuracy = series[0][2]
    series.append(("Accuracy change relative to k=1", "Change (percentage points)",
                   accuracy - accuracy[0], None, False))
    for ax, (title, ylabel, values, sd, zero_based) in zip(figure.subplots(2, 2).flat, series, strict=True):
        lower, upper = (values, values) if sd is None else (values - sd, values + sd)
        ax.errorbar(NEIGHBOR_COUNTS, values, yerr=sd, fmt="o-", color=COLOR,
                    linewidth=1.8, markersize=5, capsize=4)
        ax.plot(NEIGHBOR_COUNTS[winner], values[winner], "D", color=ACCENT, markersize=7, zorder=4)
        ax.annotate(f"{values[winner]:.3f}", (NEIGHBOR_COUNTS[winner], upper[winner]),
                    xytext=(0, 7), textcoords="offset points", ha="center", color=ACCENT)
        low = 0 if zero_based else min(lower)
        high = max(upper)
        padding = 0.16 * (high - low)
        ax.set(title=title, ylabel=ylabel, xlabel="Number of neighbors (k)",
               xlim=(0, 22), ylim=(0 if zero_based else low - padding / 2, high + padding))
        ax.set_xticks(NEIGHBOR_COUNTS)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="y")
        if sd is None:
            ax.axhline(0, color=STYLE["axes.edgecolor"], linewidth=1, zorder=0)
    figure.supxlabel(f"{SD_NOTE} · Diamond marks the selected configuration", fontsize=9.5)
    return figure


# Compare one CV fold mean with the independent test measurement
def plot_test(selected: dict[str, str], test: dict[str, str], validation_size: int) -> Figure:
    k = json.loads(selected["hyperparameters"])["n_neighbors"]
    training = int(test["training_samples"])
    figure = Figure(figsize=(12, 4), layout="constrained")
    figure.suptitle(f"Selected k-NN on Fashion-MNIST · k={k}", fontsize=14, fontweight="bold")
    axes = figure.subplots(1, 3, sharey=True)
    axes[0].set_yticks([0, 1], labels=[
        f"CV fold mean\n{training - validation_size:,} train · {validation_size:,} validation",
        f"Independent test\n{training:,} train · {int(test['test_samples']):,} test",
    ])
    axes[0].set_ylim(1.6, -0.6)
    for ax, (metric, title, unit, scale) in zip(axes, METRICS, strict=True):
        mean = scale * float(selected[f"{metric}_mean"])
        sd = scale * float(selected[f"{metric}_std"])
        final = scale * float(test[metric])
        if metric == "accuracy":
            ax.errorbar(mean, 0, xerr=sd, fmt="o", markerfacecolor="white", color=COLOR, capsize=4)
            ax.plot(final, 1, "D", color=ACCENT)
            ax.set_xlim(min(final, mean - sd) - 0.25, max(final, mean + sd) + 0.65)
        else:
            ax.barh([0, 1], [mean, final], height=0.36, color=["#A5DFEB", COLOR])
            ax.errorbar(mean, 0, xerr=sd, fmt="none", ecolor=ACCENT, capsize=4)
            ax.set_xlim(0, 1.25 * max(mean + sd, final))
        for position, value, anchor in ((0, mean, mean + sd), (1, final, final)):
            ax.annotate(f"{value:.3f}", (anchor, position), xytext=(5, 0),
                        textcoords="offset points", va="center")
        ax.set(title=title, xlabel=f"{title} ({unit})")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="x")
    figure.supxlabel(f"{SD_NOTE} across CV folds", fontsize=9.5)
    return figure


# Report recall for all saved models and the most frequent k-NN errors
def report_classes(counts: np.ndarray, classes: list[dict[str, str]], names: list[str]) -> None:
    percentages = class_percentages(counts)
    recall = percentages.diagonal()
    comparisons = {}
    for kernel, name in KERNELS.items():
        test, = read_csv(SVM_RESULTS / kernel / "test_results.csv")
        comparisons[f"{name} SVM"] = class_percentages(confusion_counts(kernel, classes, test)).diagonal()
    forest_dir = RESULTS_DIR.parent / "random_forest"
    forest, = read_csv(forest_dir / "test_results.csv")
    comparisons["Random Forest"] = class_percentages(test_counts(forest_dir, forest, counts.sum(axis=1))).diagonal()
    print(" | ".join(["Class", "Correct", "Incorrect", "k-NN recall (%)", *comparisons]))
    for i, name in enumerate(names):
        print(" | ".join([name, str(counts[i, i]), str(counts[i].sum() - counts[i, i]),
                          f"{recall[i]:.1f}", *(f"{values[i]:.1f}" for values in comparisons.values())]))
    for label, value in (("Best", max(recall)), ("Worst", min(recall))):
        tied = ", ".join(name for name, result in zip(names, recall, strict=True) if result == value)
        print(f"{label} recall {tied} ({value:.1f}%).")
    directed = sorted((-counts[i, j], i, j) for i, j in np.ndindex(counts.shape) if i != j)
    print("True class | Predicted class | Count | Share of true class")
    for negative_count, i, j in directed[:10]:
        print(f"{names[i]} | {names[j]} | {-negative_count} | {percentages[i, j]:.1f}%")


# Report CV changes and compare observed cost with the scaling approximation
def report_costs(
    rows: list[dict[str, str]], selected: dict[str, str], test: dict[str, str], validation_size: int,
) -> None:
    accuracy, fit, predict = [np.array([float(row[f"{metric}_mean"]) for row in rows])
                              for metric, *_ in METRICS]
    print("k | CV accuracy | Change vs previous (pp) | Change vs k=1 (pp) | Mean fit (ms) | Mean predict (s)")
    for i, k in enumerate(NEIGHBOR_COUNTS):
        previous = f"{100 * (accuracy[i] - accuracy[i - 1]):+.4f}" if i else "-"
        print(f"{k} | {accuracy[i]:.4%} | {previous} | {100 * (accuracy[i] - accuracy[0]):+.4f} | "
              f"{1_000 * fit[i]:.6f} | {predict[i]:.6f}")
    print(f"CV mean time ranges across k: fit {1_000 * min(fit):.6f} to {1_000 * max(fit):.6f} ms, "
          f"predict {min(predict):.6f} to {max(predict):.6f} s.")
    print(f"k=21 / k=1 ratios: fit {fit[-1] / fit[0]:.6f}, prediction {predict[-1] / predict[0]:.6f}.")
    winner = rows.index(selected)
    test_accuracy = float(test["accuracy"])
    final_fit, final_predict = float(test["training_seconds"]), float(test["prediction_seconds"])
    print(f"Test minus mean CV accuracy {100 * (test_accuracy - accuracy[winner]):+.4f} pp.")
    cv_fit, cv_predict = FOLDS * fit.sum(), FOLDS * predict.sum()
    for label, training, prediction in (("CV grid", cv_fit, cv_predict), ("Final test", final_fit, final_predict),
                                        ("Combined", cv_fit + final_fit, cv_predict + final_predict)):
        print(f"{label} prediction share of fit + prediction time {prediction / (training + prediction):.4%}.")
    training_size, test_size = int(test["training_samples"]), int(test["test_samples"])
    expected = predict[winner] * (training_size * test_size) / ((training_size - validation_size) * validation_size)
    print(f"Final / mean CV prediction time ratio {final_predict / predict[winner]:.6f}.")
    print(f"Brute-force scaling estimate {expected:.6f} s. Observed {final_predict:.6f} s. "
          f"Observed minus estimated {final_predict - expected:+.6f} s ({final_predict / expected - 1:+.4%}).")


# Validate the saved experiment and generate the three 300 DPI figures
def main() -> None:
    test, = read_csv(RESULTS_DIR / "test_results.csv")
    classes = sorted(read_csv(RESULTS_DIR.parent / "class_distribution.csv"),
                     key=lambda row: int(row["class_id"]))
    if [int(row["class_id"]) for row in classes] != list(range(10)):
        raise ValueError("Expected Fashion-MNIST classes in label order 0 through 9.")
    training_size = int(test["training_samples"])
    validation_size, remainder = divmod(training_size, FOLDS)
    if remainder or training_size != sum(int(row["train_count"]) for row in classes):
        raise ValueError("Saved training count disagrees with the class distribution or equal fold sizes.")
    rows, selected = validate_cv(validation_size)
    if (test["configuration_id"] != selected["configuration_id"]
            or test["hyperparameters"] != selected["hyperparameters"]
            or float(test["cv_accuracy_mean"]) != float(selected["accuracy_mean"])):
        raise ValueError("The test result must match the full-precision CV winner.")
    names = [row["class_name"] for row in classes]
    counts = test_counts(RESULTS_DIR, test, np.array([int(row["test_count"]) for row in classes]))
    print(f"Validated 70 folds, population SDs, SHA-256 IDs, and 10,000 ordered predictions. "
          f"CV winner {selected['hyperparameters']} at {selected['accuracy_mean']}.")
    report_costs(rows, selected, test, validation_size)
    report_classes(counts, classes, names)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with rc_context(CV_STYLE):
        plot_cv(rows, selected).savefig(FIGURES_DIR / "knn_cv_overview.png", dpi=300, facecolor="white")
    with rc_context(STYLE):
        plot_test(selected, test, validation_size).savefig(
            FIGURES_DIR / "knn_test_comparison.png", dpi=300, facecolor="white",
        )
        confusion = plot_confusion(counts, names)
        confusion.axes[0].set_title("k-NN test-set confusion matrix")
        confusion.savefig(FIGURES_DIR / "knn_confusion_matrix.png", dpi=300, facecolor="white")
    print(f"Saved three figures to {FIGURES_DIR.relative_to(PROJECT_ROOT)}.")


if __name__ == "__main__":
    main()
