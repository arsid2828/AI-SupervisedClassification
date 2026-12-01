import json
from hashlib import sha256
from itertools import combinations

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, NullLocator, PercentFormatter

from .svm_analysis import (
    CV_STYLE, KERNELS, PROJECT_ROOT, SD_NOTE, STYLE, SVM_RESULTS,
    class_percentages, confusion_counts, read_csv,
)


RESULTS_DIR = PROJECT_ROOT / "results" / "random_forest"
FIGURES_DIR = PROJECT_ROOT / "figures" / "random_forest"
TREE_COUNTS = (10, 25, 50, 100, 200)
FOLDS = 10
COLOR = "#7C3AED"
ACCENT = "#4C1D95"
METRICS = (
    ("accuracy", "Validation accuracy", "Accuracy (%)", 100, "{:.3f}%"),
    ("training_seconds", "Training time", "Training time (s)", 1, "{:.2f}"),
    ("prediction_seconds", "Prediction time", "Prediction time (s)", 1, "{:.3f}"),
)


# Verify the CV summaries against the folds and find the full-precision winner
def validate_cv(
    summaries: list[dict[str, str]], folds: list[dict[str, str]], validation_size: int,
) -> tuple[list[dict[str, str]], dict[str, str]]:
    configurations = [(json.loads(row["hyperparameters"])["n_estimators"], row) for row in summaries]
    configurations.sort(key=lambda candidate: candidate[0])
    if tuple(trees for trees, _ in configurations) != TREE_COUNTS:
        raise ValueError("Expected five distinct Random Forest CV configurations.")
    if len(folds) != len(TREE_COUNTS) * FOLDS:
        raise ValueError("Expected 50 Random Forest fold rows.")

    ordered = []
    for trees, row in configurations:
        config_id = row["configuration_id"]
        canonical = json.dumps({"n_estimators": trees}, separators=(",", ":"))
        if row["hyperparameters"] != canonical or sha256(canonical.encode()).hexdigest() != config_id:
            raise ValueError(f"{trees} trees has an inconsistent configuration ID.")
        group = sorted(
            (fold for fold in folds if fold["configuration_id"] == config_id),
            key=lambda fold: int(fold["fold"]),
        )
        if [int(fold["fold"]) for fold in group] != list(range(1, FOLDS + 1)):
            raise ValueError(f"{trees} trees must have one row for each of the ten folds.")
        for metric, *_ in METRICS:
            values = np.array([float(fold[metric]) for fold in group])
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"Invalid fold values for {metric} at {trees} trees.")
            mean = float(values.mean())
            if metric == "accuracy":
                correct = np.rint(values * validation_size)
                if np.any(values > 1) or not np.allclose(values * validation_size, correct, rtol=0, atol=1e-9):
                    raise ValueError(f"Invalid fold accuracy at {trees} trees.")
                mean = int(correct.sum()) / (FOLDS * validation_size)
            elif np.any(values == 0):
                raise ValueError(f"Expected positive {metric} values at {trees} trees.")
            saved = float(row[f"{metric}_mean"]), float(row[f"{metric}_std"])
            if ((metric == "accuracy" and saved[0] != mean)
                    or not np.allclose(saved, (mean, values.std(ddof=0)), rtol=1e-12, atol=1e-12)):
                raise ValueError(f"CV summary disagrees with {metric} folds at {trees} trees.")
        ordered.append(row)
    return ordered, max(ordered, key=lambda row: float(row["accuracy_mean"]))


# Verify the test rows and build counts in true-by-predicted class order
def validate_test(test: dict[str, str], selected: dict[str, str], support: np.ndarray) -> np.ndarray:
    if (test["configuration_id"] != selected["configuration_id"]
            or test["hyperparameters"] != selected["hyperparameters"]
            or float(test["cv_accuracy_mean"]) != float(selected["accuracy_mean"])):
        raise ValueError("The test result must match the full-precision CV winner.")
    rows = read_csv(RESULTS_DIR / "test_predictions.csv")
    if len(rows) != 10_000 or int(test["test_samples"]) != len(rows):
        raise ValueError("Expected 10,000 independent test predictions.")
    if any(row["configuration_id"] != test["configuration_id"] or int(row["sample_index"]) != index
           for index, row in enumerate(rows)):
        raise ValueError("Test prediction configuration IDs or sample indices disagree.")
    labels = np.array([(int(row["y_true"]), int(row["y_pred"])) for row in rows])
    if np.any((labels < 0) | (labels >= len(support))):
        raise ValueError("Invalid Fashion-MNIST class ID in test predictions.")
    counts = np.zeros((len(support), len(support)), dtype=int)
    np.add.at(counts, (labels[:, 0], labels[:, 1]), 1)
    correct = int(counts.trace())
    if (not np.array_equal(counts.sum(axis=1), support)
            or correct != int(test["correct_samples"])
            or len(rows) - correct != int(test["incorrect_samples"])
            or correct / len(rows) != float(test["accuracy"])):
        raise ValueError("Saved test metrics disagree with the confusion counts.")
    return counts


# Draw a CV series with optional error bars and a diamond on the winner
def draw_cv_series(
    ax: Axes, values: np.ndarray, deviations: np.ndarray | None, winner: int,
    title: str, ylabel: str, label_format: str, *, log_scale: bool, zero_based: bool,
) -> None:
    ax.errorbar(TREE_COUNTS, values, yerr=deviations, fmt="o-", color=COLOR,
                linewidth=1.8, markersize=5, capsize=4)
    ax.plot(TREE_COUNTS[winner], values[winner], "D", color=ACCENT, markersize=7, zorder=4)
    lower, upper = (values, values) if deviations is None else (values - deviations, values + deviations)
    for trees, value, anchor in zip(TREE_COUNTS, values, upper, strict=True):
        ax.annotate(label_format.format(value), (trees, anchor), xytext=(0, 6),
                    textcoords="offset points", ha="center", va="bottom", color=ACCENT)
    if log_scale:
        ax.set(xscale="log", xlim=(8, 255), xlabel="Number of trees (log scale)")
        ax.xaxis.set_minor_locator(NullLocator())
    else:
        ax.set(xlim=(0, 224), xlabel="Number of trees")
    ax.set_xticks(TREE_COUNTS, labels=[str(trees) for trees in TREE_COUNTS])
    padding = 0.18 * (max(upper) - (0 if zero_based else min(lower)))
    ax.set(title=title, ylabel=ylabel, ylim=(0 if zero_based else min(lower) - padding / 2,
                                           max(upper) + padding))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_axisbelow(True)
    ax.grid(axis="y")


# Plot CV accuracy, computational cost, and gains relative to ten trees
def plot_cv(rows: list[dict[str, str]], selected: dict[str, str]) -> Figure:
    figure = Figure(figsize=(11, 8), layout="constrained")
    figure.suptitle("Random Forest cross-validation on Fashion-MNIST", fontsize=16, fontweight="bold")
    axes = figure.subplots(2, 2).ravel()
    winner = rows.index(selected)
    for ax, (metric, title, label, scale, label_format) in zip(axes[:3], METRICS, strict=True):
        means = scale * np.array([float(row[f"{metric}_mean"]) for row in rows])
        deviations = scale * np.array([float(row[f"{metric}_std"]) for row in rows])
        draw_cv_series(ax, means, deviations, winner, f"Mean {title.lower()}", label, label_format,
                       log_scale=metric == "accuracy", zero_based=metric != "accuracy")
    accuracy = np.array([float(row["accuracy_mean"]) for row in rows])
    draw_cv_series(axes[3], 100 * (accuracy - accuracy[0]), None, winner,
                   "Accuracy gain over 10 trees", "Change (percentage points)", "{:+.2f}",
                   log_scale=True, zero_based=True)
    figure.supxlabel(f"{SD_NOTE} · Diamond marks the selected configuration", fontsize=9.5)
    return figure


# Compare the CV fold mean with the independent evaluation
def plot_test(selected: dict[str, str], test: dict[str, str], validation_size: int) -> Figure:
    trees = json.loads(selected["hyperparameters"])["n_estimators"]
    training = int(test["training_samples"])
    figure = Figure(figsize=(12, 4), layout="constrained")
    figure.suptitle(f"Selected Random Forest on Fashion-MNIST · {trees} trees",
                    fontsize=14, fontweight="bold")
    axes = figure.subplots(1, 3, sharey=True)
    axes[0].set_yticks([0, 1], labels=[
        f"CV fold mean\n{training - validation_size:,} train · {validation_size:,} validation",
        f"Independent test\n{training:,} train · {int(test['test_samples']):,} test",
    ])
    axes[0].set_ylim(1.6, -0.6)
    for ax, (metric, title, label, scale, label_format) in zip(axes, METRICS, strict=True):
        mean = scale * float(selected[f"{metric}_mean"])
        sd = scale * float(selected[f"{metric}_std"])
        final = scale * float(test[metric])
        if metric == "accuracy":
            ax.errorbar(mean, 0, xerr=sd, fmt="o", markerfacecolor="white", color=COLOR, capsize=4)
            ax.plot(final, 1, "D", color=ACCENT)
            ax.set_xlim(min(final, mean - sd) - 0.35, max(final, mean + sd) + 1.05)
            title = "Accuracy"
        else:
            ax.barh([0, 1], [mean, final], height=0.36, color=["#C4B5FD", COLOR])
            ax.errorbar(mean, 0, xerr=sd, fmt="none", ecolor=ACCENT, capsize=4)
            ax.set_xlim(0, 1.23 * max(mean + sd, final))
        for position, value, anchor in ((0, mean, mean + sd), (1, final, final)):
            ax.annotate(label_format.format(value), (anchor, position), xytext=(5, 0),
                        textcoords="offset points", va="center")
        ax.set(title=title, xlabel=label)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="x")
    figure.supxlabel(f"{SD_NOTE} across CV folds", fontsize=9.5)
    return figure


# Draw a single row-normalized matrix on the SVM percentage scale
def plot_confusion(counts: np.ndarray, names: list[str]) -> Figure:
    figure = Figure(figsize=(7, 6.5), layout="constrained")
    ax = figure.subplots()
    percentages = class_percentages(counts)
    heatmap = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100, interpolation="none")
    ax.set(title="Random Forest test-set confusion matrix", xlabel="Predicted class", ylabel="True class")
    ax.set_xticks(range(len(names)), labels=names, rotation=48, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(names)), labels=names)
    ax.tick_params(length=0, labelsize=9)
    ax.set_xticks(np.arange(len(names) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(names) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.65)
    ax.tick_params(which="minor", bottom=False, left=False)
    for (row, column), value in np.ndenumerate(percentages):
        if value >= 1:
            ax.text(column, row, f"{value:.1f}", va="center", ha="center", fontsize=9,
                    color="white" if value >= 68 else STYLE["text.color"])
    figure.colorbar(heatmap, ax=ax, fraction=0.045, pad=0.025,
                    format=PercentFormatter(100), label="Share of true class")
    return figure


# Report per-class recall, SVM comparisons, and directed test errors
def report_errors(counts: np.ndarray, classes: list[dict[str, str]], names: list[str]) -> None:
    percentages = class_percentages(counts)
    recall = percentages.diagonal()
    svm = {}
    for kernel, name in KERNELS.items():
        directory = SVM_RESULTS / kernel
        if not all((directory / filename).exists() for filename in ("test_results.csv", "test_predictions.csv")):
            print(f"Skipping {name} SVM comparison because saved test files are missing.")
            continue
        result, = read_csv(directory / "test_results.csv")
        svm[name] = class_percentages(confusion_counts(kernel, classes, result)).diagonal()
    print(" | ".join(["True class", "Correct", "Incorrect", "RF recall (%)",
                      *(f"{name} SVM recall (%)" for name in svm)]))
    for index, name in enumerate(names):
        correct = counts[index, index]
        fields = [name, str(correct), str(counts[index].sum() - correct), f"{recall[index]:.1f}",
                  *(f"{values[index]:.1f}" for values in svm.values())]
        print(" | ".join(fields))
    for description, value in (("Best", max(recall)), ("Worst", min(recall))):
        tied_names = ", ".join(name for name, result in zip(names, recall, strict=True) if result == value)
        print(f"{description} recall: {tied_names} ({value:.1f}%).")
    directed = sorted((-counts[i, j], i, j) for i, j in np.ndindex(counts.shape) if i != j)
    print("Ten largest off-diagonal counts (percentage of true class)")
    for negative_count, i, j in directed[:10]:
        print(f"{names[i]} -> {names[j]} | {-negative_count} | {percentages[i, j]:.1f}%")


# Report accuracy gains, per-tree fit costs, and timing ratios
def report_cv(rows: list[dict[str, str]], selected: dict[str, str], test: dict[str, str]) -> None:
    accuracy = np.array([float(row["accuracy_mean"]) for row in rows])
    fit = np.array([float(row["training_seconds_mean"]) for row in rows])
    predict = np.array([float(row["prediction_seconds_mean"]) for row in rows])
    gains = 100 * np.diff(accuracy, prepend=accuracy[0])
    print("Trees | Mean CV accuracy (%) | Change vs previous (pp) | Fit mean (s) | Predict mean (s) | Fit per tree (s)")
    for trees, acc, gain, fit_time, predict_time in zip(TREE_COUNTS, accuracy, gains, fit, predict, strict=True):
        change = "-" if trees == TREE_COUNTS[0] else f"{gain:+.4f}"
        print(f"{trees} | {acc:.4%} | {change} | {fit_time:.6f} | {predict_time:.6f} | {fit_time / trees:.6f}")
    print("Trees (larger / smaller) | Fit-time ratio | Prediction-time ratio")
    for low, high in combinations(range(len(TREE_COUNTS)), 2):
        print(f"{TREE_COUNTS[high]} / {TREE_COUNTS[low]} | {fit[high] / fit[low]:.3f} | "
              f"{predict[high] / predict[low]:.3f}")
    cv_accuracy = float(selected["accuracy_mean"])
    test_accuracy = float(test["accuracy"])
    print(f"CV mean {cv_accuracy:.4%}, independent test {test_accuracy:.4%}, "
          f"test minus CV {100 * (test_accuracy - cv_accuracy):+.4f} pp.")
    winner = rows.index(selected)
    print(f"Final / CV mean timing ratios: fit {float(test['training_seconds']) / fit[winner]:.3f}, "
          f"prediction {float(test['prediction_seconds']) / predict[winner]:.3f}.")


# Validate the saved experiment and generate the three 300 DPI figures
def main() -> None:
    test, = read_csv(RESULTS_DIR / "test_results.csv")
    if int(test["training_samples"]) != 60_000:
        raise ValueError("Expected the complete Fashion-MNIST training split.")
    validation_size = int(test["training_samples"]) // FOLDS
    rows, selected = validate_cv(read_csv(RESULTS_DIR / "cv_summary.csv"),
                                 read_csv(RESULTS_DIR / "cv_folds.csv"), validation_size)
    classes = sorted(read_csv(PROJECT_ROOT / "results" / "class_distribution.csv"),
                     key=lambda row: int(row["class_id"]))
    if [int(row["class_id"]) for row in classes] != list(range(10)):
        raise ValueError("Expected Fashion-MNIST classes in label order 0 through 9.")
    names = [row["class_name"] for row in classes]
    counts = validate_test(test, selected, np.array([int(row["test_count"]) for row in classes]))
    print(f"Validated 50 folds, population SDs, and 10,000 predictions. "
          f"CV winner {selected['hyperparameters']} at {selected['accuracy_mean']}.")
    report_cv(rows, selected, test)
    report_errors(counts, classes, names)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with rc_context(CV_STYLE):
        overview = plot_cv(rows, selected)
        overview.savefig(FIGURES_DIR / "random_forest_cv_overview.png", dpi=300, facecolor="white")
    with rc_context(STYLE):
        comparison = plot_test(selected, test, validation_size)
        comparison.savefig(FIGURES_DIR / "random_forest_test_comparison.png", dpi=300, facecolor="white")
        confusion = plot_confusion(counts, names)
        confusion.savefig(FIGURES_DIR / "random_forest_confusion_matrix.png", dpi=300, facecolor="white")
    print(f"Saved three figures to {FIGURES_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
