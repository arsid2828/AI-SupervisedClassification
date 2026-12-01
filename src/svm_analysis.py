import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator, PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SVM_RESULTS = PROJECT_ROOT / "results" / "svm"
FIGURES_DIR = PROJECT_ROOT / "figures" / "svm"
KERNELS = {"linear": "Linear", "poly": "Polynomial", "rbf": "RBF"}
COLORS = ("#2065A6", "#9E4C16", "#007861")
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": "#172534",
    "axes.labelcolor": "#172534",
    "axes.edgecolor": "#A7B3BE",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "xtick.color": "#344454",
    "ytick.color": "#344454",
    "grid.color": "#E1E7EC",
    "grid.linewidth": 0.75,
}


# Read the saved rows without changing the CSV
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, strict=True))


# Extract mean accuracy and its population deviation in percentage points
def accuracy_percent(row: dict[str, str]) -> tuple[float, float]:
    return 100 * float(row["accuracy_mean"]), 100 * float(row["accuracy_std"])


# Compare the regularization runs with scale gamma for both nonlinear kernels
def plot_c_accuracy(cv_rows: dict[str, list[dict[str, str]]]) -> Figure:
    figure = Figure(figsize=(7.1, 4.2), layout="constrained")
    ax = figure.subplots()
    for (kernel, name), color, marker in zip(KERNELS.items(), COLORS, ("o", "s", "^"), strict=True):
        points = []
        for row in cv_rows[kernel]:
            configuration = json.loads(row["hyperparameters"])
            if kernel == "linear" or configuration["gamma"] == "scale":
                points.append((configuration["C"], *accuracy_percent(row)))
        c_values, means, deviations = zip(*sorted(points), strict=True)
        label = name if kernel == "linear" else f'{name} (gamma="scale")'
        ax.errorbar(c_values, means, yerr=deviations, fmt=f"{marker}-", label=label,
                    color=color, linewidth=1.5, markersize=5, capsize=3.5)

    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 10], labels=["0.1", "1", "10"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlabel="C (log scale)", ylabel="Validation accuracy (%)",
           title="SVM cross-validation accuracy by C")
    ax.set_axisbelow(True)
    ax.grid(axis="y")
    ax.legend(loc="upper left", frameon=False, title="Mean ± 1 population SD")
    return figure


# Compare fixed and training-fold-derived gamma at C=10
def plot_gamma_accuracy(rbf_rows: list[dict[str, str]]) -> Figure:
    figure = Figure(figsize=(6.9, 4.2), layout="constrained")
    ax = figure.subplots()
    points = {}
    for row in rbf_rows:
        configuration = json.loads(row["hyperparameters"])
        if configuration["C"] == 10:
            points[configuration["gamma"]] = accuracy_percent(row)

    settings = (0.003, "scale", 0.03)
    labels = ["0.003\nfixed", '"scale"\nfold-dependent', "0.03\nfixed"]
    for position, setting in enumerate(settings):
        mean, deviation = points[setting]
        ax.errorbar(position, mean, yerr=deviation, fmt="D" if setting == "scale" else "o",
                    color=COLORS[2], markersize=7, capsize=4,
                    markerfacecolor="white" if setting == "scale" else COLORS[2])
        ax.annotate(f"{mean:.2f}%", (position, mean + deviation), xytext=(0, 7),
                    textcoords="offset points", ha="center", va="bottom")

    ax.set_xticks(range(len(labels)), labels=labels)
    lower = min(mean - sd for mean, sd in points.values())
    upper = max(mean + sd for mean, sd in points.values())
    ax.set(xlim=(-0.5, 2.5), ylim=(lower - 0.18, upper + 0.42),
           xlabel="RBF gamma", ylabel="Validation accuracy (%)",
           title="RBF cross-validation accuracy at C = 10")
    ax.set_axisbelow(True)
    ax.grid(axis="y")
    ax.text(0.98, 0.05, "Error bars show ±1 population SD", transform=ax.transAxes,
            ha="right", fontsize=9, color="#526375")
    return figure


# Match the selected test models to their CV rows and separate accuracy from timing
def plot_test_comparison(
    cv_rows: dict[str, list[dict[str, str]]], test_rows: dict[str, dict[str, str]]
) -> Figure:
    selected_cv = [
        next(row for row in cv_rows[kernel]
             if row["configuration_id"] == test["configuration_id"])
        for kernel, test in test_rows.items()
    ]
    cv_means, cv_deviations = zip(*(accuracy_percent(row) for row in selected_cv), strict=True)
    test_accuracy = [100 * float(row["accuracy"]) for row in test_rows.values()]
    fits = [float(row["training_seconds"]) for row in test_rows.values()]
    predictions = [float(row["prediction_seconds"]) for row in test_rows.values()]
    position = np.arange(len(KERNELS))

    figure = Figure(figsize=(11.6, 3.8), layout="constrained")
    accuracy_ax, fit_ax, predict_ax = figure.subplots(1, 3, sharey=True)
    figure.suptitle("Selected SVM models on Fashion-MNIST", fontsize=14, fontweight="bold")
    accuracy_ax.errorbar(cv_means, position - 0.16, xerr=cv_deviations, fmt="o", capsize=3,
                         color="#627388", markerfacecolor="white", label="CV mean ± SD")
    accuracy_ax.plot(test_accuracy, position + 0.16, "D", color="#122E49", label="Test accuracy")
    cv_upper = np.add(cv_means, cv_deviations)
    for positions, values, anchors in (
        (position - 0.16, cv_means, cv_upper), (position + 0.16, test_accuracy, test_accuracy)
    ):
        for y, value, anchor in zip(positions, values, anchors, strict=True):
            accuracy_ax.annotate(f"{value:.2f}", (anchor, y), xytext=(7, 0),
                                 textcoords="offset points", va="center", fontsize=9)
    accuracy_ax.set_yticks(position, labels=list(KERNELS.values()))
    accuracy_ax.set(title="Accuracy", xlabel="Accuracy (%)",
                    xlim=(min(test_accuracy) - 0.75, max(cv_means) + 2.0),
                    ylim=(len(position) - 0.45, -0.55))
    accuracy_ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)

    for ax, values, title in (
        (fit_ax, fits, "Final training time"), (predict_ax, predictions, "Final prediction time")
    ):
        bars = ax.barh(position, values, color=COLORS, height=0.46)
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
        ax.set(title=title, xlabel="Seconds", xlim=(0, 1.24 * max(values)))

    for ax in (accuracy_ax, fit_ax, predict_ax):
        ax.set_axisbelow(True)
        ax.grid(axis="x")
    return figure


# Build count matrices and reconcile each one with the saved test summary
def confusion_counts(
    kernel: str, classes: list[dict[str, str]], test: dict[str, str]
) -> np.ndarray:
    rows = read_csv(SVM_RESULTS / kernel / "test_predictions.csv")
    if len(rows) != int(test["test_samples"]):
        raise ValueError(f"{kernel}: unexpected number of test predictions.")
    if any(row["configuration_id"] != test["configuration_id"] or int(row["sample_index"]) != index
           for index, row in enumerate(rows)):
        raise ValueError(f"{kernel}: prediction configuration or sample order does not match.")

    labels = np.array([(int(row["y_true"]), int(row["y_pred"])) for row in rows])
    if np.any((labels < 0) | (labels >= len(classes))):
        raise ValueError(f"{kernel}: invalid class ID in test predictions.")
    counts = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(counts, (labels[:, 0], labels[:, 1]), 1)
    expected_support = [int(row["test_count"]) for row in classes]
    correct = int(counts.trace())
    if (not np.array_equal(counts.sum(axis=1), expected_support)
            or correct != int(test["correct_samples"])
            or int(counts.sum()) - correct != int(test["incorrect_samples"])
            or correct / len(rows) != float(test["accuracy"])):
        raise ValueError(f"{kernel}: confusion counts do not match the saved test metrics.")
    return counts


# Normalize each true-class row to percentages
def class_percentages(counts: np.ndarray) -> np.ndarray:
    return 100 * counts / counts.sum(axis=1, keepdims=True)


# Draw three confusion matrices on a common percentage scale
def plot_confusion_matrices(matrices: dict[str, np.ndarray], names: list[str]) -> Figure:
    figure = Figure(figsize=(15.4, 5.2), layout="constrained")
    axes = figure.subplots(1, 3, sharey=True)
    figure.suptitle("Test-set confusion matrices", fontsize=14, fontweight="bold")
    for ax, (kernel, name) in zip(axes, KERNELS.items(), strict=True):
        percentages = class_percentages(matrices[kernel])
        heatmap = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100, interpolation="none")
        ax.set_title(name)
        ax.set_xticks(range(len(names)), labels=names, rotation=48, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(names)), labels=names)
        ax.tick_params(length=0, labelsize=9)
        ax.set_xticks(np.arange(len(names) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(names) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=0.65)
        ax.tick_params(which="minor", bottom=False, left=False)
        for (row, column), value in np.ndenumerate(percentages):
            if value >= 1:
                ax.text(column, row, f"{value:.1f}", va="center", ha="center", fontsize=8,
                        color="white" if value >= 68 else "#172534")

    axes[0].set_ylabel("True class")
    figure.supxlabel("Predicted class")
    figure.colorbar(heatmap, ax=axes, fraction=0.035, pad=0.025,
                    format=PercentFormatter(100), label="Share of true class")
    return figure


# Print class accuracies, differences, and the most frequent errors
def report_class_results(matrices: dict[str, np.ndarray], names: list[str]) -> None:
    linear, poly, rbf = [class_percentages(counts).diagonal() for counts in matrices.values()]
    print("Class | Linear (%) | Polynomial (%) | RBF (%) | RBF - Linear (pp) | RBF - Polynomial (pp)")
    for name, a, b, c in zip(names, linear, poly, rbf, strict=True):
        print(f"{name} | {a:.1f} | {b:.1f} | {c:.1f} | {c - a:+.1f} | {c - b:+.1f}")

    for kernel, counts in matrices.items():
        directed = sorted(((-counts[i, j], i, j) for i, j in np.ndindex(counts.shape) if i != j))
        paired = sorted(((-(counts[i, j] + counts[j, i]), i, j)
                         for i, j in np.ndindex(counts.shape) if i < j))
        print(f"{KERNELS[kernel]} most frequent errors")
        for count, i, j in directed[:3]:
            print(f"  {names[i]} -> {names[j]}: {-count}")
        print("  Most confused pairs, both directions combined")
        for count, i, j in paired[:3]:
            print(f"  {names[i]} / {names[j]}: {-count}")


# Generate the figures and class-level statistics from saved CSVs
def main() -> None:
    classes = sorted(read_csv(PROJECT_ROOT / "results" / "class_distribution.csv"),
                     key=lambda row: int(row["class_id"]))
    names = [row["class_name"] for row in classes]
    cv_rows = {kernel: read_csv(SVM_RESULTS / kernel / "cv_summary.csv") for kernel in KERNELS}
    test_rows = {}
    for kernel in KERNELS:
        test, = read_csv(SVM_RESULTS / kernel / "test_results.csv")
        test_rows[kernel] = test
    matrices = {kernel: confusion_counts(kernel, classes, test) for kernel, test in test_rows.items()}

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with rc_context(STYLE):
        figures = {
            "svm_c_accuracy.png": plot_c_accuracy(cv_rows),
            "svm_gamma_accuracy.png": plot_gamma_accuracy(cv_rows["rbf"]),
            "svm_test_comparison.png": plot_test_comparison(cv_rows, test_rows),
            "svm_confusion_matrices.png": plot_confusion_matrices(matrices, names),
        }
        for filename, figure in figures.items():
            path = FIGURES_DIR / filename
            figure.savefig(path, dpi=300, facecolor="white")
            print(f"Saved {path}")
    report_class_results(matrices, names)


if __name__ == "__main__":
    main()
