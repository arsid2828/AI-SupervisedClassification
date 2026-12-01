from argparse import ArgumentParser
import csv
import json
from math import ceil, floor
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator, NullLocator, PercentFormatter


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
CV_STYLE = {
    **STYLE,
    "font.size": 11.5,
    "axes.titlesize": 14,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.5,
}
CV_COLORS = ("#2563EB", "#D97706", "#059669")
CV_LABEL_COLORS = ("#1E40AF", "#92400E", "#065F46")
CV_SIZE = (5.5, 3.9)
C_VALUES = (0.1, 1, 10)
GAMMA_SETTINGS = (0.003, "scale", 0.03)
C_PLOTS = {
    "accuracy": ("svm_c_accuracy.png", "Validation accuracy by C", "Validation accuracy (%)"),
    "training_seconds": ("svm_c_fit_time.png", "CV training time by C", "Training time (s)"),
    "prediction_seconds": ("svm_c_predict_time.png", "CV prediction time by C", "Prediction time (s)"),
}
C_LABEL_OFFSETS = {
    "accuracy": {
        "linear": ((-8, -8), (-8, -8), (-8, -8)),
        "poly": ((0, 7), (8, -8), (8, -8)),
        "rbf": ((8, -8), (0, 7), (8, 8)),
    },
    "training_seconds": {
        "linear": ((-8, 0), (-8, 17), (-8, 5)),
        "poly": ((-8, 0), (8, -8), (8, 8)),
        "rbf": ((8, 8), (8, 6), (8, -8)),
    },
    "prediction_seconds": {
        "linear": ((-8, 0), (-8, -9), (-8, -9)),
        "poly": ((8, 8), (8, 8), (8, 8)),
        "rbf": ((8, 8), (8, 8), (8, 8)),
    },
}
SD_NOTE = "Error bars show ±1 population SD"


# Read the saved rows without changing the CSV
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, strict=True))


# Extract mean accuracy and its population deviation in percentage points
def accuracy_percent(row: dict[str, str]) -> tuple[float, float]:
    return 100 * float(row["accuracy_mean"]), 100 * float(row["accuracy_std"])


# Draw one C sweep with mean labels and population standard deviation
def draw_c_metric(
    ax: Axes, c_rows: dict[str, dict[float, dict[str, str]]], metric: str
) -> None:
    _, title, ylabel = C_PLOTS[metric]
    scale = 100 if metric == "accuracy" else 1
    means = {kernel: [scale * float(rows[c][f"{metric}_mean"]) for c in C_VALUES]
             for kernel, rows in c_rows.items()}
    lower, upper = [], []
    for (kernel, name), color, label_color, marker in zip(
        KERNELS.items(), CV_COLORS, CV_LABEL_COLORS, ("o", "s", "^"), strict=True
    ):
        deviations = [scale * float(c_rows[kernel][c][f"{metric}_std"]) for c in C_VALUES]
        ax.errorbar(C_VALUES, means[kernel], yerr=deviations, fmt=f"{marker}-", label=name,
                    color=color, linewidth=1.8, markersize=5, capsize=4, capthick=1.25)
        for index, (c, value, sd) in enumerate(zip(C_VALUES, means[kernel], deviations, strict=True)):
            lower.append(value - sd)
            upper.append(value + sd)
            offset = C_LABEL_OFFSETS[metric][kernel][index]
            alignment = {-8: "right", 0: "center", 8: "left"}[offset[0]]
            above_cap = offset[0] == 0
            label = f"{value:.2f}%" if metric == "accuracy" else f"{value:.2f}"
            ax.annotate(label, (c, value + sd if above_cap else value), xytext=offset,
                        textcoords="offset points", ha=alignment,
                        va="bottom" if above_cap else "center", color=label_color, fontsize=11)

    ax.set(xscale="log", xlim=(0.026, 32), xlabel="C (log scale)", ylabel=ylabel, title=title)
    ax.set_xticks(C_VALUES, labels=["0.1", "1", "10"])
    ax.xaxis.set_minor_locator(NullLocator())
    if metric == "accuracy":
        ax.set_ylim(floor(min(lower) - 0.1), ceil(max(upper) + 0.4))
        ax.yaxis.set_major_locator(MultipleLocator(1))
    else:
        ax.set_ylim(0, 1.16 * max(upper))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_axisbelow(True)
    ax.grid(axis="y")


# Draw the RBF gamma comparison and mark the first highest-scoring setting
def draw_gamma_accuracy(ax: Axes, gamma_rows: dict[float | str, dict[str, str]]) -> None:
    points = {setting: accuracy_percent(row) for setting, row in gamma_rows.items()}
    selected = max(points, key=lambda setting: points[setting][0])
    labels = []
    for position, setting in enumerate(GAMMA_SETTINGS):
        mean, deviation = points[setting]
        label = '"scale"\nFold-dependent' if setting == "scale" else f"{setting:g}\nFixed"
        labels.append(f"{label} · selected" if setting == selected else label)
        ax.errorbar(position, mean, yerr=deviation, fmt="D" if setting == "scale" else "o",
                    color=CV_COLORS[2], linewidth=1.8, markersize=6.5, capsize=3.4,
                    capthick=1.25, markeredgewidth=1.4,
                    markerfacecolor=CV_COLORS[2] if setting == selected else "white")
        ax.annotate(f"{mean:.2f}%", (position, mean + deviation), xytext=(0, 7),
                    textcoords="offset points", ha="center", va="bottom", fontsize=11,
                    color=CV_LABEL_COLORS[2])

    ax.set_xticks(range(len(labels)), labels=labels)
    lower = min(mean - sd for mean, sd in points.values())
    upper = max(mean + sd for mean, sd in points.values())
    ax.set(xlim=(-0.5, 2.5), ylim=(floor(2 * (lower - 0.12)) / 2, ceil(2 * (upper + 0.35)) / 2),
           xlabel="Gamma setting", ylabel="Validation accuracy (%)", title="RBF accuracy at C = 10")
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_axisbelow(True)
    ax.grid(axis="y")


# Put the shared C-sweep legend below the plots
def add_cv_legend(figure: Figure, ax: Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False,
                  title='±1 population SD · Nonlinear C sweeps use gamma="scale"',
                  title_fontsize=9.5, columnspacing=1.4)


# Build the standalone CV plots and a matching 2×2 overview
def plot_cv_figures(cv_rows: dict[str, list[dict[str, str]]]) -> dict[str, Figure]:
    c_rows, gamma_rows = {}, {}
    for kernel, rows in cv_rows.items():
        c_rows[kernel] = {}
        for row in rows:
            configuration = json.loads(row["hyperparameters"])
            c, gamma = configuration["C"], configuration.get("gamma")
            if kernel == "linear" or gamma == "scale":
                c_rows[kernel][c] = row
            if kernel == "rbf" and c == 10:
                gamma_rows[gamma] = row

    figures = {}
    for metric, (filename, _, _) in C_PLOTS.items():
        figure = Figure(figsize=CV_SIZE, layout="constrained")
        ax = figure.subplots()
        draw_c_metric(ax, c_rows, metric)
        add_cv_legend(figure, ax)
        figures[filename] = figure

    gamma_figure = Figure(figsize=CV_SIZE, layout="constrained")
    draw_gamma_accuracy(gamma_figure.subplots(), gamma_rows)
    gamma_figure.supxlabel(SD_NOTE, fontsize=9.5)
    figures["svm_gamma_accuracy.png"] = gamma_figure

    overview = Figure(figsize=(2 * CV_SIZE[0], 2 * CV_SIZE[1]), layout="constrained")
    overview.suptitle("SVM cross-validation on Fashion-MNIST", fontsize=16, fontweight="bold")
    (accuracy, gamma), (training, prediction) = overview.subplots(2, 2)
    for ax, metric in zip((accuracy, training, prediction), C_PLOTS, strict=True):
        draw_c_metric(ax, c_rows, metric)
    draw_gamma_accuracy(gamma, gamma_rows)
    add_cv_legend(overview, accuracy)
    figures["svm_cv_overview.png"] = overview

    print("RBF fixed gamma timings at C = 10 (mean ± population SD across 10 folds)")
    for setting in (0.003, 0.03):
        row = gamma_rows[setting]
        fit_mean, fit_sd = float(row["training_seconds_mean"]), float(row["training_seconds_std"])
        pred_mean, pred_sd = float(row["prediction_seconds_mean"]), float(row["prediction_seconds_std"])
        print(f"  gamma={setting:g}: fit {fit_mean:.3f} ± {fit_sd:.3f} s, "
              f"prediction {pred_mean:.3f} ± {pred_sd:.3f} s")
    return figures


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


# Save publication figures at 300 DPI
def save_figures(figures: dict[str, Figure]) -> None:
    for filename, figure in figures.items():
        path = FIGURES_DIR / filename
        figure.savefig(path, dpi=300, facecolor="white")
        print(f"Saved {path}")


# Generate the requested figures and statistics from saved CSVs
def main(*, cv_only: bool = False) -> None:
    cv_rows = {kernel: read_csv(SVM_RESULTS / kernel / "cv_summary.csv") for kernel in KERNELS}
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with rc_context(CV_STYLE):
        save_figures(plot_cv_figures(cv_rows))
    if cv_only:
        return

    classes = sorted(read_csv(PROJECT_ROOT / "results" / "class_distribution.csv"),
                     key=lambda row: int(row["class_id"]))
    names = [row["class_name"] for row in classes]
    test_rows = {}
    for kernel in KERNELS:
        test, = read_csv(SVM_RESULTS / kernel / "test_results.csv")
        test_rows[kernel] = test
    matrices = {kernel: confusion_counts(kernel, classes, test) for kernel, test in test_rows.items()}

    with rc_context(STYLE):
        save_figures({
            "svm_test_comparison.png": plot_test_comparison(cv_rows, test_rows),
            "svm_confusion_matrices.png": plot_confusion_matrices(matrices, names),
        })
    report_class_results(matrices, names)


if __name__ == "__main__":
    parser = ArgumentParser(description="Generate SVM figures from saved experimental results.")
    parser.add_argument("--cv-only", action="store_true", help="Generate the five cross-validation figures.")
    main(cv_only=parser.parse_args().cv_only)
