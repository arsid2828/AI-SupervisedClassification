import json
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .mlp import INPUT_DIM, OUTPUT_DIM
from .mlp_experiment import HIDDEN_ARCHITECTURES
from .random_forest_analysis import plot_confusion
from .svm_analysis import (
    CV_STYLE, KERNELS, PROJECT_ROOT, SD_NOTE, STYLE, SVM_RESULTS, class_percentages, read_csv,
)


RESULTS_DIR = PROJECT_ROOT / "results" / "mlp"
FIGURES_DIR = PROJECT_ROOT / "figures" / "mlp"
FOLDS = 10
WIDTHS = tuple(architecture[0] for architecture in HIDDEN_ARCHITECTURES if len(architecture) == 1)
COLORS = ("#F9A8D4", "#DB2777")
ACCENT = "#9D174D"
METRICS = (
    ("accuracy", "Accuracy", "%", 100),
    ("training_seconds", "Training time", "s", 1),
    ("prediction_seconds", "Prediction time", "ms", 1_000),
)

type Architecture = tuple[int, ...]
type CVRows = dict[Architecture, dict[str, str]]


# Count weights and biases from the layer dimensions
def parameter_count(architecture: Architecture) -> int:
    return sum((inputs + 1) * outputs for inputs, outputs in pairwise((INPUT_DIM, *architecture, OUTPUT_DIM)))


# Recompute the saved means and population deviations in evaluation order
def validate_cv(validation_size: int) -> CVRows:
    summaries = read_csv(RESULTS_DIR / "cv_summary.csv")
    folds = read_csv(RESULTS_DIR / "cv_folds.csv")
    by_configuration = {row["hyperparameters"]: row for row in summaries}
    if len(summaries) != 6 or len(by_configuration) != 6 or len(folds) != 60:
        raise ValueError("Expected six distinct MLP configurations and 60 CV folds.")
    rows = {}
    for architecture in HIDDEN_ARCHITECTURES:
        canonical = json.dumps({"hidden_sizes": list(architecture)}, separators=(",", ":"))
        config_id = sha256(canonical.encode("utf-8")).hexdigest()
        row = by_configuration.get(canonical)
        if row is None or row["configuration_id"] != config_id:
            raise ValueError(f"Unexpected configuration or SHA-256 ID for {architecture}.")
        group = [fold for fold in folds if fold["configuration_id"] == config_id]
        if sorted(int(fold["fold"]) for fold in group) != list(range(1, FOLDS + 1)):
            raise ValueError(f"Expected ten distinct CV folds for {architecture}.")
        for metric, *_ in METRICS:
            values = np.array([float(fold[metric]) for fold in group])
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"Invalid {metric} values for {architecture}.")
            mean = float(values.mean())
            if metric == "accuracy":
                correct = np.rint(values * validation_size)
                if np.any(values > 1) or not np.array_equal(values, correct / validation_size):
                    raise ValueError(f"Invalid fold accuracy for {architecture}.")
                mean = int(correct.sum()) / (FOLDS * validation_size)
            elif np.any(values == 0):
                raise ValueError(f"Expected positive {metric} values for {architecture}.")
            saved = float(row[f"{metric}_mean"]), float(row[f"{metric}_std"])
            if ((metric == "accuracy" and saved[0] != mean)
                    or not np.allclose(saved, (mean, values.std(ddof=0)), rtol=1e-12, atol=1e-12)):
                raise ValueError(f"Saved {metric} summary disagrees with folds for {architecture}.")
        rows[architecture] = row
    return rows


# Validate ordered predictions and reconcile the confusion counts with the summary
def test_counts(
    directory: Path, test: dict[str, str], support: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rows = read_csv(directory / "test_predictions.csv")
    if len(rows) != 10_000 or len(rows) != int(test["test_samples"]):
        raise ValueError(f"{directory}: expected 10,000 independent test predictions.")
    if any(row["configuration_id"] != test["configuration_id"] or int(row["sample_index"]) != index
           for index, row in enumerate(rows)):
        raise ValueError(f"{directory}: prediction configuration or sample order disagrees.")
    truth, predicted = np.array([(int(row["y_true"]), int(row["y_pred"])) for row in rows]).T
    if np.any((truth < 0) | (truth >= OUTPUT_DIM) | (predicted < 0) | (predicted >= OUTPUT_DIM)):
        raise ValueError(f"{directory}: invalid Fashion-MNIST class ID.")
    counts = np.zeros((OUTPUT_DIM, OUTPUT_DIM), dtype=int)
    np.add.at(counts, (truth, predicted), 1)
    correct = int(counts.trace())
    if (not np.array_equal(counts.sum(axis=1), support)
            or correct != int(test["correct_samples"])
            or len(rows) - correct != int(test["incorrect_samples"])
            or correct / len(rows) != float(test["accuracy"])):
        raise ValueError(f"{directory}: confusion counts disagree with saved test metrics.")
    return counts, truth


# Plot depth comparisons by width and label every point on the accuracy-cost panel
def plot_cv(rows: CVRows, selected: Architecture) -> Figure:
    figure = Figure(figsize=(11, 8), layout="constrained")
    figure.suptitle("MLP cross-validation on Fashion-MNIST", fontsize=16, fontweight="bold")
    axes = figure.subplots(2, 2).flat
    positions = np.arange(len(WIDTHS))
    for ax, (metric, title, unit, scale) in zip(axes[:3], METRICS, strict=True):
        lower, upper = [], []
        for depth, color, marker, offset in zip((1, 2), COLORS, ("o", "s"), (-0.045, 0.045), strict=True):
            series = [rows[(width,) * depth] for width in WIDTHS]
            means = scale * np.array([float(row[f"{metric}_mean"]) for row in series])
            sd = scale * np.array([float(row[f"{metric}_std"]) for row in series])
            x = positions + offset
            lower.extend(means - sd)
            upper.extend(means + sd)
            ax.errorbar(x, means, yerr=sd, fmt=f"{marker}-", color=color, linewidth=1.8,
                        markersize=6, markeredgecolor=STYLE["text.color"], markeredgewidth=0.6,
                        capsize=4, label=f"{depth} hidden {'layer' if depth == 1 else 'layers'}")
            if depth == len(selected):
                index = WIDTHS.index(selected[0])
                ax.plot(x[index], means[index], "D", color=ACCENT, markersize=7, zorder=4, label="Selected")
                ax.annotate(f"{means[index]:.2f}", (x[index], means[index] + sd[index]),
                            xytext=(0, 7), textcoords="offset points", ha="center", color=ACCENT)
        low = min(lower) if metric == "accuracy" else 0
        high = max(upper)
        span = high - low
        ax.set(title=f"Mean CV {title.lower()}", xlabel="Neurons per hidden layer",
               ylabel=f"{title} ({unit})", xlim=(-0.24, len(WIDTHS) - 0.76),
               ylim=(low - 0.1 * span if metric == "accuracy" else 0, high + 0.18 * span))
        ax.set_xticks(positions, labels=WIDTHS)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="y")

    ax = axes[3]
    fit = [float(row["training_seconds_mean"]) for row in rows.values()]
    accuracy = [100 * float(row["accuracy_mean"]) for row in rows.values()]
    for architecture, x, y in zip(rows, fit, accuracy, strict=True):
        depth = len(architecture)
        color = ACCENT if architecture == selected else COLORS[depth - 1]
        marker = "D" if architecture == selected else ("o", "s")[depth - 1]
        ax.scatter(x, y, color=color, marker=marker, s=48, edgecolors=STYLE["text.color"], linewidths=0.6)
        if architecture == selected:
            offset, alignment = (-7, 7), "right"
        elif depth == 1:
            offset, alignment = (0, -13), "center"
        else:
            offset, alignment = (6, 6), "left"
        ax.annotate(str(list(architecture)), (x, y), xytext=offset,
                    textcoords="offset points", ha=alignment, fontsize=9.5)
    ax.set(title="Accuracy versus training time", xlabel="Mean training time (s)",
           ylabel="Mean CV accuracy (%)", xlim=(0, 1.18 * max(fit)),
           ylim=(min(accuracy) - 0.18, max(accuracy) + 0.16))
    ax.set_axisbelow(True)
    ax.grid()
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(label) for label in ("1 hidden layer", "2 hidden layers", "Selected")]
    figure.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center",
                  ncols=3, frameon=False, title=SD_NOTE, title_fontsize=9.5)
    return figure


# Compare the selected fold means with the independent test measurements
def plot_test(
    architecture: Architecture, selected: dict[str, str], test: dict[str, str], validation_size: int,
) -> Figure:
    training = int(test["training_samples"])
    figure = Figure(figsize=(12, 4), layout="constrained")
    figure.suptitle(f"Selected MLP on Fashion-MNIST · {list(architecture)}", fontsize=14, fontweight="bold")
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
            ax.errorbar(mean, 0, xerr=sd, fmt="o", markerfacecolor="white", color=COLORS[1], capsize=4)
            ax.plot(final, 1, "D", color=ACCENT)
            ax.set_xlim(min(final, mean - sd) - 0.3, max(final, mean + sd) + 0.8)
        else:
            ax.barh([0, 1], [mean, final], height=0.36, color=[COLORS[0], COLORS[1]])
            ax.errorbar(mean, 0, xerr=sd, fmt="none", ecolor=ACCENT, capsize=4)
            ax.set_xlim(0, 1.28 * max(mean + sd, final))
        for position, value, anchor in ((0, mean, mean + sd), (1, final, final)):
            ax.annotate(f"{value:.2f}", (anchor, position), xytext=(7, 0), textcoords="offset points", va="center")
        ax.set(title=title, xlabel=f"{title} ({unit})")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="x")
    figure.supxlabel(f"{SD_NOTE} across CV folds", fontsize=9.5)
    return figure


# Report recall comparisons from the aligned prediction files and list the largest errors
def report_classes(counts: np.ndarray, names: list[str], comparisons: dict[str, np.ndarray]) -> None:
    percentages = class_percentages(counts)
    recall = percentages.diagonal()
    print(" | ".join(["True class", "Correct", "Incorrect", "MLP recall (%)", *comparisons]))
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


# Report changes in accuracy and cost for each width and depth comparison
def report_costs(rows: CVRows, selected: Architecture, test: dict[str, str]) -> None:
    print("Hidden sizes | Parameters | CV accuracy (%) [SD] | Fit (s) [SD] | Predict (ms) [SD]")
    for architecture, row in rows.items():
        metrics = [f"{scale * float(row[f'{metric}_mean']):.4f} [{scale * float(row[f'{metric}_std']):.4f}]"
                   for metric, _, _, scale in METRICS]
        print(" | ".join([str(list(architecture)), f"{parameter_count(architecture):,}", *metrics]))

    width_changes = [(before, after) for depth in (1, 2)
                     for before, after in pairwise([(width,) * depth for width in WIDTHS])]
    depth_changes = [((width,), (width, width)) for width in WIDTHS]
    print("From | To | Accuracy change (pp) | Parameter ratio | Fit time ratio | Prediction time ratio")
    for before, after in width_changes + depth_changes:
        a, b = rows[before], rows[after]
        accuracy_delta = 100 * (float(b["accuracy_mean"]) - float(a["accuracy_mean"]))
        fit_ratio = float(b["training_seconds_mean"]) / float(a["training_seconds_mean"])
        predict_ratio = float(b["prediction_seconds_mean"]) / float(a["prediction_seconds_mean"])
        print(f"{list(before)} | {list(after)} | {accuracy_delta:+.4f} | "
              f"{parameter_count(after) / parameter_count(before):.4f} | {fit_ratio:.4f} | {predict_ratio:.4f}")

    cv = rows[selected]
    print(f"Test minus mean CV accuracy {100 * (float(test['accuracy']) - float(cv['accuracy_mean'])):+.4f} pp.")
    for metric, title, _, _ in METRICS[1:]:
        mean, final = float(cv[f"{metric}_mean"]), float(test[metric])
        print(f"{title} CV mean {mean:.6f} s, final {final:.6f} s, final/CV {final / mean:.4f}.")
    print(f"Final parameter storage {int(test['parameter_bytes']):,} bytes. "
          f"Mean batch prediction cost {float(test['mean_batch_prediction_ms_per_sample']):.6f} ms/sample.")


# Analyze the finalized CSVs and write only the three MLP figures
def main() -> None:
    test, = read_csv(RESULTS_DIR / "test_results.csv")
    classes = sorted(read_csv(RESULTS_DIR.parent / "class_distribution.csv"), key=lambda row: int(row["class_id"]))
    if [int(row["class_id"]) for row in classes] != list(range(OUTPUT_DIM)):
        raise ValueError("Expected Fashion-MNIST classes in label order.")
    names = [row["class_name"] for row in classes]
    support = np.array([int(row["test_count"]) for row in classes])
    training_size = int(test["training_samples"])
    if training_size != 60_000 or training_size != sum(int(row["train_count"]) for row in classes):
        raise ValueError("Expected 60,000 training samples in the class distribution and test summary.")
    validation_size = training_size // FOLDS
    rows = validate_cv(validation_size)
    selected = max(rows, key=lambda architecture: float(rows[architecture]["accuracy_mean"]))
    cv = rows[selected]
    if (test["configuration_id"], test["hyperparameters"], float(test["cv_accuracy_mean"])) != (
        cv["configuration_id"], cv["hyperparameters"], float(cv["accuracy_mean"]),
    ):
        raise ValueError("The test result must match the full-precision CV winner.")
    parameters = parameter_count(selected)
    if (int(test["trainable_parameters"]) != parameters
            or int(test["parameter_bytes"]) != parameters * np.dtype(np.float32).itemsize):
        raise ValueError("Saved parameter count or storage disagrees with the selected architecture.")
    times = [float(test[metric]) for metric, *_ in METRICS[1:]]
    if (not all(np.isfinite(value) and value > 0 for value in times)
            or float(test["mean_batch_prediction_ms_per_sample"]) != 1_000 * times[1] / int(test["test_samples"])):
        raise ValueError("Invalid test timing or inconsistent prediction cost per sample.")

    counts, truth = test_counts(RESULTS_DIR, test, support)
    directories = {f"{name} SVM": SVM_RESULTS / kernel for kernel, name in KERNELS.items()}
    directories.update({"Random Forest": RESULTS_DIR.parent / "random_forest", "k-NN": RESULTS_DIR.parent / "knn"})
    comparisons = {}
    for name, directory in directories.items():
        result, = read_csv(directory / "test_results.csv")
        other_counts, other_truth = test_counts(directory, result, support)
        if not np.array_equal(truth, other_truth):
            raise ValueError(f"{name}: true labels disagree with MLP at corresponding test indices.")
        comparisons[f"{name} recall (%)"] = class_percentages(other_counts).diagonal()
    print(f"Validated 60 folds, population SDs, and SHA-256 IDs. Full-precision winner {list(selected)} "
          f"at {cv['accuracy_mean']}.")
    print("Verified 10,000 test predictions and identical true labels at each index across all six classifiers.")
    report_costs(rows, selected, test)
    report_classes(counts, names, comparisons)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with rc_context(CV_STYLE):
        plot_cv(rows, selected).savefig(FIGURES_DIR / "mlp_cv_overview.png", dpi=300, facecolor="white")
    with rc_context(STYLE):
        plot_test(selected, cv, test, validation_size).savefig(
            FIGURES_DIR / "mlp_test_comparison.png", dpi=300, facecolor="white",
        )
        confusion = plot_confusion(counts, names)
        confusion.axes[0].set_title("MLP test-set confusion matrix")
        confusion.savefig(FIGURES_DIR / "mlp_confusion_matrix.png", dpi=300, facecolor="white")
    print(f"Saved three figures to {FIGURES_DIR.relative_to(PROJECT_ROOT)}.")


if __name__ == "__main__":
    main()
