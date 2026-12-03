from argparse import ArgumentParser
import csv
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations
from math import ceil, floor, isfinite
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter

from .svm_analysis import CV_COLORS, PROJECT_ROOT, STYLE, class_percentages, read_csv


RESULTS_ROOT = PROJECT_ROOT / "results"
COMPARISON_DIR = RESULTS_ROOT / "comparison"
FIGURES_DIR = PROJECT_ROOT / "figures" / "comparison"
MODEL_SOURCES = {
    "Linear SVM": ("svm/linear", CV_COLORS[0]),
    "Degree-2 Polynomial SVM": ("svm/poly", CV_COLORS[1]),
    "RBF SVM": ("svm/rbf", CV_COLORS[2]),
    "Random Forest": ("random_forest", "#7C3AED"),
    "k-NN": ("knn", "#0891B2"),
    "MLP": ("mlp", "#DB2777"),
}
PLOT_NAMES = ("Linear SVM", "Polynomial SVM", "RBF SVM", "Random Forest", "k-NN", "MLP")
METRICS = ("accuracy", "training_seconds", "prediction_seconds")
FOLDS = 10
TEXT_COLOR = STYLE["text.color"]


# Store the measured results and batch-derived costs for a selected model
@dataclass(frozen=True)
class ModelResult:
    classifier: str
    hyperparameters: str
    cv_accuracy_mean: float
    cv_accuracy_std: float
    cv_training_seconds_mean: float
    cv_training_seconds_std: float
    cv_prediction_seconds_mean: float
    cv_prediction_seconds_std: float
    test_accuracy: float
    test_minus_cv_accuracy_pp: float
    correct_samples: int
    incorrect_samples: int
    final_training_seconds: float
    final_prediction_seconds: float
    mean_batch_prediction_ms_per_sample: float
    final_training_plus_prediction_seconds: float


# Check all saved CV aggregates and select the first full-precision maximum
def select_cv_winner(directory: Path, validation_size: int) -> dict[str, str]:
    summaries = read_csv(directory / "cv_summary.csv")
    folds_by_id = defaultdict(list)
    for row in read_csv(directory / "cv_folds.csv"):
        folds_by_id[row["configuration_id"]].append(row)
    summary_ids = {row["configuration_id"] for row in summaries}
    if not summaries or len(summaries) != len(summary_ids) or summary_ids != folds_by_id.keys():
        raise ValueError(f"{directory}: CV summary and fold configurations disagree.")

    for row in summaries:
        configuration_id = row["configuration_id"]
        parameters = row["hyperparameters"]
        if not isinstance(json.loads(parameters), dict) or sha256(parameters.encode()).hexdigest() != configuration_id:
            raise ValueError(f"{directory}: invalid hyperparameters or configuration ID.")
        folds = sorted(folds_by_id[configuration_id], key=lambda fold: int(fold["fold"]))
        if [int(fold["fold"]) for fold in folds] != list(range(1, FOLDS + 1)):
            raise ValueError(f"{directory}: expected {FOLDS} distinct folds for {parameters}.")

        for metric in METRICS:
            values = np.array([float(fold[metric]) for fold in folds])
            if not np.isfinite(values).all():
                raise ValueError(f"{directory}: non-finite CV {metric} for {parameters}.")
            saved_mean, saved_sd = (float(row[f"{metric}_{stat}"]) for stat in ("mean", "std"))
            if metric == "accuracy":
                correct = np.rint(values * validation_size)
                if np.any((values < 0) | (values > 1)) or not np.array_equal(values, correct / validation_size):
                    raise ValueError(f"{directory}: invalid CV accuracies for {parameters}.")
                mean_matches = saved_mean == int(correct.sum()) / (FOLDS * validation_size)
            else:
                mean_matches = np.all(values > 0) and np.isclose(
                    saved_mean, values.mean(), rtol=1e-12, atol=1e-12,
                )
            if not mean_matches or saved_sd < 0 or not np.isclose(
                saved_sd, values.std(ddof=0), rtol=1e-12, atol=1e-12,
            ):
                raise ValueError(f"{directory}: CV {metric} mean or population SD differs for {parameters}.")

    print(f"Validated {directory.relative_to(RESULTS_ROOT)}: {len(summaries)} configurations, "
          f"{sum(map(len, folds_by_id.values()))} folds.")
    return max(summaries, key=lambda row: float(row["accuracy_mean"]))


# Validate the test summary, prediction order and labels, then count test outcomes
def load_model(
    classifier: str, directory: Path, training_size: int, support: np.ndarray,
) -> tuple[ModelResult, np.ndarray, np.ndarray]:
    cv = select_cv_winner(directory, training_size // FOLDS)
    test, = read_csv(directory / "test_results.csv")
    if any(test[key] != cv[key] for key in ("configuration_id", "hyperparameters")) or (
        "cv_accuracy_mean" in test and float(test["cv_accuracy_mean"]) != float(cv["accuracy_mean"])
    ):
        raise ValueError(f"{classifier}: independent test configuration does not match the CV winner.")

    rows = read_csv(directory / "test_predictions.csv")
    if (int(test["training_samples"]) != training_size
            or len(rows) != int(test["test_samples"]) or len(rows) != int(support.sum())):
        raise ValueError(f"{classifier}: training or test sample counts disagree.")
    if any(row["configuration_id"] != test["configuration_id"] or int(row["sample_index"]) != index
           for index, row in enumerate(rows)):
        raise ValueError(f"{classifier}: invalid prediction configuration IDs or sample indices.")
    truth, predictions = np.array([(int(row["y_true"]), int(row["y_pred"])) for row in rows]).T
    if np.any((truth < 0) | (truth >= len(support)) | (predictions < 0) | (predictions >= len(support))):
        raise ValueError(f"{classifier}: invalid Fashion-MNIST class IDs.")

    counts = np.zeros((len(support), len(support)), dtype=int)
    np.add.at(counts, (truth, predictions), 1)
    correct = int(counts.trace())
    accuracy = float(test["accuracy"])
    incorrect = len(rows) - correct
    if (not np.array_equal(counts.sum(axis=1), support) or correct != int(test["correct_samples"])
            or incorrect != int(test["incorrect_samples"]) or accuracy != correct / len(rows)):
        raise ValueError(f"{classifier}: test predictions disagree with the class distribution or summary.")

    training = float(test["training_seconds"])
    prediction = float(test["prediction_seconds"])
    if not all(isfinite(seconds) and seconds > 0 for seconds in (training, prediction)):
        raise ValueError(f"{classifier}: expected positive finite final timings.")
    per_sample = 1_000 * prediction / len(rows)
    saved_cost = test.get("mean_batch_prediction_ms_per_sample")
    if saved_cost is not None and float(saved_cost) != per_sample:
        raise ValueError(f"{classifier}: saved batch cost per sample disagrees with final prediction time.")

    result = ModelResult(
        classifier=classifier, hyperparameters=cv["hyperparameters"],
        cv_accuracy_mean=float(cv["accuracy_mean"]), cv_accuracy_std=float(cv["accuracy_std"]),
        cv_training_seconds_mean=float(cv["training_seconds_mean"]),
        cv_training_seconds_std=float(cv["training_seconds_std"]),
        cv_prediction_seconds_mean=float(cv["prediction_seconds_mean"]),
        cv_prediction_seconds_std=float(cv["prediction_seconds_std"]),
        test_accuracy=accuracy, test_minus_cv_accuracy_pp=100 * (accuracy - float(cv["accuracy_mean"])),
        correct_samples=correct, incorrect_samples=incorrect, final_training_seconds=training,
        final_prediction_seconds=prediction, mean_batch_prediction_ms_per_sample=per_sample,
        final_training_plus_prediction_seconds=training + prediction,
    )
    return result, counts, truth


# Minimize the costs and negated accuracy to find each model's dominators
def find_dominators(accuracy: np.ndarray, *costs: np.ndarray) -> list[np.ndarray]:
    objectives = np.column_stack((-accuracy, *costs))
    return [
        np.flatnonzero(np.all(objectives <= candidate, axis=1) & np.any(objectives < candidate, axis=1))
        for candidate in objectives
    ]


# Write the consolidated metrics and the class-by-model recall percentages
def save_tables(results: Sequence[ModelResult], classes: list[str], recalls: np.ndarray) -> None:
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    rows = [asdict(result) for result in results]
    with (COMPARISON_DIR / "model_comparison.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (COMPARISON_DIR / "per_class_recall.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["class_id", "class_name", *(result.classifier for result in results)])
        for class_id, (name, values) in enumerate(zip(classes, recalls.tolist(), strict=True)):
            writer.writerow([class_id, name, *values])


# Compare CV and test accuracy alongside the two independent test timings
def plot_overall(results: Sequence[ModelResult], training: np.ndarray, prediction: np.ndarray) -> Figure:
    figure = Figure(figsize=(13, 4.8), layout="constrained")
    figure.suptitle("Selected classifiers on Fashion-MNIST", fontsize=17, fontweight="bold")
    accuracy_ax, fit_ax, predict_ax = figure.subplots(1, 3, sharey=True, width_ratios=(1.34, 1, 1))
    positions = np.arange(len(results))
    colors = [color for _, color in MODEL_SOURCES.values()]

    for y, result, color in zip(positions, results, colors, strict=True):
        cv, sd = 100 * result.cv_accuracy_mean, 100 * result.cv_accuracy_std
        test = 100 * result.test_accuracy
        accuracy_ax.errorbar(cv, y - 0.18, xerr=sd, fmt="o", color=color, markerfacecolor="white",
                             markeredgewidth=1.35, markersize=6, linewidth=1.3, capsize=3)
        accuracy_ax.plot(test, y + 0.18, "D", color=color, markersize=5.5)
        for value, anchor, height in ((cv, cv + sd, y - 0.18), (test, test, y + 0.18)):
            accuracy_ax.annotate(f"{value:.2f}%", (anchor, height), xytext=(6, 0),
                                 textcoords="offset points", va="center", fontsize=9)

    low = min(min(result.cv_accuracy_mean - result.cv_accuracy_std, result.test_accuracy)
              for result in results)
    high = max(max(result.cv_accuracy_mean + result.cv_accuracy_std, result.test_accuracy)
               for result in results)
    accuracy_ax.set(title="Accuracy", xlabel="Accuracy (%)",
                    xlim=(floor(100 * low) - 0.25, ceil(100 * high) + 2.25))
    accuracy_ax.xaxis.set_major_locator(MultipleLocator(2))
    accuracy_ax.set_yticks(positions, labels=PLOT_NAMES)
    accuracy_ax.set_ylim(len(positions) - 0.5, -0.5)
    legend = [
        Line2D([], [], marker="o", color=TEXT_COLOR, markerfacecolor="white", linestyle="none",
               label="CV mean ± 1 population SD"),
        Line2D([], [], marker="D", color=TEXT_COLOR, linestyle="none", label="Test accuracy"),
    ]
    figure.legend(handles=legend, loc="outside lower center", ncols=2, frameon=False)

    for ax, values, title in (
        (fit_ax, training, "Final training time"), (predict_ax, prediction, "Final prediction time")
    ):
        ax.set(xscale="log", xlim=(min(values) / 2, max(values) * 7),
               title=title, xlabel="Time (s, log scale)")
        ax.scatter(values, positions, color=colors, s=44, zorder=3)
        for seconds, y in zip(values, positions, strict=True):
            ax.annotate(f"{seconds:.3f}" if seconds < 1 else f"{seconds:.2f}", (seconds, y), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=9)

    for ax in (accuracy_ax, fit_ax, predict_ax):
        ax.set_axisbelow(True)
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    return figure


# Mark each two-objective frontier and label all measured models
def plot_tradeoff(
    accuracy: np.ndarray, training: np.ndarray, prediction: np.ndarray,
    training_dominators: list[np.ndarray], prediction_dominators: list[np.ndarray],
) -> Figure:
    figure = Figure(figsize=(11.6, 4.7), layout="constrained")
    figure.suptitle("Test accuracy and computational cost", fontsize=17, fontweight="bold")
    axes = figure.subplots(1, 2, sharey=True)
    accuracy_percent = 100 * accuracy
    colors = [color for _, color in MODEL_SOURCES.values()]
    for ax, cost, dominators, title in zip(
        axes, (training, prediction), (training_dominators, prediction_dominators),
        ("Final training time", "Final prediction time"), strict=True,
    ):
        frontier = sorted((i for i, better in enumerate(dominators) if not better.size), key=cost.__getitem__)
        ax.step(cost[frontier], accuracy_percent[frontier], where="post",
                color="#8494A5", linewidth=1, linestyle="--")
        ax.scatter(cost, accuracy_percent, c=colors, s=53, zorder=3)
        ax.scatter(cost[frontier], accuracy_percent[frontier], facecolors="none",
                   edgecolors=TEXT_COLOR, s=140, linewidths=1, zorder=4)
        for name, seconds, score in zip(PLOT_NAMES, cost, accuracy_percent, strict=True):
            right = seconds < np.sqrt(min(cost) * max(cost))
            offset = 8 if right else -8
            vertical = -11 if name == "Linear SVM" else 8
            ax.annotate(name, (seconds, score), xytext=(offset, vertical), textcoords="offset points",
                        ha="left" if right else "right", va="center", fontsize=9)
        ax.set(xscale="log", xlim=(min(cost) / 1.65, max(cost) * 1.45), title=title,
               xlabel="Time (s, log scale)")
        ax.set_axisbelow(True)
        ax.grid()
    axes[0].set(ylabel="Independent test accuracy (%)",
                ylim=(floor(min(accuracy_percent)), ceil(max(accuracy_percent)) + 0.25))
    ring = Line2D([], [], marker="o", color=TEXT_COLOR, markerfacecolor="none", markersize=9,
                  linestyle="none", label="Pareto-optimal for the two axes shown")
    figure.legend(handles=[ring], loc="outside lower center", frameon=False)
    return figure


# Draw a shared-scale recall heatmap and outline every row maximum
def plot_recall(classes: list[str], recalls: np.ndarray) -> Figure:
    figure = Figure(figsize=(10.2, 6), layout="constrained")
    ax = figure.subplots()
    figure.suptitle("Per-class recall on the Fashion-MNIST test set", fontsize=17, fontweight="bold")
    image = ax.imshow(recalls, cmap="Blues", vmin=0, vmax=100, interpolation="none", aspect="auto")
    ax.set_xticks(range(len(PLOT_NAMES)), labels=PLOT_NAMES)
    ax.set_yticks(range(len(classes)), labels=classes)
    ax.set_ylabel("True class")
    ax.tick_params(length=0, labelsize=10)
    ax.set_xticks(np.arange(len(PLOT_NAMES) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(classes) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_axisbelow(True)
    for (row, column), value in np.ndenumerate(recalls):
        best = value == recalls[row].max()
        if best:
            ax.add_patch(Rectangle((column - 0.46, row - 0.43), 0.92, 0.86,
                                   fill=False, edgecolor="#FCD34D", linewidth=1.7))
        ax.text(column, row, f"{value:.1f}%", ha="center", va="center", fontsize=10,
                color="white" if value >= 68 else TEXT_COLOR, fontweight="bold" if best else "normal")
    figure.colorbar(image, ax=ax, pad=0.018, format=PercentFormatter(100), label="Recall")
    figure.supxlabel("Gold outline marks the highest recall in each class", fontsize=10)
    return figure


# Draw one ranked test metric with labels offset from the ends of the bars
def draw_test_bars(
    ax: Axes, values: dict[str, float], title: str, xlabel: str, *, accuracy: bool,
) -> None:
    names = sorted(values, key=values.__getitem__, reverse=accuracy)
    plot_names = dict(zip(MODEL_SOURCES, PLOT_NAMES, strict=True))
    widths = [values[name] * (100 if accuracy else 1) for name in names]
    bars = ax.barh(
        [plot_names[name] for name in names], widths,
        color=[MODEL_SOURCES[name][1] for name in names], height=0.56,
    )
    ax.bar_label(bars, fmt="%.2f%%" if accuracy else "%.3f", padding=5,
                 color=TEXT_COLOR, fontsize=12, fontweight="bold")
    ax.set(xlim=(0, 100 if accuracy else 1.3 * max(widths)), xlabel=xlabel)
    ax.set_title(title, loc="left", fontsize=16, pad=10)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, labelsize=13, pad=7)
    ax.tick_params(axis="x", length=0, labelsize=10, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="x")
    if accuracy:
        ax.xaxis.set_major_locator(MultipleLocator(25))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=(1, 2, 2.5, 5, 10)))


# Export the report charts using only the finalized comparison table
def save_report_figures() -> None:
    charts = (
        ("test_accuracy", "test_accuracy_comparison.png", "Test accuracy", "10,000 test images"),
        ("final_training_seconds", "training_time_comparison.png",
         "Training time", "Seconds · 60,000 training images"),
        ("final_prediction_seconds", "prediction_time_comparison.png",
         "Prediction time", "Seconds · 10,000 test images"),
    )
    rows = read_csv(COMPARISON_DIR / "model_comparison.csv")
    if len(rows) != len(MODEL_SOURCES) or {row["classifier"] for row in rows} != MODEL_SOURCES.keys():
        raise ValueError("Expected one consolidated result for each of the six classifiers.")
    metrics = {}
    for column, *_ in charts:
        values = {row["classifier"]: float(row[column]) for row in rows}
        if any(not isfinite(value) or value < 0 for value in values.values()) or (
            max(values.values()) > 1 if column == "test_accuracy" else max(values.values()) == 0
        ):
            raise ValueError(f"Invalid values in {column}.")
        metrics[column] = values

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with rc_context({**STYLE, "figure.facecolor": "white", "axes.facecolor": "white",
                     "axes.spines.left": False, "axes.labelsize": 11,
                     "figure.constrained_layout.w_pad": 0.10, "figure.constrained_layout.h_pad": 0.075}):
        overview = Figure(figsize=(12.8, 3.8), layout="constrained")
        panels = overview.subplots(1, 3)
        figures = {}
        for panel, (column, filename, title, xlabel) in zip(panels, charts, strict=True):
            figure = Figure(figsize=(7.4, 3.8), layout="constrained")
            for ax in (figure.subplots(), panel):
                draw_test_bars(ax, metrics[column], title, xlabel, accuracy=column == "test_accuracy")
            figures[filename] = figure
        figures["final_comparison_overview.png"] = overview
        for filename, figure in figures.items():
            path = FIGURES_DIR / filename
            figure.savefig(path, dpi=300, facecolor="white")
            print(f"Saved {path.relative_to(PROJECT_ROOT)}")


# Print rankings, pairwise accuracy differences, and the measured cost trade-offs
def report_comparison(results: Sequence[ModelResult], training: np.ndarray, prediction: np.ndarray) -> None:
    for title, metric, higher_first, scale, unit in (
        ("CV accuracy", "cv_accuracy_mean", True, 100, "%"),
        ("Test accuracy", "test_accuracy", True, 100, "%"),
        ("Final training", "final_training_seconds", False, 1, " s"),
        ("Final prediction", "final_prediction_seconds", False, 1, " s"),
        ("Final training + prediction", "final_training_plus_prediction_seconds", False, 1, " s"),
    ):
        ranked = sorted(results, key=lambda result: getattr(result, metric), reverse=higher_first)
        order = " > " if higher_first else " < "
        print(f"{title}: " + order.join(
            f"{result.classifier} ({scale * getattr(result, metric):.6f}{unit})" for result in ranked
        ))

    test_ranking = sorted(results, key=lambda result: result.test_accuracy, reverse=True)
    cv_ranking = sorted(results, key=lambda result: result.cv_accuracy_mean, reverse=True)
    reference = prediction[list(MODEL_SOURCES).index("RBF SVM")]
    for result in results:
        print(f"{result.classifier}: rank {cv_ranking.index(result) + 1} in CV, "
              f"{test_ranking.index(result) + 1} on test; test minus CV {result.test_minus_cv_accuracy_pp:+.6f} pp; "
              f"RBF-relative prediction speedup {reference / result.final_prediction_seconds:.4f}x; "
              f"{result.mean_batch_prediction_ms_per_sample:.8f} ms/image.")

    print("Pairwise differences (first model minus second)")
    for first, second in combinations(results, 2):
        print(f"  {first.classifier} / {second.classifier}: "
              f"CV {100 * (first.cv_accuracy_mean - second.cv_accuracy_mean):+.6f} pp; "
              f"test {100 * (first.test_accuracy - second.test_accuracy):+.2f} pp; "
              f"fit {first.final_training_seconds - second.final_training_seconds:+.6f} s; "
              f"prediction {first.final_prediction_seconds - second.final_prediction_seconds:+.6f} s.")

    print("Theoretical total cost for r batches of 10,000 images (seconds)")
    for result, fit, predict in zip(results, training, prediction, strict=True):
        print(f"  {result.classifier}: {fit:.8f} + r * {predict:.8f}")
    indices = {result.classifier: i for i, result in enumerate(results)}
    for first, second in (("k-NN", "MLP"), ("MLP", "Random Forest")):
        i, j = indices[first], indices[second]
        slope = prediction[i] - prediction[j]
        crossover = (training[j] - training[i]) / slope if slope else 0
        if crossover <= 0:
            print(f"  {first} / {second}: no positive break-even.")
            continue
        before, after = (first, second) if slope > 0 else (second, first)
        print(f"  {first} / {second}: break-even at {crossover:.6f} batches; "
              f"{before} cheaper before it, {after} cheaper after it "
              f"(first integer batch beyond it: {int(crossover) + 1}).")


# Report recall extremes and the directed errors for the requested classes
def report_errors(classes: list[str], recalls: np.ndarray, counts: np.ndarray) -> None:
    for name, values in zip(classes, recalls, strict=True):
        highest = ", ".join(model for model, value in zip(PLOT_NAMES, values, strict=True) if value == max(values))
        lowest = ", ".join(model for model, value in zip(PLOT_NAMES, values, strict=True) if value == min(values))
        print(f"{name}: mean {values.mean():.3f}%; highest {max(values):.1f}% ({highest}); "
              f"lowest {min(values):.1f}% ({lowest}).")
    lowest_in_every_model = np.all(recalls == recalls.min(axis=0), axis=1)
    print("Lowest recall in every model: " + ", ".join(
        name for name, lowest in zip(classes, lowest_in_every_model, strict=True) if lowest
    ))

    tops = [classes.index(name) for name in ("Shirt", "T-shirt/top", "Pullover", "Coat")]
    totals = counts.sum(axis=0)
    pairs = sorted(((i, j) for i in tops for j in tops if i != j),
                   key=lambda pair: totals[pair], reverse=True)
    print("Top directed confusions among Shirt, T-shirt/top, Pullover and Coat")
    for i, j in pairs[:6]:
        print(f"  {classes[i]} -> {classes[j]}: {totals[i, j]} total; "
              + ", ".join(f"{name} {count}" for name, count in zip(PLOT_NAMES, counts[:, i, j], strict=True)))
    for model, names in (("k-NN", ("Sandal",)), ("MLP", ("Shirt", "Pullover", "Coat"))):
        matrix = counts[PLOT_NAMES.index(model)]
        for name in names:
            i = classes.index(name)
            errors = sorted((j for j in range(len(classes)) if j != i), key=lambda j: matrix[i, j], reverse=True)
            print(f"  {model} {name} ({matrix[i].sum() - matrix[i, i]} errors): "
                  + ", ".join(f"{classes[j]} {matrix[i, j]}" for j in errors[:3]))


# Assemble the complete comparison from saved records before writing any output
def main() -> None:
    rows = sorted(read_csv(RESULTS_ROOT / "class_distribution.csv"), key=lambda row: int(row["class_id"]))
    classes = [row["class_name"] for row in rows]
    training_size = sum(int(row["train_count"]) for row in rows)
    support = np.array([int(row["test_count"]) for row in rows])
    if ([int(row["class_id"]) for row in rows] != list(range(10))
            or len(set(classes)) != len(classes) or training_size != 60_000
            or not np.array_equal(support, np.full(10, 1_000))):
        raise ValueError("Unexpected official Fashion-MNIST class distribution.")

    results, matrices, truth = zip(*(
        load_model(name, RESULTS_ROOT / directory, training_size, support)
        for name, (directory, _) in MODEL_SOURCES.items()
    ), strict=True)
    if not all(np.array_equal(labels, truth[0]) for labels in truth[1:]):
        raise ValueError("Models disagree on the ground-truth labels in test sample order.")
    print(f"Validated {len(truth[0]):,} ordered predictions per model, identical ground truth, "
          "official class supports, CV winners and independent test summary counts.")

    counts = np.stack(matrices)
    recalls = np.column_stack([class_percentages(matrix).diagonal() for matrix in counts])
    accuracy = np.array([result.test_accuracy for result in results])
    training = np.array([result.final_training_seconds for result in results])
    prediction = np.array([result.final_prediction_seconds for result in results])
    training_dominators = find_dominators(accuracy, training)
    prediction_dominators = find_dominators(accuracy, prediction)
    joint_dominators = find_dominators(accuracy, training, prediction)
    print("Dominance requires equal or higher accuracy, equal or lower costs for the objectives shown, "
          "and strict improvement on at least one objective.")
    for label, dominators in (
        ("accuracy and training", training_dominators),
        ("accuracy and prediction", prediction_dominators),
        ("accuracy, training and prediction", joint_dominators),
    ):
        print(f"Pareto-optimal for {label}: "
              + ", ".join(result.classifier for result, better in zip(results, dominators, strict=True)
                          if not better.size))
        for result, better in zip(results, dominators, strict=True):
            if better.size:
                print(f"  {result.classifier} dominated by " + ", ".join(results[i].classifier for i in better))

    save_tables(results, classes, recalls)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with rc_context({**STYLE, "figure.facecolor": "white", "axes.facecolor": "white"}):
        figures = {
            "overall_performance.png": plot_overall(results, training, prediction),
            "accuracy_cost_tradeoff.png": plot_tradeoff(
                accuracy, training, prediction, training_dominators, prediction_dominators,
            ),
            "per_class_recall.png": plot_recall(classes, recalls),
        }
        for filename, figure in figures.items():
            path = FIGURES_DIR / filename
            figure.savefig(path, dpi=300, facecolor="white")
            print(f"Saved {path.relative_to(PROJECT_ROOT)}")
    report_comparison(results, training, prediction)
    report_errors(classes, recalls, counts)


if __name__ == "__main__":
    parser = ArgumentParser(description="Generate classifier comparison figures from saved results.")
    parser.add_argument("--report-figures-only", action="store_true",
                        help="Generate the four report charts from model_comparison.csv.")
    if parser.parse_args().report_figures_only:
        save_report_figures()
    else:
        main()
