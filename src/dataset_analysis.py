import csv
import random
from pathlib import Path

import torch
from matplotlib.figure import Figure

from .dataset import load_fashion_mnist


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RANDOM_SEED = 42


# Summarize the cached splits and save one reproducibly sampled training image per class.
def main() -> None:
    train_set, test_set = load_fashion_mnist(download=False)
    class_names = train_set.classes
    train_counts = torch.bincount(train_set.targets, minlength=len(class_names)).tolist()
    test_counts = torch.bincount(test_set.targets, minlength=len(class_names)).tolist()

    csv_path = PROJECT_ROOT / "results" / "class_distribution.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["class_id", "class_name", "train_count", "test_count"])
        for class_id, class_name in enumerate(class_names):
            writer.writerow([class_id, class_name, train_counts[class_id], test_counts[class_id]])

    for name, dataset, counts in (
        ("Training", train_set, train_counts),
        ("Test", test_set, test_counts),
    ):
        minimum, maximum = torch.aminmax(dataset.data)
        print(
            f"{name}: {len(dataset):,} samples, balanced={len(set(counts)) == 1}, "
            f"pixel range=[{minimum.item()}, {maximum.item()}]"
        )

    rng = random.Random(RANDOM_SEED)
    figure = Figure(figsize=(10, 4.5), layout="constrained")
    figure.suptitle("Fashion-MNIST training samples")
    axes = figure.subplots(2, 5)
    for class_id, axis in enumerate(axes.flat):
        class_indices = torch.where(train_set.targets == class_id)[0].tolist()
        image_index = rng.choice(class_indices)
        axis.imshow(train_set.data[image_index], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axis.set_title(class_names[class_id])
        axis.set_axis_off()

    figure_path = PROJECT_ROOT / "figures" / "fashion_mnist_samples.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=300)


if __name__ == "__main__":
    main()
