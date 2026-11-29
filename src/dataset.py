from pathlib import Path

import numpy as np
from torchvision.datasets import FashionMNIST


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


#Load the official training and test splits in that order
def load_fashion_mnist(download: bool = True) -> tuple[FashionMNIST, FashionMNIST]:
    train_set = FashionMNIST(root=DATA_DIR, train=True, download=download)
    test_set = FashionMNIST(root=DATA_DIR, train=False, download=download)
    return train_set, test_set


# Load and preprocess only the cached training split
def load_preprocessed_fashion_mnist_training() -> tuple[np.ndarray, np.ndarray]:
    train_set = FashionMNIST(root=DATA_DIR, train=True, download=False)
    return _preprocess_split(train_set)


# Return training features and labels, then test features and labels, in original order
def load_preprocessed_fashion_mnist(
    download: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_set, test_set = load_fashion_mnist(download=download)
    X_train, y_train = _preprocess_split(train_set)
    X_test, y_test = _preprocess_split(test_set)
    return X_train, y_train, X_test, y_test


# Flatten images row by row and normalize pixels to [0, 1] as float32
def _preprocess_split(dataset: FashionMNIST) -> tuple[np.ndarray, np.ndarray]:
    pixels = dataset.data.numpy().reshape(len(dataset), -1)
    features = np.divide(pixels, 255, dtype=np.float32)
    labels = dataset.targets.numpy().astype(np.int64, copy=False)
    return features, labels
