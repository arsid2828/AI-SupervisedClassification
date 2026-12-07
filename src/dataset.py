#loads fashion mnist and converts its images and labels into numpy arrays


from pathlib import Path

import numpy as np
from torchvision.datasets import FashionMNIST

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

#load the splits
def load_preprocessed_fashion_mnist(download=True):
    train_set = FashionMNIST(root=DATA_DIR, train=True,download=download)
    test_set = FashionMNIST(root=DATA_DIR, train=False,download=download)
    X_train, y_train = _preprocess_split(train_set)
    X_test, y_test = _preprocess_split(test_set)
    return X_train, y_train, X_test, y_test

#flatten each image, normalize the pixels, and convert the labels
def _preprocess_split(dataset):
    pixels = dataset.data.numpy().reshape(len(dataset), -1)
    features = np.divide(pixels, 255, dtype=np.float32)
    labels = dataset.targets.numpy().astype(np.int64, copy=False)
    return features, labels
