"""Lecture et écriture de datasets au format binaire IDX de MNIST."""
import struct

import numpy as np

from MnistDataLoader import MnistDataloader


def load_idx(train_images, train_labels, test_images, test_labels):
    """Renvoie {'train': (x, y), 'test': (x, y)} : images uint8 [N, 28, 28], labels [N]."""
    (x_train, y_train), (x_test, y_test) = MnistDataloader(train_images, train_labels, test_images, test_labels).load_data()
    dataset = {'train': (np.array(x_train, dtype=np.uint8), np.array(y_train)),
               'test': (np.array(x_test, dtype=np.uint8), np.array(y_test))}
    for x, y in dataset.values():
        assert x.shape[1:] == (28, 28) and len(x) == len(y)
    return dataset


def save_idx(images, labels, images_path, labels_path):
    """Écrit images (magic 2051) et labels (magic 2049)."""
    n_samples, rows, cols = images.shape
    with open(images_path, "wb") as f:
        f.write(struct.pack(">IIII", 2051, n_samples, rows, cols))
        f.write(images.astype(np.uint8).tobytes())
    with open(labels_path, "wb") as f:
        f.write(struct.pack(">II", 2049, n_samples))
        f.write(labels.astype(np.uint8).tobytes())
