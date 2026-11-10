"""Chargement des chiffres custom prétraités (mise run data:custom:preprocess) au format {'train': (x, y), 'test': (x, y)}."""
from os.path import join, dirname, abspath

import numpy as np

from MnistDataLoader import MnistDataloader

CUSTOM_DIR = join(dirname(dirname(abspath(__file__))), 'data/custom_digits_28x28')


def load_custom():
    (x_train, y_train), (x_test, y_test) = MnistDataloader(
        join(CUSTOM_DIR, 'custom-train-images-idx3-ubyte'), join(CUSTOM_DIR, 'custom-train-labels-idx1-ubyte'),
        join(CUSTOM_DIR, 'custom-test-images-idx3-ubyte'), join(CUSTOM_DIR, 'custom-test-labels-idx1-ubyte'),
    ).load_data()
    dataset = {'train': (np.array(x_train, dtype=np.uint8), np.array(y_train)),
               'test': (np.array(x_test, dtype=np.uint8), np.array(y_test))}
    for x, y in dataset.values():
        assert x.shape[1:] == (28, 28) and len(x) == len(y)
    return dataset
