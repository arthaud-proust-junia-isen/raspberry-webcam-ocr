"""Chargement du MNIST au format {'train': (x, y), 'test': (x, y)} en tableaux numpy."""
from os.path import join, dirname, abspath

import numpy as np

from MnistDataLoader import MnistDataloader

MNIST_DIR = join(dirname(dirname(abspath(__file__))), 'data/mnist')


def load_mnist():
    (x_train, y_train), (x_test, y_test) = MnistDataloader(
        join(MNIST_DIR, 'train-images-idx3-ubyte'), join(MNIST_DIR, 'train-labels-idx1-ubyte'),
        join(MNIST_DIR, 't10k-images-idx3-ubyte'), join(MNIST_DIR, 't10k-labels-idx1-ubyte'),
    ).load_data()
    dataset = {'train': (np.array(x_train, dtype=np.uint8), np.array(y_train)),
               'test': (np.array(x_test, dtype=np.uint8), np.array(y_test))}
    assert dataset['train'][0].shape == (60000, 28, 28) and dataset['test'][0].shape == (10000, 28, 28)
    return dataset
