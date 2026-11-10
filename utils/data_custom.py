"""Chargement des chiffres custom prétraités (mise run data:custom:preprocess) au format {'custom': (x, y)}."""
from os.path import join, dirname, abspath

import numpy as np

from MnistDataLoader import MnistDataloader

CUSTOM_DIR = join(dirname(dirname(abspath(__file__))), 'data/custom_digits_28x28')


def load_custom():
    x, y = MnistDataloader(None, None, None, None).read_images_labels(
        join(CUSTOM_DIR, 'custom-images-idx3-ubyte'), join(CUSTOM_DIR, 'custom-labels-idx1-ubyte'))
    x, y = np.array(x, dtype=np.uint8), np.array(y)
    assert x.shape[1:] == (28, 28) and len(x) == len(y)
    return {'custom': (x, y)}
