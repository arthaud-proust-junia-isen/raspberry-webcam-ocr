"""Chargement du MNIST, avec ou sans augmentation du train, au format {'train': (x, y), 'test': (x, y)} en tableaux numpy."""
from os.path import join, dirname, abspath

from idx import load_idx

DATA_DIR = join(dirname(dirname(abspath(__file__))), 'data')
MNIST_DIR = join(DATA_DIR, 'mnist')
MNIST_AUGMENTED_DIR = join(DATA_DIR, 'mnist_augmented')
TEST = (join(MNIST_DIR, 't10k-images-idx3-ubyte'), join(MNIST_DIR, 't10k-labels-idx1-ubyte'))


def load_mnist():
    dataset = load_idx(join(MNIST_DIR, 'train-images-idx3-ubyte'), join(MNIST_DIR, 'train-labels-idx1-ubyte'), *TEST)
    assert dataset['train'][0].shape == (60000, 28, 28) and dataset['test'][0].shape == (10000, 28, 28)
    return dataset


def load_mnist_augmented():
    """Train augmenté (mise run data:mnist:augment), test MNIST d'origine."""
    return load_idx(join(MNIST_AUGMENTED_DIR, 'train-images-idx3-ubyte'),
                    join(MNIST_AUGMENTED_DIR, 'train-labels-idx1-ubyte'), *TEST)
