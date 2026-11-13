"""Datasets d'entraînement (MNIST et chiffres custom, avec ou sans augmentation du train), chargés en TensorDataset PyTorch."""
from os.path import abspath, dirname, join

import torch
from torch.utils.data import TensorDataset

from idx import load_idx

DATA_DIR = join(dirname(dirname(abspath(__file__))), 'data')
MNIST_DIR = join(DATA_DIR, 'mnist')
MNIST_AUGMENTED_DIR = join(DATA_DIR, 'mnist_augmented')
MNIST_TEST = (join(MNIST_DIR, 't10k-images-idx3-ubyte'), join(MNIST_DIR, 't10k-labels-idx1-ubyte'))
CUSTOM_DIR = join(DATA_DIR, 'custom_digits_28x28')
CUSTOM_AUGMENTED_DIR = join(DATA_DIR, 'custom_digits_28x28_augmented')
CUSTOM_TEST = (join(CUSTOM_DIR, 'custom-test-images-idx3-ubyte'), join(CUSTOM_DIR, 'custom-test-labels-idx1-ubyte'))

# Chaque fonction renvoie {'train': (x, y), 'test': (x, y)} en tableaux numpy ; les variantes augmentées gardent le test d'origine


def load_mnist():
    dataset = load_idx(join(MNIST_DIR, 'train-images-idx3-ubyte'), join(MNIST_DIR, 'train-labels-idx1-ubyte'), *MNIST_TEST)
    assert dataset['train'][0].shape == (60000, 28, 28) and dataset['test'][0].shape == (10000, 28, 28)
    return dataset


def load_mnist_augmented():
    """Train augmenté par mise run data:mnist:augment."""
    return load_idx(join(MNIST_AUGMENTED_DIR, 'train-images-idx3-ubyte'),
                    join(MNIST_AUGMENTED_DIR, 'train-labels-idx1-ubyte'), *MNIST_TEST)


def load_custom():
    """Chiffres custom prétraités par mise run data:custom:preprocess."""
    return load_idx(join(CUSTOM_DIR, 'custom-train-images-idx3-ubyte'),
                    join(CUSTOM_DIR, 'custom-train-labels-idx1-ubyte'), *CUSTOM_TEST)


def load_custom_augmented():
    """Train augmenté par mise run data:custom:augment."""
    return load_idx(join(CUSTOM_AUGMENTED_DIR, 'train-images-idx3-ubyte'),
                    join(CUSTOM_AUGMENTED_DIR, 'train-labels-idx1-ubyte'), *CUSTOM_TEST)


DATASETS = {
    'mnist': load_mnist,
    'mnist-augmented': load_mnist_augmented,
    'custom': load_custom,
    'custom-augmented': load_custom_augmented
}


def load_dataset(name):
    """Renvoie les TensorDataset (train, test) : images float [N,1,28,28] dans [0,1], labels long."""
    if name not in DATASETS:
        raise ValueError(f"Dataset inconnu {name!r}, attendu : {list(DATASETS)}")

    def to_dataset(x, y):
        return TensorDataset(torch.from_numpy(x).float().div(255).unsqueeze(1), torch.from_numpy(y).long())

    dataset = DATASETS[name]()
    return to_dataset(*dataset['train']), to_dataset(*dataset['test'])
