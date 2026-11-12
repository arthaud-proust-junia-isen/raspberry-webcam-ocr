"""Chargement des chiffres custom prétraités (mise run data:custom:preprocess), avec ou sans augmentation du train,
au format {'train': (x, y), 'test': (x, y)}."""
from os.path import join, dirname, abspath

from idx import load_idx

DATA_DIR = join(dirname(dirname(abspath(__file__))), 'data')
CUSTOM_DIR = join(DATA_DIR, 'custom_digits_28x28')
CUSTOM_AUGMENTED_DIR = join(DATA_DIR, 'custom_digits_28x28_augmented')
TEST = (join(CUSTOM_DIR, 'custom-test-images-idx3-ubyte'), join(CUSTOM_DIR, 'custom-test-labels-idx1-ubyte'))


def load_custom():
    return load_idx(join(CUSTOM_DIR, 'custom-train-images-idx3-ubyte'), join(CUSTOM_DIR, 'custom-train-labels-idx1-ubyte'), *TEST)


def load_custom_augmented():
    """Train augmenté (mise run data:custom:augment), test custom d'origine."""
    return load_idx(join(CUSTOM_AUGMENTED_DIR, 'train-images-idx3-ubyte'),
                    join(CUSTOM_AUGMENTED_DIR, 'train-labels-idx1-ubyte'), *TEST)
