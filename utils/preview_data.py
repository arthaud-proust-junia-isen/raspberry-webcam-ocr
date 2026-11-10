"""Affiche des images aléatoires d'un dataset {nom: (x, y)} (ex. {'train': ..., 'test': ...})."""
import random

import matplotlib.pyplot as plt


def preview(dataset, n=15):
    per_split = max(1, n // len(dataset))
    samples = [(x, y, name, i) for name, (x, y) in dataset.items()
               for i in random.sample(range(len(x)), min(per_split, len(x)))]

    cols = 5
    plt.figure(figsize=(30, 20))
    for k, (x, y, name, i) in enumerate(samples, 1):
        plt.subplot(len(samples) // cols + 1, cols, k)
        plt.imshow(x[i], cmap=plt.cm.gray)
        plt.title(f'{name} image [{i}] = {y[i]}', fontsize=15)
    plt.show()
