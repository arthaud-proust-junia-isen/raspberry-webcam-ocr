"""Data augmentation du train d'un dataset 28x28 : copies aléatoires (échelle 0.9-1.1, skew horizontal et vertical ±15°,
rotation ±15°, jamais de miroir). Le test n'est pas augmenté."""
import math
import os
from os.path import join

import numpy as np
from PIL import Image

from idx import save_idx


def affine_28(img: np.ndarray, scale: float, skew_x: float, skew_y: float, rotation: float) -> np.ndarray:
    """Applique échelle, skew horizontal/vertical et rotation (en degrés) autour du centre de l'image."""
    shear_x = np.array([[1, math.tan(math.radians(skew_x))], [0, 1]])
    shear_y = np.array([[1, 0], [math.tan(math.radians(skew_y)), 1]])
    r = math.radians(rotation)
    rot = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    # PIL attend la transformation inverse (pixel de sortie -> pixel d'entrée)
    inv = np.linalg.inv(rot @ shear_y @ shear_x * scale)
    center = np.array([img.shape[1], img.shape[0]]) / 2
    offset = center - inv @ center
    coeffs = (inv[0, 0], inv[0, 1], offset[0], inv[1, 0], inv[1, 1], offset[1])
    out = Image.fromarray(img, mode="L").transform(
        img.shape[::-1], Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BILINEAR, fillcolor=0
    )
    return np.asarray(out, dtype=np.uint8)


def augment(images: np.ndarray, labels: np.ndarray, copies: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Renvoie les images d'origine suivies de `copies` versions transformées aléatoirement de chacune."""
    augmented = [
        affine_28(img, rng.uniform(0.9, 1.1), rng.uniform(-15, 15), rng.uniform(-15, 15), rng.uniform(-15, 15))
        for _ in range(copies)
        for img in images
    ]
    return np.concatenate([images, np.array(augmented, dtype=np.uint8).reshape(-1, *images.shape[1:])]), np.tile(labels, copies + 1)


def augment_train(dataset, out_dir, copies, seed):
    """Augmente dataset['train'] et l'écrit dans <out_dir>/train-{images-idx3,labels-idx1}-ubyte."""
    if copies < 1:
        raise ValueError("copies doit être au moins 1")
    images, labels = dataset['train']
    assert np.array_equal(affine_28(images[0], 1, 0, 0, 0), images[0]), "la transformation identité doit être neutre"
    images, labels = augment(images, labels, copies, np.random.default_rng(seed))
    os.makedirs(out_dir, exist_ok=True)
    images_path, labels_path = join(out_dir, 'train-images-idx3-ubyte'), join(out_dir, 'train-labels-idx1-ubyte')
    save_idx(images, labels, images_path, labels_path)
    print(f"Train augmenté : {len(dataset['train'][0])} -> {len(images)} images ({copies} copies) -> {images_path}, {labels_path}")
