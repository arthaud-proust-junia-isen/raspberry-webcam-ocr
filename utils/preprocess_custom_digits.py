#!/usr/bin/env python3
"""
Script de prétraitement des chiffres manuscrits personnalisés vers le format MNIST.

Étapes du pipeline (conformes au standard MNIST de LeCun et al.) :
1. Lecture de l'image et conversion en niveaux de gris (8 bits).
2. Inversion des couleurs (trait blanc sur fond noir : 0 = noir, 255 = blanc).
3. Détection et recadrage sur la boîte englobante (bounding box) du chiffre.
4. Épaississement morphologique adaptatif (pour compenser la finesse du trait Paint
   lors d'une réduction d'un facteur ~20x à ~35x).
5. Redimensionnement dans une boîte de 20x20 pixels en conservant les proportions
   (interpolation Lanczos / bilinéaire avec anti-aliasing).
6. Normalisation des intensités sur [0, 255].
7. Placement dans un canevas 28x28 et centrage par calcul du centre de masse
   (barycentre des intensités).
8. Export :
   - Images individuelles BMP 8-bit 28x28 (faciles à relire en C et Python)
   - Fichiers binaires IDX MNIST (custom-images-idx3-ubyte & custom-labels-idx1-ubyte)
   - Planche d'aperçu visuel (preview_custom_digits.png)
"""

import argparse
import glob
import os
import re
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def parse_label_from_filename(filepath: str) -> int:
    """Extrait le label (0-9) depuis un nom de fichier du type '0-00.bmp' ou 'digit_5_01.bmp'."""
    name = os.path.basename(filepath)
    match = re.match(r"^(\d)[-_]", name)
    if match:
        return int(match.group(1))
    # Fallback : premier chiffre trouvé dans le nom du fichier
    digits = re.findall(r"\d", name)
    if digits:
        return int(digits[0])
    raise ValueError(f"Impossible de déterminer le chiffre (label) pour le fichier : {filepath}")


def estimate_stroke_width(binary_crop: np.ndarray) -> float:
    """Estime l'épaisseur médiane du trait (en pixels) sur l'image binaire recadrée."""
    h, w = binary_crop.shape
    runs = []
    step = max(1, min(h, w) // 30)
    for r in range(0, h, step):
        row = binary_crop[r, :]
        if row.any():
            padded = np.concatenate(([False], row, [False]))
            starts = np.where(padded[1:] & ~padded[:-1])[0]
            ends = np.where(~padded[1:] & padded[:-1])[0]
            runs.extend(ends - starts)
    for c in range(0, w, step):
        col = binary_crop[:, c]
        if col.any():
            padded = np.concatenate(([False], col, [False]))
            starts = np.where(padded[1:] & ~padded[:-1])[0]
            ends = np.where(~padded[1:] & padded[:-1])[0]
            runs.extend(ends - starts)
    return float(np.median(runs)) if runs else 1.0


def center_by_mass(img_28: np.ndarray, bbox_28: tuple[int, int, int, int]) -> np.ndarray:
    """
    Décale l'image 28x28 pour que son centre de masse coïncide avec le centre (13.5, 13.5),
    tout en garantissant que le chiffre ne sorte pas du cadre 28x28.
    """
    total_mass = img_28.sum()
    if total_mass <= 0:
        return img_28

    y_indices, x_indices = np.indices(img_28.shape)
    cy = (y_indices * img_28).sum() / total_mass
    cx = (x_indices * img_28).sum() / total_mass

    target_c = 13.5
    shift_y = int(round(target_c - cy))
    shift_x = int(round(target_c - cx))

    # Contraindre le décalage pour ne jamais rogner les pixels non nuls du chiffre
    top, bottom, left, right = bbox_28
    shift_y = max(-top, min(27 - bottom, shift_y))
    shift_x = max(-left, min(27 - right, shift_x))

    centered = np.zeros_like(img_28)
    src_y0 = max(0, -shift_y)
    src_y1 = min(28, 28 - shift_y)
    src_x0 = max(0, -shift_x)
    src_x1 = min(28, 28 - shift_x)

    dst_y0 = src_y0 + shift_y
    dst_y1 = src_y1 + shift_y
    dst_x0 = src_x0 + shift_x
    dst_x1 = src_x1 + shift_x

    centered[dst_y0:dst_y1, dst_x0:dst_x1] = img_28[src_y0:src_y1, src_x0:src_x1]
    return centered


def preprocess_single_image(
    filepath: str,
    threshold: int = 20,
    target_inner_size: int = 20,
    target_stroke_px: float = 2.2,
) -> np.ndarray:
    """
    Convertit une image brute en tableau NumPy 28x28 (uint8) au format MNIST.
    """
    # 1. Lecture et conversion en niveaux de gris
    img = Image.open(filepath).convert("L")
    arr = np.array(img, dtype=np.uint8)

    # 2. Inversion automatique si le fond est clair (médiane > 127)
    if np.median(arr) > 127:
        arr = 255 - arr

    # Nettoyage du bruit de fond faible
    arr[arr < threshold] = 0

    # 3. Détection de la boîte englobante (bounding box)
    ys, xs = np.where(arr >= threshold)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((28, 28), dtype=np.uint8)

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    crop = arr[y_min : y_max + 1, x_min : x_max + 1]
    h, w = crop.shape
    max_dim = max(h, w)

    # 4. Épaississement adaptatif si le trait une fois réduit à 20x20 est trop fin (< target_stroke_px)
    scale = target_inner_size / float(max_dim)
    stroke_px = estimate_stroke_width(crop >= 128)
    projected_stroke = stroke_px * scale

    if projected_stroke < target_stroke_px and max_dim > target_inner_size:
        needed_extra_px = (target_stroke_px - projected_stroke) / scale
        kernel_size = int(round(needed_extra_px))
        # ImageFilter.MaxFilter exige un noyau de taille impaire >= 3
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_size = max(3, min(kernel_size, max(3, max_dim // 12 | 1)))
        pad = kernel_size // 2
        padded_crop = np.pad(crop, pad, mode="constant", constant_values=0)
        pil_crop = Image.fromarray(padded_crop, mode="L").filter(ImageFilter.MaxFilter(kernel_size))
        crop = np.array(pil_crop, dtype=np.uint8)
        # Recalculer la boîte englobante après dilatation
        ys2, xs2 = np.where(crop >= threshold)
        if len(xs2) > 0:
            crop = crop[ys2.min() : ys2.max() + 1, xs2.min() : xs2.max() + 1]
            h, w = crop.shape
            max_dim = max(h, w)

    # 5. Redimensionnement en conservant le ratio d'aspect dans une boîte 20x20
    new_w = max(1, int(round(w * target_inner_size / max_dim)))
    new_h = max(1, int(round(h * target_inner_size / max_dim)))

    pil_resized = Image.fromarray(crop, mode="L").resize(
        (new_w, new_h), resample=Image.Resampling.LANCZOS
    )
    resized = np.array(pil_resized, dtype=np.float32)

    # 6. Normalisation de contraste sur [0, 255]
    max_val = resized.max()
    if max_val > 0:
        resized = (resized / max_val) * 255.0
    resized = np.clip(np.round(resized), 0, 255).astype(np.uint8)

    # 7. Placement initial au centre géométrique d'une image 28x28
    canvas = np.zeros((28, 28), dtype=np.uint8)
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    # 8. Centrage par centre de masse (barycentre)
    nz_y, nz_x = np.where(canvas > 0)
    if len(nz_x) > 0:
        bbox_28 = (int(nz_y.min()), int(nz_y.max()), int(nz_x.min()), int(nz_x.max()))
        canvas = center_by_mass(canvas, bbox_28)

    return canvas


def save_idx_files(images: np.ndarray, labels: np.ndarray, output_dir: Path) -> tuple[Path, Path]:
    """
    Sauvegarde les images et labels au format binaire IDX officiel de MNIST :
    - custom-images-idx3-ubyte (magic = 2051)
    - custom-labels-idx1-ubyte (magic = 2049)
    """
    n_samples, rows, cols = images.shape
    img_path = output_dir / "custom-images-idx3-ubyte"
    lbl_path = output_dir / "custom-labels-idx1-ubyte"

    with open(img_path, "wb") as f:
        f.write(struct.pack(">IIII", 2051, n_samples, rows, cols))
        f.write(images.astype(np.uint8).tobytes())

    with open(lbl_path, "wb") as f:
        f.write(struct.pack(">II", 2049, n_samples))
        f.write(labels.astype(np.uint8).tobytes())

    return img_path, lbl_path


def save_preview_grid(images: np.ndarray, labels: np.ndarray, output_path: Path) -> None:
    """
    Génère une planche d'aperçu (grille 10 lignes x 20 colonnes) en utilisant uniquement PIL
    pour ne pas dépendre de matplotlib.
    """
    cell_size = 28
    pad = 2
    # Organiser par chiffre (0 à 9)
    grid_rows = 10
    counts = [int((labels == d).sum()) for d in range(10)]
    grid_cols = max(counts) if any(counts) else 20

    width = grid_cols * (cell_size + pad) + pad
    height = grid_rows * (cell_size + pad) + pad
    grid_img = np.full((height, width), 40, dtype=np.uint8)  # Bordure gris foncé

    for digit in range(10):
        digit_imgs = images[labels == digit]
        for col_idx, img in enumerate(digit_imgs):
            y0 = pad + digit * (cell_size + pad)
            x0 = pad + col_idx * (cell_size + pad)
            grid_img[y0 : y0 + cell_size, x0 : x0 + cell_size] = img

    Image.fromarray(grid_img, mode="L").save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prétraitement des chiffres manuscrits personnalisés au format MNIST (28x28)."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="data/custom_digits",
        help="Dossier contenant les images brutes (.bmp, .png, .jpg)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/custom_digits_28x28",
        help="Dossier de sortie pour les images 28x28 et les fichiers IDX",
    )
    parser.add_argument(
        "--target-stroke",
        type=float,
        default=2.2,
        help="Épaisseur cible minimale du trait en pixels dans l'image 28x28 (défaut: 2.2)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Recherche de toutes les images dans input_dir
    extensions = ("*.bmp", "*.png", "*.jpg", "*.jpeg")
    files: list[str] = []
    for ext in extensions:
        files.extend(glob.glob(str(input_dir / ext)))
    files = sorted(files)

    if not files:
        raise FileNotFoundError(f"Aucune image trouvée dans {input_dir}")

    processed_images = []
    labels = []

    for filepath in files:
        label = parse_label_from_filename(filepath)
        img_28 = preprocess_single_image(filepath, target_stroke_px=args.target_stroke)

        # Sauvegarde en BMP 8-bit niveaux de gris (idéal pour la lecture en C et Python)
        out_name = Path(filepath).stem + ".bmp"
        out_bmp_path = output_dir / out_name
        Image.fromarray(img_28, mode="L").save(out_bmp_path, format="BMP")

        processed_images.append(img_28)
        labels.append(label)

    images_arr = np.stack(processed_images, axis=0)
    labels_arr = np.array(labels, dtype=np.uint8)

    # Sauvegarde au format binaire IDX de MNIST
    img_idx_path, lbl_idx_path = save_idx_files(images_arr, labels_arr, output_dir)

    # Génération de la planche de vérification visuelle
    preview_path = output_dir / "preview_grid.png"
    save_preview_grid(images_arr, labels_arr, preview_path)

    print(f"Prétraitement terminé avec succès : {len(files)} images traitées.")
    print(f"  - Dossier BMP 28x28 (8-bit) : {output_dir}/")
    print(f"  - Fichier IDX images        : {img_idx_path}")
    print(f"  - Fichier IDX labels        : {lbl_idx_path}")
    print(f"  - Planche d'aperçu visuel   : {preview_path}")
    print(
        f"  - Statistiques des pixels   : min={images_arr.min()}, max={images_arr.max()}, "
        f"moyenne={images_arr.mean():.2f}, écart-type={images_arr.std():.2f}"
    )


if __name__ == "__main__":
    main()
