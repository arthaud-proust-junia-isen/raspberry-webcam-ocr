"""Entraînement et évaluation d'un modèle ('mlp' ou 'cnn') sur un dataset de DATASETS, avec ou sans cross-validation."""
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from architectures import ARCHS
from config import HYPERPARAMS, SEED, VAL_RATIO, device
from data import load_dataset, original_index
from figures import LABELS

criterion = nn.CrossEntropyLoss()  # attend des logits (softmax appliqué en interne)


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)


def new_model(arch, hp):
    # Nouveau modèle + optimiseur pour chaque fold et pour l'entraînement final
    model = ARCHS[arch](hp).to(device)
    return model, optim.Adam(model.parameters(), lr=hp['learning rate'])


@torch.no_grad() # moins de mémoire, plus rapide : pas besoin des gradients pour évaluer
def evaluate(model, loader):
    """Renvoie (loss, précision) moyennes sur le loader."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def confusion_matrix(model, loader):
    """Matrice 10x10 (liste de listes) : ligne = vrai chiffre, colonne = chiffre prédit."""
    model.eval()
    matrix = torch.zeros(10, 10, dtype=torch.long)
    for x, y in loader:
        preds = model(x.to(device)).argmax(dim=1).cpu()
        matrix += torch.bincount(y * 10 + preds, minlength=100).reshape(10, 10)
    return matrix.tolist()


def train_one_epoch(model, optimizer, loader):
    """Entraîne une epoch et renvoie (loss, précision) moyennes, mesurées pendant l'apprentissage (dropout actif)."""
    model.train()
    total_loss, correct = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def split_by_original(name, n):
    """Mélange les indices 0..n-1 par image d'origine, pour qu'une image et ses copies augmentées tombent du même côté
    d'un découpage (sinon la validation contient des quasi-doublons du train et surestime la précision).

    Renvoie (indices mélangés, rang de leur image d'origine, nombre d'images d'origine). Les rangs sont croissants :
    couper sur un rang coupe entre deux images d'origine. Sans augmentation, on retrouve permutation(n).
    """
    groups = original_index(name, n)
    n_groups = groups.max() + 1
    rank = np.empty(n_groups, dtype=int)
    rank[np.random.default_rng(SEED).permutation(n_groups)] = np.arange(n_groups)
    order = np.argsort(rank[groups], kind='stable')
    return order, rank[groups[order]], n_groups


def cross_validate(name, arch, k=5, epochs=5, hp=HYPERPARAMS):
    """Cross-validation k-fold sur le train.

    Renvoie {'train loss', 'train acc', 'val loss', 'val acc'} en tableaux [k, epochs], et 'time s' (durée totale en secondes).
    """
    seed_everything()
    train_full, _ = load_dataset(name)
    order, ranks, n_groups = split_by_original(name, len(train_full))
    folds = [order[np.isin(ranks, part)] for part in np.array_split(np.arange(n_groups), k)]
    curves = {key: np.zeros((k, epochs)) for key in ('train loss', 'train acc', 'val loss', 'val acc')}

    start = time.perf_counter()
    for fold in range(k):
        print(f"--- Fold {fold + 1}/{k}")
        # Le fold courant sert de validation, les autres d'entraînement
        train_idx = np.concatenate([f for i, f in enumerate(folds) if i != fold])
        train_loader = DataLoader(Subset(train_full, train_idx), batch_size=hp['batch size'], shuffle=True)
        val_loader = DataLoader(Subset(train_full, folds[fold]), batch_size=hp['batch size'])
        model, optimizer = new_model(arch, hp)

        for epoch in range(epochs):
            curves['train loss'][fold, epoch], curves['train acc'][fold, epoch] = train_one_epoch(model, optimizer, train_loader)
            curves['val loss'][fold, epoch], curves['val acc'][fold, epoch] = evaluate(model, val_loader)
            print(f"Epoch {epoch + 1:02d} | loss train={curves['train loss'][fold, epoch]:.4f} "
                  f"| loss val={curves['val loss'][fold, epoch]:.4f} | précision val={curves['val acc'][fold, epoch]:.4f}")

    curves['time s'] = time.perf_counter() - start
    final_accs = curves['val acc'][:, -1]
    print(f"\nPrécision val par fold : {np.round(final_accs, 4)}")
    print(f"Précision val (cross-validation) : {final_accs.mean():.4f} ± {final_accs.std():.4f} ({curves['time s']:.1f} s)")
    return curves


def train(name, arch, epochs=5, validation=True, hp=HYPERPARAMS, on_epoch=None):
    """Entraîne, évalue sur le test et renvoie (modèle, dataset de test, métriques).

    validation=True : entraîne sur (1 - VAL_RATIO) du train et valide sur le reste à chaque epoch.
    validation=False : entraîne sur tout le train (quand une cross-validation a déjà estimé la performance).
    métriques : 'test loss', 'test acc', 'test confusion matrix', 'train time s' (durée de la boucle d'entraînement),
    'val loss' et 'val acc' si validation, et 'curves' (une valeur par epoch).
    on_epoch(epoch, curves) : appelé après chaque epoch (train:optimize s'en sert pour arrêter les essais peu prometteurs).
    """
    seed_everything()
    train_full, test_full = load_dataset(name)
    val_loader = None
    if validation:
        order, ranks, n_groups = split_by_original(name, len(train_full))
        is_val = ranks < int(n_groups * VAL_RATIO)
        val_loader = DataLoader(Subset(train_full, order[is_val]), batch_size=hp['batch size'])
        train_full = Subset(train_full, order[~is_val])
    model, optimizer = new_model(arch, hp)
    train_loader = DataLoader(train_full, batch_size=hp['batch size'], shuffle=True)
    curves = {key: [] for key in ['train loss', 'train acc'] + (['val loss', 'val acc'] if validation else [])}
    start = time.perf_counter()
    for epoch in range(epochs):
        values = train_one_epoch(model, optimizer, train_loader) + (evaluate(model, val_loader) if validation else ())
        for key, value in zip(curves, values):
            curves[key].append(value)
        print(f"Epoch {epoch + 1:02d} | " + " | ".join(f"{LABELS[key]}={value:.4f}" for key, value in zip(curves, values)))
        if on_epoch:
            on_epoch(epoch, curves)

    train_time = time.perf_counter() - start

    test_loader = DataLoader(test_full, batch_size=hp['batch size'])
    test_loss, test_acc = evaluate(model, test_loader)
    print(f"TEST ({name}, {arch}) | loss={test_loss:.4f} | précision={test_acc:.4f} | entraînement en {train_time:.1f} s sur {device.type}")
    metrics = {'test loss': test_loss, 'test acc': test_acc, 'test confusion matrix': confusion_matrix(model, test_loader),
               'train time s': train_time}
    if validation:
        metrics |= {'val loss': curves['val loss'][-1], 'val acc': curves['val acc'][-1]}
    return model, test_full, metrics | {'curves': curves}
