"""Entraînement d'un modèle ('mlp' ou 'cnn') sur un dataset de DATASETS, figures et export dans
models/<dataset>-<arch>-e<epochs>[-cross-validation]/."""
import itertools
import json
import os
import random
import time
import tomllib
from os.path import join, dirname, abspath

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset

from data_custom import load_custom, load_custom_augmented
from data_mnist import load_mnist, load_mnist_augmented

DATASETS = {'mnist': load_mnist, 'mnist-augmented': load_mnist_augmented,
            'custom': load_custom, 'custom-augmented': load_custom_augmented}
MODELS_DIR = join(dirname(dirname(abspath(__file__))), 'models')
SEED = 0
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
VAL_RATIO = 0.2  # part du train gardée pour la validation sans cross-validation
LABELS = {'train loss': 'loss entraînement', 'val loss': 'loss validation',
          'train acc': 'précision entraînement', 'val acc': 'précision validation'}
DROPOUT = 0.2
HIDDEN = 64

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE_NAME = f"cuda ({torch.cuda.get_device_name(device)})" if device.type == 'cuda' else device.type
print(f"Appareil : {DEVICE_NAME}")
criterion = nn.CrossEntropyLoss()  # attend des logits (softmax appliqué en interne)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Flatten(),           # [batch, 1, 28, 28] -> [batch, 784]
            nn.Dropout(p=DROPOUT),  # désactivé par model.eval()
            nn.Linear(28 * 28, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, 10),
        )

    def forward(self, x):
        return self.classifier(x)  # logits (un par chiffre), pas des probabilités


class CNN(nn.Module):
    """Extracteur de caractéristiques (convolutions) suivi d'un classifieur (couches denses)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Dropout(p=DROPOUT),                        # désactivé par model.eval()
            nn.Conv2d(1, 16, kernel_size=3, padding=1),   # 16 filtres 3x3, padding=1 garde la taille -> [16, 28, 28]
            nn.ReLU(),
            nn.MaxPool2d(2),                              # divise la taille par 2 -> [16, 14, 14]
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # -> [32, 14, 14]
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> [32, 7, 7]
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                                 # -> [32 * 7 * 7] = [1568]
            nn.Linear(32 * 7 * 7, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))  # logits (un par chiffre), pas des probabilités


ARCHS = {'mlp': MLP, 'cnn': CNN}


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)


def load_dataset(name):
    """Renvoie les TensorDataset (train, test) : images float [N,1,28,28] dans [0,1], labels long."""
    if name not in DATASETS:
        raise ValueError(f"Dataset inconnu {name!r}, attendu : {list(DATASETS)}")

    def to_dataset(x, y):
        return TensorDataset(torch.from_numpy(x).float().div(255).unsqueeze(1), torch.from_numpy(y).long())

    dataset = DATASETS[name]()
    return to_dataset(*dataset['train']), to_dataset(*dataset['test'])


def new_model(arch):
    # Nouveau modèle + optimiseur pour chaque fold et pour l'entraînement final
    model = ARCHS[arch]().to(device)
    return model, optim.Adam(model.parameters(), lr=LEARNING_RATE)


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


def cross_validate(name, arch, k=5, epochs=5):
    """Cross-validation k-fold sur le train.

    Renvoie {'train loss', 'train acc', 'val loss', 'val acc'} en tableaux [k, epochs], et 'time s' (durée totale en secondes).
    """
    seed_everything()
    train_full, _ = load_dataset(name)
    folds = np.array_split(np.random.default_rng(SEED).permutation(len(train_full)), k)
    curves = {key: np.zeros((k, epochs)) for key in ('train loss', 'train acc', 'val loss', 'val acc')}

    start = time.perf_counter()
    for fold in range(k):
        print(f"--- Fold {fold + 1}/{k}")
        # Le fold courant sert de validation, les autres d'entraînement
        train_idx = np.concatenate([f for i, f in enumerate(folds) if i != fold])
        train_loader = DataLoader(Subset(train_full, train_idx), batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(Subset(train_full, folds[fold]), batch_size=BATCH_SIZE)
        model, optimizer = new_model(arch)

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


def train(name, arch, epochs=5, validation=True):
    """Entraîne, évalue sur le test et renvoie (modèle, dataset de test, métriques).

    validation=True : entraîne sur (1 - VAL_RATIO) du train et valide sur le reste à chaque epoch.
    validation=False : entraîne sur tout le train (quand une cross-validation a déjà estimé la performance).
    métriques : 'test loss', 'test acc', 'test confusion matrix', 'train time s' (durée de la boucle d'entraînement),
    'val loss' et 'val acc' si validation, et 'curves' (une valeur par epoch).
    """
    seed_everything()
    train_full, test_full = load_dataset(name)
    val_loader = None
    if validation:
        perm = np.random.default_rng(SEED).permutation(len(train_full))
        n_val = int(len(train_full) * VAL_RATIO)
        val_loader = DataLoader(Subset(train_full, perm[:n_val]), batch_size=BATCH_SIZE)
        train_full = Subset(train_full, perm[n_val:])
    model, optimizer = new_model(arch)
    train_loader = DataLoader(train_full, batch_size=BATCH_SIZE, shuffle=True)
    curves = {key: [] for key in ['train loss', 'train acc'] + (['val loss', 'val acc'] if validation else [])}
    start = time.perf_counter()
    for epoch in range(epochs):
        values = train_one_epoch(model, optimizer, train_loader) + (evaluate(model, val_loader) if validation else ())
        for key, value in zip(curves, values):
            curves[key].append(value)
        print(f"Epoch {epoch + 1:02d} | " + " | ".join(f"{LABELS[key]}={value:.4f}" for key, value in zip(curves, values)))

    train_time = time.perf_counter() - start

    test_loader = DataLoader(test_full, batch_size=BATCH_SIZE)
    test_loss, test_acc = evaluate(model, test_loader)
    print(f"TEST ({name}, {arch}) | loss={test_loss:.4f} | précision={test_acc:.4f} | entraînement en {train_time:.1f} s sur {device.type}")
    metrics = {'test loss': test_loss, 'test acc': test_acc, 'test confusion matrix': confusion_matrix(model, test_loader),
               'train time s': train_time}
    if validation:
        metrics |= {'val loss': curves['val loss'][-1], 'val acc': curves['val acc'][-1]}
    return model, test_full, metrics | {'curves': curves}


def run_path(dataset, arch, epochs, cv):
    """Dossier du run : models/<dataset>-<arch>-e<epochs>, suffixé de -cross-validation si cv."""
    return join(MODELS_DIR, f'{dataset}-{arch}-e{epochs}' + ('-cross-validation' if cv else ''))


def run_dir(dataset, arch, epochs, cv):
    """Crée et renvoie le dossier du run."""
    path = run_path(dataset, arch, epochs, cv)
    os.makedirs(path, exist_ok=True)
    return path


def run_done(dataset, arch, epochs, cv):
    """Vrai si le run est complet : results.json est écrit en dernier."""
    return os.path.exists(join(run_path(dataset, arch, epochs, cv), 'results.json'))


def load_batch(config_path):
    """Valide une config de batch TOML et renvoie ses combinaisons (dataset, arch, epochs, cv)."""
    def error(message):
        raise SystemExit(f"{config_path} : {message}")

    try:
        with open(config_path, "rb") as f:
            config = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        error(e)

    # Une section [<dataset>.<arch>] par couple, avec des listes non vides de valeurs valides
    checks = {
        "epochs": lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0,
        "cv": lambda v: isinstance(v, bool),
    }
    if not config:
        error(f"aucune section [<dataset>.<arch>] (datasets : {list(DATASETS)}, archs : {list(ARCHS)})")
    combinations = []
    for dataset, archs in config.items():
        if dataset not in DATASETS or not isinstance(archs, dict) or not archs:
            error(f"[{dataset}] n'est pas un dataset valide ou n'a aucune section [{dataset}.<arch>] (datasets : {list(DATASETS)})")
        for arch, params in archs.items():
            section = f"[{dataset}.{arch}]"
            if arch not in ARCHS or not isinstance(params, dict):
                error(f"{section} : architecture inconnue (attendues : {list(ARCHS)})")
            if unknown := set(params) - set(checks):
                error(f"{section} : clés inconnues {sorted(unknown)} (attendues : {list(checks)})")
            for key, check in checks.items():
                values = params.get(key)
                if not isinstance(values, list) or not values or not all(map(check, values)):
                    error(f"{section} : '{key}' doit être une liste non vide de valeurs valides, reçu {values!r}")
            combinations += [(dataset, arch, epochs, cv) for epochs, cv in itertools.product(params["epochs"], params["cv"])]
    return combinations


def output_path(out_dir, name, ext):
    """<out_dir>/<name>.<ext>, name valant 'weights', 'results' ou un nom de figure."""
    return join(out_dir, f'{name}.{ext}')


def export(model, out_dir):
    """Écrit les poids dans <out_dir>/weights.pt (state_dict) et weights.bin (float32 bruts pour l'inférence en C)."""
    pt_path, bin_path = output_path(out_dir, 'weights', 'pt'), output_path(out_dir, 'weights', 'bin')
    # Rechargement : model.load_state_dict(torch.load(path))
    torch.save(model.state_dict(), pt_path)
    # Tenseurs dans l'ordre du state_dict (formes affichées ci-dessous), ligne par ligne, little-endian
    with open(bin_path, 'wb') as f:
        for tensor_name, tensor in model.state_dict().items():
            print(tensor_name, tuple(tensor.shape))
            tensor.cpu().numpy().astype('<f4').tofile(f)
    print(f"Poids -> {pt_path}, {bin_path}")


def save_results(out_dir, dataset, arch, epochs, test_metrics, curves=None):
    """Écrit <out_dir>/results.json : hyperparamètres et résultats (test, validation, cross-validation si fournie)."""
    results = dict(test_metrics)
    if curves is not None:
        final_accs = curves['val acc'][:, -1]
        results |= {'cv val acc mean': final_accs.mean(), 'cv val acc std': final_accs.std(),
                    'cv val acc per fold': final_accs.tolist(), 'cv time s': curves['time s'],
                    'cv curves': {key: values.tolist() for key, values in curves.items() if key != 'time s'}}
    results['device'] = DEVICE_NAME
    content = {
        'hyperparameters': {'dataset': dataset, 'arch': arch, 'epochs': epochs,
                            'cv folds': 0 if curves is None else len(curves['val acc']),
                            'validation split': VAL_RATIO if 'val acc' in test_metrics else 0,
                            'batch size': BATCH_SIZE, 'learning rate': LEARNING_RATE, 'optimizer': 'Adam',
                            'hidden': HIDDEN, 'dropout': DROPOUT, 'seed': SEED},
        'results': results,
    }
    path = output_path(out_dir, 'results', 'json')
    with open(path, 'w') as f:
        json.dump(content, f, indent=2, ensure_ascii=False, default=float)  # default=float : scalaires numpy
    print(f"Résultats -> {path}")


def plot_curves(curves):
    """Courbes loss et précision par epoch. Renvoie {'loss': fig, 'accuracy': fig}.

    curves : sortie de cross_validate (moyenne des folds, zone ombrée = ± écart-type) ou métriques['curves'] de train.
    """
    figures = {}
    for name, title, keys in [('loss', 'Loss', ['train loss', 'val loss']), ('accuracy', 'Précision', ['train acc', 'val acc'])]:
        fig, ax = plt.subplots()
        for key in (key for key in keys if key in curves):
            values = np.atleast_2d(curves[key])  # [folds, epochs]
            mean, std = values.mean(axis=0), values.std(axis=0)
            epochs = np.arange(1, len(mean) + 1)
            ax.plot(epochs, mean, marker='o', label=LABELS[key])
            ax.fill_between(epochs, mean - std, mean + std, alpha=0.2)
        ax.set_xlabel('epoch')
        ax.set_title(title)
        ax.legend()
        figures[name] = fig
    return figures


@torch.no_grad()
def plot_predictions(model, test, n=6):
    """n premières images de test avec vrai label, label prédit et sa probabilité. Renvoie {'predictions': fig}."""
    model.eval()
    fig, axes = plt.subplots(1, n, figsize=(10, 3))
    for i, ax in enumerate(axes):
        x, y_true = test[i]
        probs = torch.softmax(model(x.unsqueeze(0).to(device)), dim=1)[0]  # ajoute la dimension batch : [1,1,28,28]
        y_pred = probs.argmax().item()
        ax.imshow(x.squeeze(), cmap='gray')
        ax.axis('off')
        ax.set_title(f"vrai {int(y_true)} / prédit {y_pred}\n({probs[y_pred]:.2f})", color='black' if y_pred == y_true else 'red')
    return {'predictions': fig}


def plot_confusion(matrix):
    """Matrice de confusion du test (métriques['test confusion matrix']). Renvoie {'confusion': fig}."""
    matrix = np.array(matrix)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap='Blues')
    fig.colorbar(image, ax=ax)
    for (true, pred), count in np.ndenumerate(matrix):
        ax.text(pred, true, count, ha='center', va='center',
                color='white' if count > matrix.max() / 2 else 'black')  # lisible sur les cases foncées
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel('chiffre prédit')
    ax.set_ylabel('vrai chiffre')
    ax.set_title('Matrice de confusion (test)')
    return {'confusion': fig}


def save_figures(figures, out_dir):
    """Enregistre {name: fig} dans <out_dir>/<name>.png."""
    for name, fig in figures.items():
        path = output_path(out_dir, name, 'png')
        fig.savefig(path, bbox_inches='tight')
        print(f"Figure -> {path}")


def save(model, dataset, arch, epochs, test_metrics, figures, curves=None):
    """Enregistre poids, figures ({name: fig}) et results.json dans le dossier du run, et renvoie ce dossier.

    curves : sortie de cross_validate, None sans cross-validation.
    """
    out_dir = run_dir(dataset, arch, epochs, curves is not None)
    export(model, out_dir)
    save_figures(figures, out_dir)
    save_results(out_dir, dataset, arch, epochs, test_metrics, curves)
    return out_dir


def run(dataset, arch, epochs, cv):
    """Entraînement complet : cross-validation si cv, entraînement final, figures et sauvegarde. Renvoie le dossier du run.

    cv=True : cross-validation 5 folds puis entraînement sur tout le train.
    cv=False : entraînement avec validation sur VAL_RATIO du train.
    """
    curves = cross_validate(dataset, arch, epochs=epochs) if cv else None
    model, test, test_metrics = train(dataset, arch, epochs=epochs, validation=not cv)
    figures = (plot_predictions(model, test) | plot_confusion(test_metrics['test confusion matrix'])
               | plot_curves(curves if cv else test_metrics['curves']))
    out_dir = save(model, dataset, arch, epochs, test_metrics, figures, curves)
    for fig in figures.values():
        plt.close(fig)  # libère la mémoire pendant un batch
    return out_dir
