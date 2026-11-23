"""Runs d'entraînement : dossiers models/<dataset>-<arch>-e<epochs>[-cross-validation]/, sauvegarde des poids,
figures et résultats, run complet et config de batch TOML."""
import itertools
import json
import os
import tomllib
from os.path import join

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from architectures import ARCHS
from config import BATCH_SIZE, DEVICE_NAME, DROPOUT, HIDDEN, LEARNING_RATE, MODELS_DIR, SEED, VAL_RATIO
from data import DATASETS
from figures import plot_confusion, plot_curves, plot_predictions
from training import cross_validate, train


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


def write_txt(model, path):
    """Écrit l'architecture et les poids du modèle dans un fichier texte lisible et facile à lire en C (fscanf).

    Tokens séparés par des espaces, une couche par mot-clé dans l'ordre d'exécution, Dropout omis (inactif à l'inférence) :
      input channels=<canaux> height=<hauteur> width=<largeur>
      conv2d in=<in> out=<out> kernel=<kernel> padding=<padding>   (stride 1) puis weights et bias
      linear in=<in> out=<out>                                     puis weights et bias
      relu | flatten | maxpool2d kernel=<kernel>                   (stride = kernel)
      end
    weights et bias : une ligne 'weights <forme>' ou 'bias <forme>' puis leurs valeurs en ordre C, une ligne par neurone ou filtre (biais : une seule ligne), en %.9g (float32 exact).
    Forme pour conv2d : out=<out> in=<in> kernel_h=<h> kernel_w=<w> puis out=<out> ;
    pour linear : <out> <in> puis <out>.
    """
    def tensor(f, name, t, dims=None):
        t = t.detach().cpu().numpy()
        f.write(name + ' ' + ' '.join(f'{d}={n}' if dims else str(n) for d, n in zip(dims or t.shape, t.shape)) + '\n')
        np.savetxt(f, t.reshape(t.shape[0] if t.ndim > 1 else 1, -1), fmt='%.9g')

    with open(path, 'w') as f:
        f.write('input channels=1 height=28 width=28\n')  # entrée de toutes les architectures (voir architectures.py)
        for layer in model.modules():
            if list(layer.children()) or isinstance(layer, nn.Dropout):
                continue  # conteneurs (leurs couches suivent) et dropout
            if isinstance(layer, nn.Conv2d):
                assert layer.stride == (1, 1) and layer.kernel_size[0] == layer.kernel_size[1], layer
                f.write(f'conv2d in={layer.in_channels} out={layer.out_channels} kernel={layer.kernel_size[0]} padding={layer.padding[0]}\n')
            elif isinstance(layer, nn.Linear):
                f.write(f'linear in={layer.in_features} out={layer.out_features}\n')
            elif isinstance(layer, nn.MaxPool2d):
                assert layer.stride == layer.kernel_size and isinstance(layer.kernel_size, int), layer
                f.write(f'maxpool2d kernel={layer.kernel_size}\n')
            elif isinstance(layer, (nn.ReLU, nn.Flatten)):
                f.write(f'{type(layer).__name__.lower()}\n')
            else:
                raise ValueError(f"Couche non exportable en texte : {layer}")
            if isinstance(layer, nn.Conv2d):
                tensor(f, 'weights', layer.weight, ['out', 'in', 'kernel_h', 'kernel_w'])
                tensor(f, 'bias', layer.bias, ['out'])
            elif isinstance(layer, nn.Linear):
                tensor(f, 'weights', layer.weight)
                tensor(f, 'bias', layer.bias)
        f.write('end\n')


def export(model, out_dir):
    """Écrit les poids dans <out_dir>/weights.pt (state_dict) et weights.txt (architecture et poids pour l'inférence en C)."""
    pt_path, txt_path = output_path(out_dir, 'weights', 'pt'), output_path(out_dir, 'weights', 'txt')
    # Rechargement : model.load_state_dict(torch.load(path))
    torch.save(model.state_dict(), pt_path)
    write_txt(model, txt_path)
    print(f"Poids -> {pt_path}, {txt_path}")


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
