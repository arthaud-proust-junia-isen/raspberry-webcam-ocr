"""Runs d'entraînement : dossiers models/<dataset>-<arch>-e<epochs>[-cross-validation]/, sauvegarde des poids,
figures et résultats, run complet et config de batch TOML."""
import itertools
import json
import os
import tomllib
from os.path import join

import matplotlib.pyplot as plt
import torch

from architectures import ARCHS
from config import DEVICE_NAME, HYPERPARAMS, MODELS_DIR, SEED, VAL_RATIO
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


def save_results(out_dir, dataset, arch, epochs, test_metrics, curves=None, hp=HYPERPARAMS):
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
                            'optimizer': 'Adam', 'seed': SEED,
                            **{key: value for key, value in hp.items() if key != 'channels' or arch == 'cnn'}},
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


def save(model, dataset, arch, epochs, test_metrics, figures, curves=None, hp=HYPERPARAMS, out_dir=None):
    """Enregistre poids, figures ({name: fig}) et results.json dans out_dir (défaut : dossier du run), et renvoie ce dossier.

    curves : sortie de cross_validate, None sans cross-validation.
    """
    out_dir = out_dir or run_dir(dataset, arch, epochs, curves is not None)
    os.makedirs(out_dir, exist_ok=True)
    export(model, out_dir)
    save_figures(figures, out_dir)
    save_results(out_dir, dataset, arch, epochs, test_metrics, curves, hp)
    return out_dir


def run(dataset, arch, epochs, cv, hp=HYPERPARAMS, out_dir=None):
    """Entraînement complet : cross-validation si cv, entraînement final, figures et sauvegarde. Renvoie le dossier du run.
    out_dir : dossier de sortie, défaut models/<dataset>-<arch>-e<epochs>[-cross-validation].

    cv=True : cross-validation 5 folds puis entraînement sur tout le train.
    cv=False : entraînement avec validation sur VAL_RATIO du train.
    """
    curves = cross_validate(dataset, arch, epochs=epochs, hp=hp) if cv else None
    model, test, test_metrics = train(dataset, arch, epochs=epochs, validation=not cv, hp=hp)
    figures = (plot_predictions(model, test) | plot_confusion(test_metrics['test confusion matrix'])
               | plot_curves(curves if cv else test_metrics['curves']))
    out_dir = save(model, dataset, arch, epochs, test_metrics, figures, curves, hp, out_dir)
    for fig in figures.values():
        plt.close(fig)  # libère la mémoire pendant un batch
    return out_dir
