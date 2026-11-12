"""Analyse des runs d'entraînement : lit models/*/results.json et compare les résultats selon les hyperparamètres."""
import glob
import json
from collections import defaultdict
from os.path import basename, dirname, join

import matplotlib.pyplot as plt

from training import MODELS_DIR


def load_runs():
    """Renvoie la liste des runs : {'run': nom du dossier, 'hyperparameters': {...}, 'results': {...}}."""
    runs = []
    for path in sorted(glob.glob(join(MODELS_DIR, '*', 'results.json'))):
        with open(path) as f:
            runs.append({'run': basename(dirname(path)), **json.load(f)})
    return runs


def print_table(runs):
    """Affiche les hyperparamètres qui varient entre les runs et les résultats, triés par précision de test décroissante."""
    keys = list(dict.fromkeys(key for run in runs for key in run['hyperparameters']))  # ordre d'apparition
    values = {key: {str(run['hyperparameters'].get(key)) for run in runs} for key in keys}
    varying = [key for key in keys if len(values[key]) > 1]
    constants = {key: values[key].pop() for key in keys if len(values[key]) == 1}
    print("Hyperparamètres communs à tous les runs : " + ", ".join(f"{k}={v}" for k, v in constants.items()))

    header = varying + ['test acc', 'test loss', 'val acc', 'temps (s)', 'device']
    rows = []
    for run in sorted(runs, key=lambda r: -r['results']['test acc']):
        res = run['results']
        cv = (f"{res['cv val acc mean']:.4f} ± {res['cv val acc std']:.4f}" if 'cv val acc mean' in res
              else f"{res['val acc']:.4f}" if 'val acc' in res else '-')
        rows.append([str(run['hyperparameters'].get(key, '-')) for key in varying]
                    + [f"{res['test acc']:.4f}", f"{res['test loss']:.4f}", cv,
                       f"{res['train time s']:.1f}" if 'train time s' in res else '-', res.get('device', '-')])
    widths = [max(len(cell) for cell in column) for column in zip(header, *rows)]
    for line in [header, ['-' * w for w in widths], *rows]:
        print("  ".join(cell.ljust(w) for cell, w in zip(line, widths)))


def plot_runs(runs):
    """Précision en fonction des epochs, un graphique par dataset et par arch : test (trait plein) et validation
    de la cross-validation (pointillés). La cross-validation ne change pas le modèle final (graine fixe)."""
    by_dataset = defaultdict(lambda: defaultdict(dict))
    for run in runs:
        hp, res = run['hyperparameters'], run['results']
        by_dataset[hp['dataset']][(hp['arch'], 'test')][hp['epochs']] = res['test acc']
        if 'cv val acc mean' in res:
            by_dataset[hp['dataset']][(hp['arch'], f"validation (cross-validation {hp['cv folds']} folds)")][hp['epochs']] = res['cv val acc mean']
        elif 'val acc' in res:
            by_dataset[hp['dataset']][(hp['arch'], f"validation ({hp['validation split']:.0%} du train)")][hp['epochs']] = res['val acc']

    fig, axes = plt.subplots(1, len(by_dataset), figsize=(6 * len(by_dataset), 4), squeeze=False)
    for ax, (dataset, curves) in zip(axes[0], sorted(by_dataset.items())):
        for (arch, kind), points in sorted(curves.items()):
            epochs, accs = zip(*sorted(points.items()))
            ax.plot(epochs, accs, marker='o', linestyle='-' if kind == 'test' else '--', label=f"{arch} {kind}")
        ax.set_title(f"Dataset {dataset}")
        ax.set_xscale('log')
        ax.set_xlabel('epochs (échelle log)')
        ax.set_ylabel('précision')
        ax.legend()
    return fig
