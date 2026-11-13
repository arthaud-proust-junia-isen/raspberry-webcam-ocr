"""Analyse des runs d'entraînement : lit models/*/results.json et compare les résultats selon les hyperparamètres."""
import glob
import json
from collections import defaultdict
from os.path import basename, dirname, join

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, ScalarFormatter

from config import MODELS_DIR

BEST_RUN = '_best'  # dossier de models/ où `mise run train:analyze` copie le meilleur run


def load_runs():
    """Renvoie la liste des runs : {'run': nom du dossier, 'hyperparameters': {...}, 'results': {...}}."""
    runs = []
    for path in sorted(glob.glob(join(MODELS_DIR, '*', 'results.json'))):
        if basename(dirname(path)) == BEST_RUN:
            continue  # copie d'un run déjà listé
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
    """Précision en fonction des epochs, un graphique par dataset, légende commune. Une couleur par modèle (arch, avec
    ou sans cross-validation) : test en trait plein, validation en pointillés. Avec cross-validation le modèle final
    est entraîné sur tout le train, sinon sur une partie : ce sont deux modèles différents."""
    by_dataset = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))  # dataset -> modèle -> kind -> epochs -> acc
    for run in runs:
        hp, res = run['hyperparameters'], run['results']
        arch = hp['arch'].upper()
        name = f"{arch} Cross Validation" if 'cv val acc mean' in res else arch
        # Un run optuna forme sa propre courbe au lieu d'écraser le point de la grille aux mêmes epochs
        model = by_dataset[hp['dataset']][name + (' Optuna' if run['run'].startswith('optuna-') else '')]
        model['test'][hp['epochs']] = res['test acc']
        if 'cv val acc mean' in res or 'val acc' in res:
            model['validation'][hp['epochs']] = res.get('cv val acc mean', res.get('val acc'))

    cols = min(2, len(by_dataset))
    rows = -(-len(by_dataset) // cols)  # division arrondie au supérieur
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows), squeeze=False)
    for ax in axes.flat[len(by_dataset):]:
        ax.set_visible(False)
    # Même couleur pour un modèle sur tous les graphiques, pour partager la légende
    names = sorted({name for models in by_dataset.values() for name in models})
    colors = dict(zip(names, plt.rcParams['axes.prop_cycle'].by_key()['color']))
    styles = {'test': '-', 'validation': '--'}
    for ax, (dataset, models) in zip(axes.flat, sorted(by_dataset.items())):
        for name, kinds in models.items():
            for kind, points in kinds.items():
                epochs, accs = zip(*sorted(points.items()))
                ax.plot(epochs, accs, marker='o', color=colors[name], linestyle=styles[kind])
        ax.set_title(f"Dataset {dataset}")
        ax.set_xscale('log')
        # Graduations sur les epochs entraînées plutôt que les puissances de 10, pour identifier chaque run
        ax.set_xticks(sorted({e for kinds in models.values() for points in kinds.values() for e in points}))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel('epochs (échelle log)')
        ax.set_ylabel('précision')
    handles = ([Line2D([], [], color=colors[name], marker='o') for name in names]
               + [Line2D([], [], color='black', linestyle=style) for style in styles.values()])
    fig.legend(handles, names + list(styles), loc='upper center', bbox_to_anchor=(0.5, 0), ncol=len(handles))
    fig.tight_layout()  # légende sous la figure : à sauvegarder avec bbox_inches='tight' pour l'inclure
    return fig
