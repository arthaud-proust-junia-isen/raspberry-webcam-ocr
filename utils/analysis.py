"""Analyse des runs d'entraînement : lit models/*/results.json et compare les résultats selon les hyperparamètres."""
import glob
import json
import statistics
import time
from collections import defaultdict
from os.path import basename, dirname, join

import matplotlib.pyplot as plt
import torch
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, ScalarFormatter

from architectures import ARCHS
from config import MODELS_DIR

BEST_RUN = '_best'  # préfixe des dossiers models/_best_<arch> où `mise run train:analyze` copie le meilleur run de chaque arch


def load_runs():
    """Renvoie la liste des runs : {'run': nom du dossier, 'hyperparameters': {...}, 'results': {...}}."""
    runs = []
    for path in sorted(glob.glob(join(MODELS_DIR, '*', 'results.json'))):
        if basename(dirname(path)).startswith(BEST_RUN):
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


def model_name(run):
    """Nom du modèle d'un run : arch, avec ou sans cross-validation (deux modèles différents, cf. plot_runs)."""
    arch = run['hyperparameters']['arch'].upper()
    return f"{arch} Cross Validation" if 'cv val acc mean' in run['results'] else arch


def plot_runs(runs):
    """Précision en fonction des epochs, un graphique par dataset, légende commune. Une couleur par modèle (arch, avec
    ou sans cross-validation) : test en trait plein, validation en pointillés. Avec cross-validation le modèle final
    est entraîné sur tout le train, sinon sur une partie : ce sont deux modèles différents."""
    by_dataset = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))  # dataset -> modèle -> kind -> epochs -> acc
    for run in runs:
        hp, res = run['hyperparameters'], run['results']
        model = by_dataset[hp['dataset']][model_name(run)]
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


def plot_augmentation(runs):
    """Boîte à moustaches de la précision de test de tous les runs (toutes epochs confondues), par dataset et par
    modèle (arch, avec ou sans cross-validation), données brutes et augmentées côte à côte."""
    suffix = '-augmented'
    bases = sorted({run['hyperparameters']['dataset'].removesuffix(suffix) for run in runs})
    names = sorted({model_name(run) for run in runs})
    groups = [(base, name) for base in bases for name in names]
    variants = {'brut': '', 'augmenté': suffix}
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    width = 0.8 / len(variants)
    fig, ax = plt.subplots(figsize=(12, 4))
    for i, end in enumerate(variants.values()):
        accs = [[r['results']['test acc'] for r in runs
                 if model_name(r) == name and r['hyperparameters']['dataset'] == base + end]
                for base, name in groups]
        positions = [g + (i - (len(variants) - 1) / 2) * width for g in range(len(groups))]
        ax.boxplot(accs, positions=positions, widths=width * 0.9, patch_artist=True,
                   boxprops={'facecolor': colors[i], 'alpha': 0.6}, medianprops={'color': 'black'})
    ax.set_xticks(range(len(groups)), [f"{base}\n{name.replace(' Cross Validation', ' Cross-Val')}" for base, name in groups])
    for g in range(len(names), len(groups), len(names)):
        ax.axvline(g - 0.5, color='grey', linewidth=0.5)  # sépare les datasets
    ax.set_ylabel('précision de test (échelle logit)')
    ax.set_yscale('logit')  # étire les valeurs proches de 1 : un écart de taux d'erreur de 1 % à 2 % reste visible
    ticks = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=colors[i], alpha=0.6) for i in range(len(variants))], list(variants))
    fig.tight_layout()
    return fig


def compare(runs):
    """Précision de test moyenne et médiane (toutes epochs confondues), avec gagnant et gain : custom contre mnist,
    puis pour chaque dataset selon chaque facteur, les autres mélangés. Découpé par dataset car leurs niveaux de
    précision sont très différents : mélangés, ils fausseraient la comparaison des autres facteurs."""
    def stats(key, runs):
        accs = defaultdict(list)
        for run in runs:
            accs[key(run)].append(run['results']['test acc'])
        result = {value: {'mean': statistics.mean(a), 'median': statistics.median(a), 'runs': len(a)}
                  for value, a in sorted(accs.items())}
        # Gagnant et gain (écart de précision avec le second) par statistique : moyenne et médiane peuvent diverger
        ranked = {stat: sorted(result, key=lambda v: -result[v][stat]) for stat in ('mean', 'median')}
        result['winner'] = {stat: {'value': values[0],
                                   'gain': result[values[0]][stat] - result[values[1]][stat] if len(values) > 1 else 0}
                            for stat, values in ranked.items()}
        return result

    factors = {
        'arch': lambda r: r['hyperparameters']['arch'],
        'cross validation': lambda r: 'yes' if 'cv val acc mean' in r['results'] else 'no',
        'data': lambda r: 'augmented' if r['hyperparameters']['dataset'].endswith('-augmented') else 'raw',
    }
    dataset = lambda r: r['hyperparameters']['dataset'].removesuffix('-augmented')
    comparison = {'dataset': stats(dataset, runs)}
    for name in sorted({dataset(r) for r in runs}):
        subset = [r for r in runs if dataset(r) == name]
        comparison[name] = {factor: stats(key, subset) for factor, key in factors.items()}
    return comparison


@torch.no_grad()
def measure(arch, repeats=200):
    """Renvoie (temps de réponse médian en ms pour une image sur CPU, mémoire des poids en ko en float32).
    L'architecture est fixe pour un arch donné : inutile de charger les poids entraînés pour mesurer."""
    model = ARCHS[arch]().eval()
    x = torch.zeros(1, 1, 28, 28)
    model(x)  # échauffement
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(x)
        times.append(time.perf_counter() - start)
    memory = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024
    return sorted(times)[repeats // 2] * 1000, memory


def plot_performance(performance):
    """Un cercle par arch (performance : sortie de `train:analyze`, arch -> {'run', 'test acc', 'response time ms',
    'memory kb'}) : précision de test en fonction du temps de réponse, diamètre proportionnel à la mémoire."""
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for color, (arch, perf) in zip(colors, sorted(performance.items())):
        ax.scatter(perf['response time ms'], perf['test acc'], s=perf['memory kb'] ** 2 / 50,  # s est une aire
                   color=color, alpha=0.5, edgecolors='black')
        ax.annotate(f"{arch.upper()}\n{perf['memory kb']:.0f} ko", (perf['response time ms'], perf['test acc']),
                    ha='center', va='center', fontsize=8)
    ax.set_xlabel('temps de réponse (ms, 1 image sur CPU)')
    ax.set_ylabel('précision de test')
    ax.margins(0.4)  # place pour les cercles
    fig.tight_layout()
    return fig
