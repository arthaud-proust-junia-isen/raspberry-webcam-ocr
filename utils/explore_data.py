"""Exploration d'un dataset {nom: (x, y)} (ex. {'train': ..., 'test': ...}) : distribution des classes,
statistiques des pixels, images moyennes. Les graphiques par image portent sur la première partie."""
import numpy as np
import matplotlib.pyplot as plt


def explore(dataset):
    n_classes = int(max(y.max() for _, y in dataset.values())) + 1

    # --- Statistiques ---
    for name, (x, y) in dataset.items():
        xf = x.astype(np.float64)
        print(f"[{name}] {x.shape}, dtype={x.dtype}")
        print(f"[{name}] min={x.min()} max={x.max()} moyenne={xf.mean():.2f} écart-type={xf.std():.2f} "
              f"(normalisé /255 : moyenne={xf.mean() / 255:.4f} écart-type={xf.std() / 255:.4f})")
        print(f"[{name}] pixels nuls : {(x == 0).mean():.1%}")

    # --- Distribution des classes ---
    counts = {name: np.bincount(y, minlength=n_classes) for name, (_, y) in dataset.items()}
    print("\nChiffre | " + " | ".join(f"{name:>14}" for name in dataset))
    for d in range(n_classes):
        print(f"{d:7} | " + " | ".join(f"{c[d]:6} ({c[d] / c.sum():5.1%})" for c in counts.values()))
    for name, c in counts.items():
        print(f"[{name}] effectif moyen par classe={c.mean():.1f} écart-type={c.std():.1f} "
              f"(coefficient de variation={c.std() / c.mean():.1%}, en proportion={c.std() / c.sum():.2%})")

    fig, (ax, ax_table) = plt.subplots(1, 2, figsize=(14, 6), width_ratios=[3, 2])
    width = 0.8 / len(counts)
    for k, (name, c) in enumerate(counts.items()):
        ax.bar(np.arange(n_classes) + (k - (len(counts) - 1) / 2) * width, c / c.sum(), width, label=name)
    ax.set(title='Distribution des classes', xlabel='Chiffre', ylabel='Proportion', xticks=range(n_classes))
    ax.legend()

    columns = [f'{name} {col}' for name in counts for col in ('images', '%')]
    rows = [str(d) for d in range(n_classes)] + ['Moyenne', 'Écart-type', 'Coef. variation']
    cells = [[v for c in counts.values() for v in (f'{c[d]}', f'{c[d] / c.sum():.2%}')] for d in range(n_classes)]
    cells += [[v for c in counts.values() for v in (f'{c.mean():.1f}', f'{1 / n_classes:.2%}')],
              [v for c in counts.values() for v in (f'{c.std():.1f}', f'{c.std() / c.sum():.2%}')],
              [v for c in counts.values() for v in (f'{c.std() / c.mean():.1%}', '')]]
    ax_table.axis('off')
    table = ax_table.table(cellText=cells, rowLabels=rows, colLabels=columns, loc='center')
    table.scale(1, 1.4)
    fig.tight_layout()

    first_name, (x0, y0) = next(iter(dataset.items()))
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ax = axes[0, 0]
    ax.hist(x0.ravel(), bins=256, log=True)
    ax.set(title=f'Histogramme des pixels ({first_name}, échelle log)', xlabel='Intensité')

    ax = axes[0, 1]
    xs = [x.astype(np.float64) for x, _ in dataset.values()]
    rows = ['Images', 'Min', 'Max', 'Moyenne', 'Écart-type', 'Moyenne /255', 'Écart-type /255', 'Pixels nuls']
    cells = [[f'{len(x)}' for x in xs], [f'{x.min():.0f}' for x in xs], [f'{x.max():.0f}' for x in xs],
             [f'{x.mean():.2f}' for x in xs], [f'{x.std():.2f}' for x in xs],
             [f'{x.mean() / 255:.4f}' for x in xs], [f'{x.std() / 255:.4f}' for x in xs],
             [f'{(x == 0).mean():.1%}' for x in xs]]
    ax.axis('off')
    ax.set_title('Statistiques des pixels')
    ax.table(cellText=cells, rowLabels=rows, colLabels=list(dataset), loc='center').scale(1, 1.6)

    ax = axes[1, 0]
    ax.imshow(x0.mean(axis=0), cmap='gray')
    ax.set_title(f'Image moyenne ({first_name})')
    ax = axes[1, 1]
    ax.imshow(x0.std(axis=0), cmap='gray')
    ax.set_title(f'Écart-type par pixel ({first_name})')
    fig.tight_layout()

    # --- Exemples et image moyenne par classe ---
    fig, axes = plt.subplots(6, n_classes, figsize=(12, 8))
    rng = np.random.default_rng(0)
    for d in range(n_classes):
        idx = np.flatnonzero(y0 == d)
        if len(idx) == 0:
            continue
        for row, i in enumerate(rng.choice(idx, min(5, len(idx)), replace=False)):
            axes[row, d].imshow(x0[i], cmap='gray')
        axes[5, d].imshow(x0[idx].mean(axis=0), cmap='magma')
        axes[0, d].set_title(str(d))
    for a in axes.ravel():
        a.axis('off')
    fig.suptitle(f'5 exemples par classe + image moyenne (dernière ligne) — {first_name}')
    fig.tight_layout()

    plt.show()
