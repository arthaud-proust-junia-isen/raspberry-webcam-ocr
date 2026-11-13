"""Figures d'un run d'entraînement : courbes par epoch, prédictions sur le test et matrice de confusion."""
import matplotlib.pyplot as plt
import numpy as np
import torch

LABELS = {'train loss': 'loss entraînement', 'val loss': 'loss validation',
          'train acc': 'précision entraînement', 'val acc': 'précision validation'}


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
        probs = torch.softmax(model(x.unsqueeze(0).to(next(model.parameters()).device)), dim=1)[0]  # ajoute la dimension batch : [1,1,28,28]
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
