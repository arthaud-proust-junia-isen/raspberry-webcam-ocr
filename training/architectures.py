"""Architectures des modèles : MLP et CNN, sur des images [1, 28, 28] et 10 classes."""
import torch.nn as nn

from config import DROPOUT, HIDDEN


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
