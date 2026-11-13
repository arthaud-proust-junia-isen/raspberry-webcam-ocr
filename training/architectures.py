"""Architectures des modèles : MLP et CNN, sur des images [1, 28, 28] et 10 classes."""
import torch.nn as nn



class MLP(nn.Module):
    def __init__(self, hp):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Flatten(),           # [batch, 1, 28, 28] -> [batch, 784]
            nn.Dropout(p=hp['dropout']),  # désactivé par model.eval()
            nn.Linear(28 * 28, hp['hidden']),
            nn.ReLU(),
            nn.Linear(hp['hidden'], 10),
        )

    def forward(self, x):
        return self.classifier(x)  # logits (un par chiffre), pas des probabilités


class CNN(nn.Module):
    """Extracteur de caractéristiques (convolutions) suivi d'un classifieur (couches denses)."""

    def __init__(self, hp):
        super().__init__()
        c, hidden = hp['channels'], hp['hidden']
        self.features = nn.Sequential(
            nn.Dropout(p=hp['dropout']),                        # désactivé par model.eval()
            nn.Conv2d(1, c, kernel_size=3, padding=1),     # c filtres 3x3, padding=1 garde la taille -> [c, 28, 28]
            nn.ReLU(),
            nn.MaxPool2d(2),                               # divise la taille par 2 -> [c, 14, 14]
            nn.Conv2d(c, 2 * c, kernel_size=3, padding=1), # -> [2c, 14, 14]
            nn.ReLU(),
            nn.MaxPool2d(2),                               # -> [2c, 7, 7]
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                                  # -> [2c * 7 * 7] (1568 pour c=16)
            nn.Linear(2 * c * 7 * 7, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))  # logits (un par chiffre), pas des probabilités


ARCHS = {'mlp': MLP, 'cnn': CNN}
