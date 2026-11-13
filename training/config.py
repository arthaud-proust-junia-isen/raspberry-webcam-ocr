"""Hyperparamètres, dossier des runs et appareil (CPU ou CUDA) utilisés pour l'entraînement."""
from os.path import abspath, dirname, join

import torch

MODELS_DIR = join(dirname(dirname(abspath(__file__))), 'models')
SEED = 0
VAL_RATIO = 0.2  # part du train gardée pour la validation sans cross-validation
# Hyperparamètres par défaut (train:run, train:batch), que train:optimize fait varier ; channels ne sert qu'au CNN
HYPERPARAMS = {'batch size': 64, 'learning rate': 1e-3, 'hidden': 64, 'dropout': 0.2, 'channels': 16}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE_NAME = f"cuda ({torch.cuda.get_device_name(device)})" if device.type == 'cuda' else device.type
print(f"Appareil : {DEVICE_NAME}")
