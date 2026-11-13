# Raspberry webcam OCR

## Nécessaire

- [mise](https://mise.jdx.dev/)

## Démarrage

```sh
mise run setup
```

## Entraînement

Il est possible de lancer un batch d'entraînements avec variation d'hyperparamètres définis dans `training/batch.toml`

```sh
mise run train:run -h
```

En cas de modification des paramètres d'entraînement, il est possible de voir les entraînements manquants 

```sh
mise run train:status
```

Il est aussi possible de lancer un entraînement avec des paramètres précis sur le dataset voulu

```sh
mise run train:run -h
```

Ou de laisser Optuna chercher les meilleurs hyperparamètres (archi, taille de batch, learning rate, taille du réseau, dropout, epochs) sur mnist-augmented, et suivre la recherche dans un navigateur

```sh
mise run train:optimize -h
mise run train:dashboard -h
```

Enfin, il est possible d'analyser la précision des modèles 

```sh
mise run train:analyze
```

Et d'évaluer un modèle sur le test d'un autre dataset, par exemple un modèle MNIST sur les chiffres de la webcam

```sh
mise run train:evaluate -h
```

<img src="models/analysis.png">

Et de récupérer le meilleur modèle : 

<img src="models/_best/loss.png">

<img src="models/_best/accuracy.png">

<img src="models/_best/predictions.png">

<img src="models/_best/confusion.png">