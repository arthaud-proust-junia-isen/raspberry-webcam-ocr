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

Il est aussi possible de lancer un entraînement avec des paramètres précis sur le dataset voulu

```sh
mise run train:run -h
```