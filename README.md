# Raspberry webcam OCR

## Nécessaire

- [mise](https://mise.jdx.dev/)

## Démarrage

```sh
mise run setup
```

## Entraînement

Il est possible de lancer un batch d'entraînements avec variation d'hyperparamètres définis dans `training/batch.toml`

```
mise run train:run
```

Il est aussi possible de lancer un entraînement avec des paramètres précis

```
mise run train:run
```