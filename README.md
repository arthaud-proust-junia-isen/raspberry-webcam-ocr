# Raspberry webcam OCR

## Description

Entraîner des MLP et CNN à reconnaître des chiffres, en se basant sur le dataset MNIST et un dataset personnel. Comparer les résultats obtenus. Puis implémenter le modèle en C et l'éxécuter sur une Raspberry PI 5 avec caméra.

<details>
<summary>Schéma général</summary>

```mermaid
flowchart TD
    subgraph datasets[Datasets]
    augmenter[/Augmenteur par scale, rotate, skew/]
        mnist[(MNIST)]-->augmenter-->mnist_aug[(MNIST Augmented)]
        custom[(Custom)]-->augmenter-->custom_aug[(Custom Augmented)]
    end

    datasets-.-dataset
    
    subgraph training[Entraînements]
        train@{ shape: processes, label: "Entraînements" }
        hyperp@{ shape: docs, label: "Batchs d'hyperparamètres" }-->train
        dataset@{ shape: docs, label: "Datasets" }-->train
        train-->models@{ shape: docs, label: "Modèles" }
        models-->compare[Comparateur]-->best_model@{ shape: doc, label: "Meilleur modèle" }
    end

    best_model-.-model
    subgraph rpi[Raspberry PI]
        
        camera@{ shape: doc, label: "Flux caméra 720p@60fps" }-->adapter[Adaptation au format 28x 8bits]

        subgraph Docker
            model@{ shape: doc, label: "Modèle" }-->inference[Inférence en C]

            adapter-->inference-->output@{ shape: doc, label: "Chiffre déduit" }
        end
    end
```

</details>

<details>
<summary>Achitecture MLP</summary>
<img src="docs/mlp.png">

</details>

<details>
<summary>Architecture CNN</summary>
<img src="docs/cnn.png">

</details>

## Outils nécessaires

- [mise](https://mise.jdx.dev/)

## Démarrage

```sh
mise run setup
```

## Connexion à la RaspberryPI

Stocker la clé privée dans ~/.ssh/marchoust, puis ajouter la configuration suivante :

```config
Host marchoust
  Hostname 10.40.150.23
  User marchoust
  AddKeysToAgent yes
  IdentityFile ~/.ssh/marchoust
  IdentitiesOnly yes
```

Enfin, se connecter au réseau JUNIA_LAB ou JUNIA_STAFF, puis :

```bash
ssh marchoust
```

Si l'IP a changé, retrouvez-la via l'adresse mac :
```sh
mise run find_ip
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
mise run train:batch -h
```

Enfin, il est possible d'analyser la précision des modèles 

```sh
mise run train:analyze
```

<img src="models/analysis.png">

<img src="models/augmentation.png">

Et de récupérer le meilleur modèle de chaque architecture : 

<details>
<summary>Meilleur MLP</summary>

<img src="models/_best_mlp/loss.png">

<img src="models/_best_mlp/accuracy.png">

<img src="models/_best_mlp/predictions.png">

<img src="models/_best_mlp/confusion.png">
</details>

<details>
<summary>Meilleur CNN</summary>

<img src="models/_best_cnn/loss.png">

<img src="models/_best_cnn/accuracy.png">

<img src="models/_best_cnn/predictions.png">

<img src="models/_best_cnn/confusion.png">
</details>


