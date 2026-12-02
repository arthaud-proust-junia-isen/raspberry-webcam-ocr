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

<details>
    <summary>Format d'export</summary>

L'architecture du format texte est découpée suivant ce format (jaune = text dur, violet = valeur): 
```mermaid
block
    columns 1

    block:input1
        i_t["input"] i_c{{"channels"}} i_h{{"height"}} i_w{{"width"}}
    end

    l_1["layer 1"]
    space
    l_n["layer n"]
    l_1-."layers".-l_n
    
    end1["end"]

    classDef text fill:transparent,stroke: transparent;
    class i_t,l_t,w_t,b_t text
    classDef box fill:#ffffde80,stroke:#aaaa3333;
    class end1 box
```

Architecture d'une couche linéaire :
```mermaid
block
    columns 1

    op{{"operation<br>(flatten|relu)"}}
    
    block:layerw1
        columns 3
        l_t["linear"] l_in{{"in"}} l_out{{"out"}}
        w_t["weights"] w_number{{"number"}} w_length{{"length"}}
        w_0_0{{"w[0][0]"}} space w_0_l{{"w[0][l]"}}
        space:3
        w_n_0{{"w[n][0]"}} space w_n_l{{"w[n][l]"}}
        w_0_0-.-w_0_l
        w_0_0-.-w_n_0
        w_0_0-."weights".->w_n_l
        w_0_l-.-w_n_l
        w_n_0-.-w_n_l
        b_t["bias"] b_number{{"number"}} space
        b_0{{"b[0]"}} space b_n{{"b[n]"}}
        b_0-."bias".->b_n
    end

    classDef text fill:transparent,stroke: transparent;
    class i_t,l_t,w_t,b_t text
    classDef box fill:#ffffde80,stroke:#aaaa3333;
    class end1 box
```

Architecture d'une couche conv2d :
```mermaid
block
    columns 1

    op{{"operation<br>(relu|maxpool2d)"}}

    block:layerconv
        columns 5
        c_t["conv2d"] c_in{{"in"}} c_out{{"out"}} c_kernel{{"kernel"}} c_padding{{"padding"}}
        w_t["weights"] w_out{{"out"}} w_in{{"in"}} w_kh{{"kernel_h"}} w_kw{{"kernel_w"}}
        t["i=0 à out-1, j=0 à in-1, k=0 à kernel_h-1, l=0 à kernel_w-1"]:5
        w_0_a{{"w[0][0][0][0]"}} w_0_b{{"w[0][0][0][l]"}} w_0_c{{"w[0][0][k][l]"}} w_0_d{{"w[0][j][k][l]"}} space
        space:5
        w_i_a{{"w[i][0][0][0]"}} w_i_b{{"w[i][0][0][l]"}} w_i_c{{"w[i][0][k][l]"}} w_i_d{{"w[i][j][k][l]"}} space
        w_0_a-.-w_0_b
        w_0_b-.-w_0_c
        w_0_c-.-w_0_d
        w_i_a-.-w_i_b
        w_i_b-.-w_i_c
        w_i_c-.-w_i_d
        w_0_a-.-w_i_a
        w_0_d-.-w_i_d
        w_0_a-."weights".->w_i_d
        b_t["bias"] b_out{{"out"}} space:3
        b_0{{"b[0]"}} space:2 b_i{{"b[i]"}} space
        b_0-."bias".->b_i
    end

    classDef text fill:transparent,stroke: transparent;
    class c_t,w_t,b_t,t text
```

Formalisme pur :
```code
input channels=<channels> height=<height> width=<width>
[...]
flatten|relu|maxpool2d kernel=<kernel>
[...]
linear in=<in> out=<out>
weights <out> <in>
<W_0_0> <W_0_1> ... <W_0_in-1>
...weights
<W_out-1_0> <W_out-1_1> ... <W_out-1_in-1>
bias <out>
<B_0> <B_1> ... <B_out-1>
[...]
conv2d in=<in> out=<out> kernel=<kernel> padding=<padding>
weights out=<out> in=<in> kernel_h=<kernel> kernel_w=<kernel>
<W_0_0_0_0> <W_0_0_0_1> ... <W_0_0_kernel-1_kernel-1> <W_0_1_0_0> ... <W_0_in-1_kernel-1_kernel-1>
...weights
<W_out-1_0_0_0> ... <W_out-1_in-1_kernel-1_kernel-1>
bias out=<out>
<B_0> <B_1> ... <B_out-1>
[...]
end
```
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


