## 1. Introduction

L'objectif de ce travail pratique est de concevoir, entraîner et évaluer un **autoencodeur convolutif** pour l'extraction de caractéristiques à partir d'images naturelles, puis d'exploiter ces caractéristiques dans une tâche de classification supervisée à l'aide d'un **SVM linéaire**.

---

## 2. Montage de l'architecture et entrainement du modèle

### 2.1 Ensemble de données

L'ensemble de données **vache_elephant** contient des images en couleur réparties en deux classes : *vache* et *éléphant*.

| Catégorie | Classe *éléphant* | Classe *vache* | Total |
|-----------|:-:|:-:|:-:|
| **Entrainement (80%)** | 960 images | 960 images | 1 920 images |
| **Validation (20%)** | 240 images | 240 images | 480 images |
| **Test** | 200 images | 200 images | 400 images |
| **Total** | 1 400 images | 1 400 images | **2 800 images** |

Les 2 400 images d'entrainement sont divisées automatiquement en 80% pour l'entrainement effectif et 20% pour la validation à l'aide du paramètre `validation_split=0.2` de `ImageDataGenerator`. Les classes sont parfaitement équilibrées, ce qui évite tout biais de classification.

### 2.2 Traitement de données

Le traitement des données comprend les étapes suivantes :

- **Redimensionnement** : Toutes les images sont redimensionnées à **256×256 pixels**. Cette taille a été déterminée en calculant la moyenne des dimensions originales des images du dataset.

- **Normalisation** : Les valeurs des pixels sont normalisées dans l'intervalle [0, 1] par division par 255 (`rescale=1./255`). Cette normalisation est nécessaire car la couche de sortie du décodeur utilise une activation sigmoid qui produit des valeurs dans cet intervalle.

- **Augmentation de données** : Afin d'améliorer la généralisation du modèle et de compenser la taille relativement modeste du jeu d'entrainement, les transformations suivantes sont appliquées en temps réel pendant l'entrainement :

| Transformation | Paramètre | Justification |
|----------------|-----------|---------------|
| Rotation aléatoire | `rotation_range=20` (±20°) | Simule des orientations variées des animaux |
| Miroir horizontal | `horizontal_flip=True` | Les animaux peuvent être vus des deux côtés |
| Décalage horizontal | `width_shift_range=0.1` (±10%) | Invariance à la position horizontale |
| Décalage vertical | `height_shift_range=0.1` (±10%) | Invariance à la position verticale |
| Zoom aléatoire | `zoom_range=0.1` (±10%) | Simule des distances variées de prise de vue |


### 2.3 Paramètres et Hyperparamètres

| Paramètre | Valeur | Description |
|-----------|--------|-------------|
| **Optimiseur** | Adam (paramètres par défaut) | Learning rate = 0.001, β₁ = 0.9, β₂ = 0.999 |
| **Fonction de perte** | MSE (Mean Squared Error) | Mesure la différence pixel à pixel entre l'image originale et sa reconstruction |
| **Batch size** | 32 | Compromis standard entre la stabilité du gradient et la vitesse de convergence |
| **Nombre d'époques maximal** | 100 | Limite supérieure, l'arrêt précoce intervient avant si nécessaire |
| **Arrêt précoce (EarlyStopping)** | patience = 10 | L'entrainement s'arrête si le `val_loss` ne s'améliore pas pendant 10 époques consécutives. Les poids du meilleur modèle sont restaurés (`restore_best_weights=True`) |
| **Sauvegarde du modèle** | `ModelCheckpoint` | Sauvegarde automatique du modèle ayant le meilleur `val_loss` |

### 2.4 Architecture

L'autoencodeur convolutif est composé d'un **encodeur** et d'un **décodeur** symétriques.

#### Encodeur

L'encodeur est constitué de 3 blocs convolutifs suivis d'une couche de Dropout :

| Couche | Type | Paramètres |
|--------|------|------------|
| 1 | Conv2D | 32 filtres, noyau 3×3, padding='same' |
| 2 | BatchNormalization | — |
| 3 | Activation | ReLU |
| 4 | MaxPooling2D | pool_size=(2,2) |
| 5 | Conv2D | 64 filtres, noyau 3×3, padding='same' |
| 6 | BatchNormalization | — |
| 7 | Activation | ReLU |
| 8 | MaxPooling2D | pool_size=(2,2) |
| 9 | Conv2D | 128 filtres, noyau 3×3, padding='same' |
| 10 | BatchNormalization | — |
| 11 | Activation | ReLU |
| 12 | MaxPooling2D | pool_size=(2,2) |
| 13 | Dropout | taux = 0.25 |

**Dimension de l'embedding** : 32 × 32 × 128 = **131 072**

#### Décodeur

Le décodeur est le miroir de l'encodeur :

| Couche | Type | Paramètres |
|--------|------|------------|
| 1 | Conv2D | 128 filtres, noyau 3×3, padding='same' |
| 2 | BatchNormalization | — |
| 3 | Activation | ReLU |
| 4 | UpSampling2D | size=(2,2) |
| 5 | Conv2D | 64 filtres, noyau 3×3, padding='same' |
| 6 | BatchNormalization | — |
| 7 | Activation | ReLU |
| 8 | UpSampling2D | size=(2,2) |
| 9 | Conv2D | 32 filtres, noyau 3×3, padding='same' |
| 10 | BatchNormalization | — |
| 11 | Activation | ReLU |
| 12 | UpSampling2D | size=(2,2) |
| 13 | Conv2D | 3 filtres, noyau 3×3, padding='same' |
| 14 | Activation | Sigmoid |

**Dropout** : Oui, un Dropout de 25% est appliqué à la sortie de l'encodeur.

**Fonctions d'activation** :
- **ReLU** (Rectified Linear Unit) : utilisée dans toutes les couches internes de l'encodeur et du décodeur. Elle est préférée au sigmoid dans les couches internes car elle évite le problème de gradient qui disparaît (vanishing gradient) et permet un entrainement plus rapide.
- **Sigmoid** : utilisée uniquement à la dernière couche du décodeur pour produire des valeurs entre 0 et 1, correspondant aux pixels normalisés de l'image reconstruite.

### 2.5 Affichage des résultats d'entrainement

| Métrique | Valeur |
|----------|--------|
| **Temps total d'entrainement** | **45.81 minutes**  |
| **Minimum Training Loss (MSE)** | **0.003314** |
| **Minimum Validation Loss (MSE)** | **0.002532** |
| **Meilleure époque** | Époque 56 (sur 66, arrêt précoce à l'époque 66) |

**Courbe de perte (Training vs Validation)** :

![Courbe de perte par époque](loss_curve.png)

### 2.6 Justification du choix de l'architecture

#### Choix de la taille des images (256×256)

La taille de 256×256 pixels a été déterminée de manière empirique en calculant la moyenne des dimensions des 2 800 images du dataset. Les dimensions originales varient de 90×120 à 640×640 pixels, avec une moyenne de 337×245 (soit ~291 pixels).

#### Choix de l'architecture à 3 blocs

L'architecture à 3 blocs convolutifs (32 → 64 → 128 filtres) a été choisie pour sa capacité à extraire progressivement des caractéristiques de plus en plus abstraites. Le premier bloc capture les caractéristiques de bas niveau (bords, textures), le deuxième bloc capture les formes et motifs intermédiaires, et le troisième bloc capture les structures complexes (silhouettes des animaux).

#### BatchNormalization

La BatchNormalization a été ajoutée après chaque couche convolutive pour stabiliser et accélérer l'entrainement en normalisant les activations internes. Cela réduit le problème du *internal covariate shift* et permet d'utiliser des taux d'apprentissage plus élevés sans risque de divergence.

#### Augmentation de données

Les transformations géométriques appliquées augmentent artificiellement la diversité du jeu d'entrainement sans nécessiter d'images supplémentaires. Le fait que le `val_loss` soit inférieur au `training_loss` confirme que la régularisation fonctionne efficacement.

#### Optimiseur Adam

Adam a été choisi pour sa capacité à adapter automatiquement le taux d'apprentissage pour chaque paramètre grâce aux moments adaptatifs. Il combine les avantages de RMSprop et du momentum, ce qui le rend particulièrement efficace pour les architectures convolutives.

#### UpSampling2D vs Conv2DTranspose

Le décodeur utilise `UpSampling2D` plutôt que `Conv2DTranspose` pour la suréchantillonnage. Ce choix évite les artefacts en damier (*checkerboard artifacts*) fréquemment observés avec les convolutions transposées, tout en étant plus simple et plus stable numériquement.

---

## 3. Évaluation du Modèle

### Résultats de l'évaluation

#### Reconstruction des images

![Reconstruction des images originales vs reconstruites](reconstruction_comparison.png)

#### Classification par SVM Linéaire

**SVM sur les images originales (pixels bruts)** :

| Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | **Moyenne** |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 71.25% | 72.50% | 71.25% | 63.75% | 56.25% | **67.00% (±6.20%)** |

**SVM sur l'embedding normalisé** :

| Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | **Moyenne** |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 81.25% | 78.75% | 83.75% | 83.75% | 76.25% | **80.75% (±2.92%)** |

**Amélioration** : +13.75 points de pourcentage.

#### Visualisation t-SNE de l'embedding

Le scatter plot ci-dessous présente la projection t-SNE de l'embedding en 2 dimensions :

![Visualisation t-SNE de l'embedding en 2D](tsne_embedding.png)

### Analyse et discussion des résultats

#### Fidélité de la reconstruction

Le Minimum Validation Loss (MSE = 0.002532) indique que l'erreur quadratique moyenne entre les images originales et reconstruites est très faible. Visuellement, les images reconstruites préservent les caractéristiques principales des animaux : la forme générale du corps, la posture, et les couleurs dominantes. On observe toutefois un léger lissage des détails fins, ce qui est attendu pour un autoencodeur qui doit compresser l'information de 196 608 valeurs (256×256×3) à 131 072 valeurs dans l'embedding.

#### Séparation des classes dans le scatter plot

Le scatter plot t-SNE révèle une séparation partielle mais visible entre les deux classes. Cette séparation partielle est cohérente avec l'accuracy de 80.75% obtenue par le SVM : l'embedding capture des caractéristiques discriminantes (couleur, forme, texture) mais certaines images restent ambiguës, notamment celles où les animaux sont dans des environnements similaires ou dans des poses inhabituelles.

#### Résultats de classification du SVM

La comparaison entre le SVM appliqué sur les pixels bruts (67.00%) et sur l'embedding (80.75%) démontre clairement la valeur ajoutée de l'autoencodeur :

- **Pixels bruts (67.00%)** : Le SVM travaille directement sur les 196 608 valeurs de pixels. Cette représentation est très redondante et bruitée : les variations de fond, d'éclairage et de position dominent l'information utile. La forte variance entre les folds (±6.20%) confirme l'instabilité de cette approche.

- **Embedding (80.75%)** : L'encodeur a appris à extraire des caractéristiques pertinentes et à ignorer les variations non informatives. L'embedding de 131 072 dimensions est plus compact par rapport à la richesse sémantique qu'il encode. La variance plus faible entre les folds (±2.92%) confirme que ces représentations sont plus stables et robustes.

L'amélioration de +13.75 points démontre que l'autoencodeur, bien qu'entraîné de manière non supervisée, a appris des représentations internes qui capturent les différences visuelles entre les vaches et les éléphants.

---

## 4. Conclusion

Ce travail pratique a permis de démontrer l'efficacité d'un autoencodeur convolutif comme extracteur de caractéristiques non supervisé pour une tâche de classification d'images. Le modèle, entraîné uniquement sur la reconstruction d'images, a produit des embeddings significativement plus performants que les pixels bruts pour la classification par SVM linéaire.

### Problèmes rencontrés

- **Temps d'entrainement** : L'utilisation d'images 256×256 a considérablement augmenté le temps d'entrainement (~46 minutes) par rapport à des tailles plus petites. Cela a limité le nombre d'expérimentations possibles pour l'optimisation des hyperparamètres.
- **Taille de l'embedding** : L'embedding de 131 072 dimensions est relativement volumineux, ce qui impacte le temps de calcul du SVM et du t-SNE.

### Pistes d'amélioration

- **Fine-tuning supervisé** : Utiliser l'encodeur pré-entraîné comme extracteur de features et ajouter un classifieur entraîné de bout en bout avec les labels disponibles (transfer learning).
- **Noyaux SVM non linéaires** : Tester un SVM avec noyau RBF au lieu du SVM linéaire pour capturer des relations non linéaires dans l'embedding.
