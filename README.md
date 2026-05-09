# Autoencodeur Convolutif avec SVM

Classification d'images de vaches et d'éléphants à l'aide d'un autoencodeur convolutif pour l'extraction de caractéristiques, couplé à un SVM linéaire pour la classification.

## Architecture

L'autoencodeur compresse des images RGB de 256×256 en un embedding de 32×32×128, puis les reconstruit. L'encodeur sert ensuite d'extracteur de caractéristiques pour un classifieur SVM.

```
Entrée (256×256×3)
  └─ Encodeur : 3 blocs Conv2D → BatchNorm → ReLU → MaxPool + Dropout(0.25)
       └─ Embedding (32×32×128)
            └─ Décodeur : 3 blocs Conv2D → BatchNorm → ReLU → UpSampling + Sigmoid
                 └─ Sortie reconstruite (256×256×3)
```

## Données

| Catégorie | Éléphant | Vache | Total |
|-----------|:---:|:---:|:---:|
| Entrainement (80%) | 960 | 960 | 1 920 |
| Validation (20%) | 240 | 240 | 480 |
| Test | 200 | 200 | 400 |

## Résultats

| Métrique | Valeur |
|----------|--------|
| Min Validation Loss (MSE) | 0.002532 |
| SVM sur pixels bruts | 67.00% |
| SVM sur embedding | **80.75%** |
| Amélioration | +13.75 pts |

## Structure du projet

```
├── 1_Modele_TP3.py           # Entrainement de l'autoencodeur
├── 2_Evaluation_TP3.py       # Évaluation, SVM et t-SNE
├── rapport.md                # Rapport détaillé
├── requirements.txt          # Dépendances Python
└── vache_elephant/           # Dataset (non inclus dans le dépôt)
    ├── entrainement/
    │   ├── elephant/
    │   └── vache/
    └── test/
        ├── elephant/
        └── vache/
```

## Installation et exécution

```bash
# Installer les dépendances
pip install -r requirements.txt

# 1. Entraîner l'autoencodeur
python 1_Modele_TP3.py

# 2. Évaluer le modèle
python 2_Evaluation_TP3.py
```

> **Note** : Le dataset `vache_elephant/` doit être présent dans le répertoire racine. Un GPU est recommandé pour l'entrainement (~46 min sur GPU).

## Technologies

- Python 3
- TensorFlow / Keras
- scikit-learn (LinearSVC, t-SNE, StandardScaler)
- Matplotlib
