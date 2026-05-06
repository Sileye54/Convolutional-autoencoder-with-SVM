# **************************************************************************
# INF7370 Apprentissage automatique 
# Travail pratique 3
# ===========================================================================

#===========================================================================
# Dans ce script, on évalue l'autoencodeur entrainé dans 1_Modele.py sur les données tests.
# On charge le modèle en mémoire puis on charge les images tests en mémoire
# 1) On évalue la qualité des images reconstruites par l'autoencodeur
# 2) On évalue avec une tache de classification la qualité de l'embedding
# 3) On visualise l'embedding en 2 dimensions avec un scatter plot


# ==========================================
# ======CHARGEMENT DES LIBRAIRIES===========
# ==========================================

# La libraire responsable du chargement des données dans la mémoire
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Affichage des graphes et des images
import matplotlib.pyplot as plt

# La librairie numpy
import numpy as np

# Configuration du GPU
import tensorflow as tf

# Utlilisé pour charger le modèle
from keras.models import load_model
from keras import Model

# Utilisé pour normaliser l'embedding
from sklearn.preprocessing import StandardScaler

# SVM pour la classification
from sklearn.svm import LinearSVC

# Cross-validation pour l'évaluation
from sklearn.model_selection import cross_val_score

# t-SNE pour la réduction de dimensionnalité
from sklearn.manifold import TSNE

# Flatten pour aplatir l'embedding
from keras.layers import Flatten

from keras import backend as K

# ==========================================
# ===============GPU SETUP==================
# ==========================================

# Configuration des GPUs et CPUs
config = tf.compat.v1.ConfigProto(device_count={'GPU': 2, 'CPU': 4})
sess = tf.compat.v1.Session(config=config)
#tf.compat.v1.keras.backend.set_session(sess);
tf.config.experimental.set_memory_growth(tf.config.list_physical_devices('GPU')[0], True)



# ==========================================
# ==================MODÈLE==================
# ==========================================

# Chargement du modéle (autoencodeur) sauvegardé dans la section 1 via 1_Modele.py
model_path = "Model.keras"
autoencoder = load_model(model_path)

# ==========================================
# ================VARIABLES=================
# ==========================================

# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
#                       QUESTIONS
# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
# 1) A ajuster les variables suivantes selon votre problème:
# - mainDataPath
# - number_images
# - number_images_class_x
# - image_scale
# - images_color_mode
# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>


# L'emplacement des images
mainDataPath = "vache_elephant/"

# On évalue le modèle sur les images tests
datapath = mainDataPath + "test"

# Le nombre des images de test à évaluer
number_images = 400         # 400 images au total
# Note : les labels seront récupérés automatiquement via generator.classes
# pour éviter tout désalignement avec l'ordre réel des fichiers

# La taille des images (doit correspondre à celle utilisée lors de l'entrainement)
image_scale = 256

# La couleur des images
images_color_mode = "rgb"  # rgb pour les images en couleurs

# ==========================================
# =========CHARGEMENT DES IMAGES============
# ==========================================

# Chargement des images test
data_generator = ImageDataGenerator(rescale=1. / 255)

generator = data_generator.flow_from_directory(
    datapath,                               # Dossier des images de test
    color_mode=images_color_mode,           # RGB
    target_size=(image_scale, image_scale),  # 64x64
    batch_size=number_images,               # Charger toutes les images en une fois
    class_mode='binary',                    # Étiquettes binaires (0 ou 1)
    shuffle=False)                          # Conserver l'ordre pour correspondre aux labels

# Récupérer les images et les labels automatiquement
x, _ = next(generator)

# Utiliser les labels générés par le générateur (basés sur l'ordre alphabétique des dossiers)
# Cela garantit l'alignement correct entre les images et leurs étiquettes
labels = generator.classes

# ***********************************************
#                  QUESTIONS
# ***********************************************
#
# 2) Reconstruire les images tests en utilisant l'autoencodeur entrainé dans la première étape.
# Pour chacune des classes: Afficher une image originale ainsi que sa reconstruction.
# Afficher le titre de chaque classe au-dessus de l'image
# Note: Les images sont normalisées (entre 0 et 1), alors il faut les multiplier
# par 255 pour récupérer les couleurs des pixels
#
# ***********************************************

# Reconstruire toutes les images test avec l'autoencodeur
x_reconstructed = autoencoder.predict(x)

# Affichage d'une image originale et reconstruite pour chaque classe
fig, axes = plt.subplots(2, 2, figsize=(10, 10))

# Classe 0 : Éléphant - sélectionner la première image de cette classe
idx_elephant = np.where(labels == 0)[0][0]  # Première image de la classe éléphant
axes[0, 0].imshow((x[idx_elephant] * 255).astype(np.uint8))
axes[0, 0].set_title("Éléphant - Original", fontsize=14)
axes[0, 0].axis('off')

axes[0, 1].imshow((x_reconstructed[idx_elephant] * 255).astype(np.uint8))
axes[0, 1].set_title("Éléphant - Reconstruction", fontsize=14)
axes[0, 1].axis('off')

# Classe 1 : Vache - sélectionner la première image de cette classe
idx_vache = np.where(labels == 1)[0][0]  # Première image de la classe vache
axes[1, 0].imshow((x[idx_vache] * 255).astype(np.uint8))
axes[1, 0].set_title("Vache - Original", fontsize=14)
axes[1, 0].axis('off')

axes[1, 1].imshow((x_reconstructed[idx_vache] * 255).astype(np.uint8))
axes[1, 1].set_title("Vache - Reconstruction", fontsize=14)
axes[1, 1].axis('off')

plt.suptitle("Reconstruction des images par l'autoencodeur", fontsize=16)
plt.tight_layout()
plt.savefig('reconstruction_comparison.png', dpi=150)
plt.show()


# ***********************************************
#                  QUESTIONS
# ***********************************************
#
# 3) Définire un modèle "encoder" qui est formé de la partie encodeur de l'autoencodeur
# Appliquer ce modèle sur les images afin de récupérer l'embedding
# Note: Il est "nécessaire" d'appliquer la fonction (flatten) sur l'embedding
# afin de réduire la représentation de chaque image en un seul vecteur
#
# ***********************************************

# Définition du modèle encodeur
# On identifie la dernière couche de l'encodeur via model.summary()
# L'architecture de l'encodeur contient 3 blocs (Conv2D + BN + Activation + MaxPool) + Dropout
# Il faut trouver l'indice de la dernière couche de la partie encodeur
autoencoder.summary()

# Identifier automatiquement la dernière couche du MaxPooling de l'encodeur
# (la dernière couche MaxPooling avant le Dropout dans l'encodeur)
# En se basant sur l'architecture : la sortie de l'encodeur est après le dernier MaxPooling
# On cherche l'indice de la couche dropout (fin de l'encodeur)
encoder_last_layer_index = None
for i, layer in enumerate(autoencoder.layers):
    if 'dropout' in layer.name:
        encoder_last_layer_index = i
        break

# Si pas de dropout trouvé, on cherche le dernier max_pooling
if encoder_last_layer_index is None:
    for i, layer in enumerate(autoencoder.layers):
        if 'max_pooling' in layer.name:
            encoder_last_layer_index = i

# Créer le modèle encodeur (de l'entrée jusqu'à la sortie de l'encodeur)
encoder_model = Model(autoencoder.input, autoencoder.layers[encoder_last_layer_index].output)

# Obtenir l'embedding pour toutes les images test
embedding = encoder_model.predict(x)

# Aplatir l'embedding : chaque image est représentée par un seul vecteur
# L'embedding brut est de forme (400, 32, 32, 128), on le transforme en (400, 131072)
embedding_flat = embedding.reshape(embedding.shape[0], -1)


# ***********************************************
#                  QUESTIONS
# ***********************************************
#
# 4) Normaliser le flattened embedding (les vecteurs recupérés dans question 3)
# en utilisant le StandardScaler
# ***********************************************

scaler = StandardScaler()
embedding_normalized = scaler.fit_transform(embedding_flat)

# ***********************************************
#                  QUESTIONS
# ***********************************************
#
# 5) Appliquer un SVM Linéaire sur les images originales (avant l'encodage par le modèle)
# Entrainer le modèle avec le cross-validation
# Afficher la métrique suivante :
#    - Accuracy
# ***********************************************

# Aplatir les images originales pour les passer au SVM
# Les images sont de forme (400, 64, 64, 3), on les transforme en (400, 12288)
x_flat = x.reshape(x.shape[0], -1)

# SVM Linéaire sur les images originales
# max_iter=10000 pour s'assurer de la convergence
svm_original = LinearSVC(max_iter=10000, dual="auto")

# Cross-validation avec 5 folds pour une évaluation robuste
scores_original = cross_val_score(svm_original, x_flat, labels, cv=5, scoring='accuracy')

print(f"\nSVM Linéaire sur les images ORIGINALES :")
print(f"  Accuracy par fold : {scores_original}")
print(f"  Accuracy moyenne   : {scores_original.mean():.4f} (+/- {scores_original.std():.4f})")


# ***********************************************
#                  QUESTIONS
# ***********************************************
# 
# 6) Appliquer un SVC Linéaire sur le flattened embedding normalisé
# Entrainer le modèle avec le cross-validation
# Afficher la métrique suivante :
#    - Accuracy
# ***********************************************

# SVM Linéaire sur l'embedding normalisé
svm_embedding = LinearSVC(max_iter=10000, dual="auto")

# Cross-validation avec 5 folds
scores_embedding = cross_val_score(svm_embedding, embedding_normalized, labels, cv=5, scoring='accuracy')

print(f"\nSVM Linéaire sur l'EMBEDDING normalisé :")
print(f"  Accuracy par fold : {scores_embedding}")
print(f"  Accuracy moyenne   : {scores_embedding.mean():.4f} (+/- {scores_embedding.std():.4f})")

# Comparaison des résultats
print(f"\nCOMPARAISON :")
print(f"  SVM sur images originales : {scores_original.mean():.4f}")
print(f"  SVM sur embedding         : {scores_embedding.mean():.4f}")
improvement = scores_embedding.mean() - scores_original.mean()
print(f"  Amélioration              : {improvement:+.4f}")


# ***********************************************
#                  QUESTIONS
# ***********************************************
#
# 7) Appliquer TSNE sur le flattened embedding afin de réduire sa dimensionnalité en 2 dimensions
# Puis afficher les 2D features dans un scatter plot en utilisant 2 couleurs(une couleur par classe)
# ***********************************************

# t-SNE : réduit l'embedding de haute dimension (8192) à 2 dimensions pour la visualisation
# perplexity=30 : paramètre standard qui contrôle l'équilibre entre structure locale et globale
# n_iter=1000 : nombre d'itérations pour l'optimisation
# random_state=42 : pour la reproductibilité
tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
embedding_2d = tsne.fit_transform(embedding_normalized)

# Scatter plot avec 2 couleurs (une par classe)
plt.figure(figsize=(10, 8))

# Éléphants (classe 0) en bleu
mask_elephant = labels == 0
plt.scatter(embedding_2d[mask_elephant, 0], embedding_2d[mask_elephant, 1],
            c='blue', label='Éléphant', alpha=0.6, s=30, edgecolors='darkblue', linewidths=0.5)

# Vaches (classe 1) en rouge
mask_vache = labels == 1
plt.scatter(embedding_2d[mask_vache, 0], embedding_2d[mask_vache, 1],
            c='red', label='Vache', alpha=0.6, s=30, edgecolors='darkred', linewidths=0.5)

plt.title('Visualisation t-SNE de l\'embedding (2D)', fontsize=16)
plt.xlabel('Dimension 1', fontsize=12)
plt.ylabel('Dimension 2', fontsize=12)
plt.legend(fontsize=12, loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('tsne_embedding.png', dpi=150)
plt.show()

print("\nVisualisation t-SNE sauvegardée dans 'tsne_embedding.png'")