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

# Chargement du modéle (autoencodeur) sauvegardé dans la section 1 via 1_Modele.py
model_path = "Model.keras"
autoencoder = load_model(model_path)

# L'emplacement des images
mainDataPath = "vache_elephant/"

# On évalue le modèle sur les images tests
datapath = mainDataPath + "test"

# Le nombre des images de test à évaluer
number_images = 400        

# La taille des images
image_scale = 256

# La couleur des images
images_color_mode = "rgb" 

# Chargement des images test
data_generator = ImageDataGenerator(rescale=1. / 255)

generator = data_generator.flow_from_directory(
    datapath,                               # Dossier des images de test
    color_mode=images_color_mode,           # RGB
    target_size=(image_scale, image_scale),  # 256x256
    batch_size=number_images,               # Charger toutes les images en une fois
    class_mode='binary',                    # Étiquettes binaires (0 ou 1)
    shuffle=False)                          # Conserver l'ordre pour correspondre aux labels

# Récupérer les images et les labels automatiquement
x, _ = next(generator)

# Utiliser les labels générés par le générateur 
labels = generator.classes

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

# On cherche le dernier MaxPooling2D, qui correspond à la sortie de l'encodeur.
encoder_last_layer_index = None
for i, layer in enumerate(autoencoder.layers):
    if 'max_pooling' in layer.name:
        encoder_last_layer_index = i

# Créer le modèle encodeur
encoder_model = Model(autoencoder.input, autoencoder.layers[encoder_last_layer_index].output)

# Obtenir l'embedding pour toutes les images test
embedding = encoder_model.predict(x)

# Aplatir l'embedding : chaque image est représentée par un seul vecteur
embedding_flat = embedding.reshape(embedding.shape[0], -1)


# Normaliser le flattened embedding
scaler = StandardScaler()
embedding_normalized = scaler.fit_transform(embedding_flat)

# Aplatir les images originales pour les passer au SVM
x_flat = x.reshape(x.shape[0], -1)

# SVM Linéaire sur les images originales
# max_iter=10000 pour s'assurer de la convergence
svm_original = LinearSVC(max_iter=10000, dual="auto")

# Cross-validation avec 5 folds pour une évaluation robuste
scores_original = cross_val_score(svm_original, x_flat, labels, cv=5, scoring='accuracy')

print(f"\nSVM Linéaire sur les images ORIGINALES :")
print(f"  Accuracy par fold : {scores_original}")
print(f"  Accuracy moyenne   : {scores_original.mean():.4f} (+/- {scores_original.std():.4f})")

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

# t-SNE : réduit l'embedding de haute dimension à 2 dimensions pour la visualisation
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