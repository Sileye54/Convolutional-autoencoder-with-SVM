# **************************************************************************
# INF7370 Apprentissage automatique 
# Travail pratique 3
# ===========================================================================

#===========================================================================
# Ce modèle est un Autoencodeur Convolutif adapté pour l'ensemble de données vache_elephant.
# L'ensemble contient des images en couleur (RGB) de deux classes : vaches et éléphants.
# Les images sont redimensionnées à 64x64 pixels pour un compromis entre
# la qualité de reconstruction et le temps d'entrainement.
#
# Données:
# ------------------------------------------------
# entrainement : classe 'vache': 1 200 images | classe 'elephant': 1 200 images
# (divisé en Training 80% et Validation 20%)
# test         : classe 'vache':   200 images | classe 'elephant':   200 images
# ------------------------------------------------

# ==========================================
# ======CHARGEMENT DES LIBRAIRIES===========
# ==========================================

# La libraire responsable du chargement des données dans la mémoire
#from keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Le Model à compiler
from keras.models import Model

# Le type d'optimisateur utilisé dans notre modèle (RMSprop, adam, sgd, adaboost ...)
# L'optimisateur ajuste les poids de notre modèle par descente du gradient
# Chaque optimisateur a ses propres paramètres
# Note: Il faut tester plusieurs et ajuster les paramètres afin d'avoir les meilleurs résultats

from tensorflow.keras.optimizers import Adam

# Les types des couches utlilisées dans notre modèle
from keras.layers import Conv2D, MaxPooling2D, Input, BatchNormalization, UpSampling2D, Activation, Dropout, Flatten, \
    Dense

# Des outils pour suivre et gérer l'entrainement de notre modèle
from keras.callbacks import CSVLogger, ModelCheckpoint, EarlyStopping

# Configuration du GPU
import tensorflow as tf

# Affichage des graphes
import matplotlib.pyplot as plt

from keras import backend as K

# Pour mesurer le temps d'exécution
import time

# ==========================================
# ===============GPU SETUP==================
# ==========================================

# Configuration des GPUs et CPUs
config = tf.compat.v1.ConfigProto(device_count={'GPU': 2, 'CPU': 4})
sess = tf.compat.v1.Session(config=config)
#tf.compat.v1.keras.backend.set_session(sess);
tf.config.experimental.set_memory_growth(tf.config.list_physical_devices('GPU')[0], True)


# ==========================================
# ================VARIABLES=================
# ==========================================

# ******************************************************
#                       QUESTION DU TP
# ******************************************************
# 1) Ajuster les variables suivantes selon votre problème:
# - mainDataPath
# - training_ds_size
# - validation_ds_size
# - image_scale
# - image_channels
# - images_color_mode
# - fit_batch_size
# - fit_epochs
# ******************************************************

# Le dossier principal qui contient les données
mainDataPath = "vache_elephant/"

# Le dossier contenant les images d'entrainement
trainPath = mainDataPath + "entrainement"

# Pas de dossier validation séparé : on utilise validation_split dans ImageDataGenerator
# pour diviser les 2400 images d'entrainement en 80% training et 20% validation

# Le nom du fichier du modèle à sauvegarder
model_path = "Model.keras"

# Le nombre total d'images d'entrainement (avant le split)
total_training_ds_size = 2400  # total 2400 (1200 vaches + 1200 éléphants)

# Proportion pour la validation (20% des données d'entrainement)
validation_split_ratio = 0.2

# Configuration des images
# La moyenne des dimensions des images originales est ~291 pixels.
# 256x256 (puissance de 2 la plus proche) préserve bien les détails visuels
# (formes des animaux, textures) tout en restant compatible avec l'architecture
# de l'autoencodeur (divisions successives par 2 via MaxPooling).
image_scale = 256  # la taille des images (redimensionnées à 256x256)

# 3 canaux car les images sont en couleur (RGB)
# Contrairement à MNIST qui est en niveaux de gris (1 canal),
# les photos de vaches et éléphants nécessitent les 3 canaux RGB
# pour capturer les informations de couleur (brun des vaches, gris des éléphants, etc.)
image_channels = 3
images_color_mode = "rgb"  # rgb pour les images en couleurs
image_shape = (image_scale, image_scale, image_channels)

# Configuration des paramètres d'entrainement
fit_batch_size = 32  # Batch de 32 : standard pour les réseaux convolutifs, bon équilibre bruit/convergence
fit_epochs = 100  # Nombre maximal d'époques (EarlyStopping arrêtera avant si nécessaire)

# ==========================================
# ==================MODÈLE==================
# ==========================================

# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
#                       QUESTIONS DU TP
# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
# Ajuster les deux fonctions:
# 2) encoder
# 3) decoder
# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

# Couche d'entrée:
# Cette couche prend comme paramètre la forme des images (image_shape)
input_layer = Input(shape=image_shape)


# Partie d'encodage (qui extrait les features des images et les encode)
def encoder(input):
    # --- Bloc 1 : Extraction des caractéristiques de bas niveau (bords, textures) ---
    # Conv2D(32, (3,3)) : 32 filtres de taille 3x3, padding 'same' pour conserver les dimensions
    x = Conv2D(32, (3, 3), padding='same')(input)
    # BatchNormalization : normalise les activations pour stabiliser et accélérer l'entrainement
    # Réduit le problème du "internal covariate shift"
    x = BatchNormalization()(x)
    # ReLU : fonction d'activation non-linéaire, préférée à sigmoid dans les couches internes
    # car elle évite le problème de gradient qui disparaît (vanishing gradient)
    x = Activation('relu')(x)
    # MaxPooling2D : réduit la taille spatiale de moitié (256x256 → 128x128)
    # Permet de réduire le nombre de paramètres et d'introduire une invariance aux translations
    x = MaxPooling2D((2, 2), padding='same')(x)

    # --- Bloc 2 : Extraction des caractéristiques de niveau intermédiaire (formes, motifs) ---
    # On double le nombre de filtres (64) pour capturer des motifs plus complexes
    x = Conv2D(64, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    # Réduction : 128x128 → 64x64
    x = MaxPooling2D((2, 2), padding='same')(x)

    # --- Bloc 3 : Extraction des caractéristiques de haut niveau (structures complexes, silhouettes) ---
    # 128 filtres pour capturer des représentations abstraites des animaux
    x = Conv2D(128, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    # Réduction : 64x64 → 32x32
    # L'embedding final a une dimension de 32x32x128 = 131072
    encoded = MaxPooling2D((2, 2), padding='same')(x)

    # Dropout : désactive aléatoirement 25% des neurones pendant l'entrainement
    # Cela force le réseau à apprendre des représentations plus robustes
    # et réduit le surapprentissage (overfitting)
    encoded = Dropout(0.25)(encoded)

    # encoded : La sortie de l'encodeur constitue l'embedding (les descripteurs extraits)
    return encoded


# Partie de décodage (qui reconstruit les images à partir de leur embedding ou la sortie de l'encodeur)
def decoder(encoded):
    # Le décodeur est le miroir de l'encodeur :
    # il augmente progressivement la taille spatiale et réduit le nombre de filtres

    # --- Bloc 1 : Début de la reconstruction à partir de l'embedding (32x32x128) ---
    # 128 filtres pour traiter la représentation compressée
    x = Conv2D(128, (3, 3), padding='same')(encoded)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    # UpSampling2D : double la taille spatiale (32x32 → 64x64)
    # Alternative à Conv2DTranspose, plus simple et sans artefacts en damier
    x = UpSampling2D((2, 2))(x)

    # --- Bloc 2 : Reconstruction des détails de niveau intermédiaire ---
    # On réduit à 64 filtres (symétrique à l'encodeur)
    x = Conv2D(64, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    # Augmentation : 64x64 → 128x128
    x = UpSampling2D((2, 2))(x)

    # --- Bloc 3 : Reconstruction des détails fins ---
    # 32 filtres pour les caractéristiques de bas niveau
    x = Conv2D(32, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    # Augmentation : 128x128 → 256x256 (taille originale)
    x = UpSampling2D((2, 2))(x)

    # --- Couche de sortie ---
    # La dernière couche doit avoir exactement 3 filtres (image_channels = 3 pour RGB)
    # pour reconstruire les 3 canaux de couleur de l'image d'entrée
    x = Conv2D(image_channels, (3, 3), padding='same')(x)

    # Sigmoid : la sortie est entre 0 et 1, car les pixels sont normalisés dans cet intervalle
    # L'autoencodeur prédit la valeur de chaque pixel pour chaque canal RGB
    decoded = Activation('sigmoid')(x)
    return decoded


# Déclaration du modèle:
# La sortie de l'encodeur sert comme entrée à la partie décodeur
model = Model(input_layer, decoder(encoder(input_layer)))

# Affichage des paramétres du modèle
# Cette commande affiche un tableau avec les détails du modèle
# (nombre de couches et de paramétres ...)
model.summary()

# Compilation du modèle :
# loss: On définit la fonction de perte (généralement on utilise le MSE pour les autoencodeurs standards)
# optimizer: L'optimisateur utilisé avec ses paramétres (Exemple : optimizer=adam(learning_rate=0.001) )
# metrics: La valeur à afficher durant l'entrainement, metrics=['mse']
# On suit le loss (ou la difference) de l'autoencodeur entre les images d'entrée et les images de sortie
model.compile(loss='mse', optimizer='adam', metrics=['mse'])

# ==========================================
# ==========CHARGEMENT DES IMAGES===========
# ==========================================

# training_data_generator: charge les données d'entrainement en mémoire
# - rescale=1./255 : normalise les pixels entre 0 et 1 (requis pour le sigmoid de sortie)
# - validation_split=0.2 : réserve 20% des images pour la validation (480 images)
#   Cela permet de surveiller le surapprentissage sans dossier de validation séparé
# Augmentation de données : ces transformations augmentent artificiellement
# la diversité du jeu d'entrainement pour améliorer la généralisation du modèle.
# - rotation_range=20 : rotation aléatoire de ±20°, simule des orientations variées
# - horizontal_flip=True : miroir horizontal, les animaux peuvent être vus des deux côtés
# - width/height_shift_range=0.1 : décalage spatial de ±10%, rend le modèle invariant à la position
# - zoom_range=0.1 : zoom aléatoire de ±10%, simule des distances variées
training_data_generator = ImageDataGenerator(
    rescale=1. / 255,
    validation_split=validation_split_ratio,
    rotation_range=20,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1
)

# training_generator: indique la méthode de chargement des données d'entrainement
training_generator = training_data_generator.flow_from_directory(
    trainPath,                              # Dossier des images d'entrainement
    color_mode=images_color_mode,           # RGB pour les images couleur
    target_size=(image_scale, image_scale),  # Redimensionnement à 64x64
    batch_size=fit_batch_size,              # Taille du batch
    class_mode="input",                     # Mode autoencodeur : la sortie = l'entrée
    subset='training',                      # Utilise 80% pour l'entrainement
    shuffle=True                            # Mélange les données pour un meilleur entrainement
)

# validation_generator: charge les données de validation (20% = 480 images)
validation_generator = training_data_generator.flow_from_directory(
    trainPath,                              # Même dossier que l'entrainement
    color_mode=images_color_mode,           # RGB
    target_size=(image_scale, image_scale),  # 64x64
    batch_size=fit_batch_size,              # Taille du batch
    class_mode="input",                     # Mode autoencodeur
    subset='validation',                    # Utilise 20% pour la validation
    shuffle=False                           # Pas de mélange pour la validation
)

# ==========================================
# ==============ENTRAINEMENT================
# ==========================================

# Savegarder le modèle avec le minimum loss sur les données de validation (monitor='val_loss')
# Note: on sauvegarde le modèle seulement quand le validation loss (la perte) diminue
# le loss ici est la difference entre les images originales (input) et les images reconstruites (output)
modelcheckpoint = ModelCheckpoint(filepath=model_path,
                                  monitor='val_loss', verbose=1, save_best_only=True, mode='auto')

# EarlyStopping : arrête l'entrainement si le val_loss ne s'améliore plus
# pendant 10 époques consécutives (patience=10)
# restore_best_weights=True : restaure les poids du meilleur modèle à la fin
# Cela évite le surapprentissage et économise du temps de calcul
earlystopping = EarlyStopping(monitor='val_loss', patience=10, verbose=1, restore_best_weights=True)

# Enregistrement du temps de début
start_time = time.time()

# Entrainement du modèle avec les générateurs
# On utilise fit() avec les générateurs au lieu de données chargées entièrement en mémoire
# car les images sont plus grandes (64x64x3) et plus nombreuses (2400)
autoencoder = model.fit(
    training_generator,                    # Données d'entrainement
    epochs=fit_epochs,                     # Nombre maximal d'époques
    verbose=1,                             # Affiche les détails d'entrainement
    callbacks=[modelcheckpoint, earlystopping],  # Sauvegarde du meilleur modèle + arrêt précoce
    validation_data=validation_generator   # Données de validation
)

# Calcul du temps d'exécution
end_time = time.time()
execution_time = end_time - start_time

# ==========================================
# ========AFFICHAGE DES RESULTATS===========
# ==========================================

# ***********************************************
#                    QUESTION
# ***********************************************
#
# 4) Afficher le temps d'execution
#
# ***********************************************
print(f"\n{'='*50}")
print(f"Temps d'exécution total : {execution_time:.2f} secondes ({execution_time/60:.2f} minutes)")
print(f"{'='*50}")

# ***********************************************
#                    QUESTION
# ***********************************************
#
# 5) Afficher la courbe de  perte par époque (loss over epochs)
#
# ***********************************************

plt.figure(figsize=(10, 6))
plt.plot(autoencoder.history['loss'], label='Training Loss', color='blue')
plt.plot(autoencoder.history['val_loss'], label='Validation Loss', color='orange')
plt.title('Courbe de perte par époque (Training vs Validation)')
plt.xlabel('Époque')
plt.ylabel('Perte (MSE)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150)
plt.show()

# Affichage du minimum loss
min_val_loss = min(autoencoder.history['val_loss'])
min_train_loss = min(autoencoder.history['loss'])
print(f"\nMinimum Training Loss : {min_train_loss:.6f}")
print(f"Minimum Validation Loss : {min_val_loss:.6f}")
print(f"Meilleure époque (val_loss) : {autoencoder.history['val_loss'].index(min_val_loss) + 1}")