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

from tensorflow.keras.optimizers import Adam

# Les types des couches utlilisées dans notre modèle
from keras.layers import Conv2D, MaxPooling2D, Input, BatchNormalization, UpSampling2D, Activation, Dropout, Flatten, \
    Dense

# Des outils pour suivre et gérer l'entrainement de notre modèle
from keras.callbacks import CSVLogger, ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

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
total_training_ds_size = 2400  

# Proportion pour la validation (20% des données d'entrainement)
validation_split_ratio = 0.2

image_scale = 256  # la taille des images (redimensionnées à 256x256)

# 3 canaux car les images sont en couleur (RGB)
image_channels = 3
images_color_mode = "rgb"  
image_shape = (image_scale, image_scale, image_channels)

# Configuration des paramètres d'entrainement
fit_batch_size = 32 
fit_epochs = 100 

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
    x = Conv2D(32, (3, 3), padding='same')(input)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D((2, 2), padding='same')(x)

    x = Conv2D(64, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D((2, 2), padding='same')(x)

    x = Conv2D(128, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    encoded = MaxPooling2D((2, 2), padding='same')(x)

    encoded = Dropout(0.25)(encoded)

    return encoded


# Partie de décodage (qui reconstruit les images à partir de leur embedding ou la sortie de l'encodeur)
def decoder(encoded):
    x = Conv2D(128, (3, 3), padding='same')(encoded)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = UpSampling2D((2, 2))(x)

    x = Conv2D(64, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = UpSampling2D((2, 2))(x)

    x = Conv2D(32, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = UpSampling2D((2, 2))(x)

    x = Conv2D(image_channels, (3, 3), padding='same')(x)
    decoded = Activation('sigmoid')(x)
    return decoded


# Déclaration du modèle:
# La sortie de l'encodeur sert comme entrée à la partie décodeur
model = Model(input_layer, decoder(encoder(input_layer)))


# Compilation du modèle :
model.compile(loss='mse', optimizer='adam', metrics=['mse'])

# ==========================================
# ==========CHARGEMENT DES IMAGES===========
# ==========================================

# training_data_generator: charge les données d'entrainement en mémoire
# - rescale=1./255 : normalise les pixels entre 0 et 1 (requis pour le sigmoid de sortie)
# - validation_split=0.2 : réserve 20% des images pour la validation``
# Augmentation de données : ces transformations augmentent artificiellement
# la diversité du jeu d'entrainement pour améliorer la généralisation du modèle.
# - rotation_range=20 : rotation aléatoire de ±20°
# - horizontal_flip=True : miroir horizontal
# - width/height_shift_range=0.1 : décalage spatial de ±10%
# - zoom_range=0.1 : zoom aléatoire de ±10%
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
    target_size=(image_scale, image_scale),  # Redimensionnement à 256x256
    batch_size=fit_batch_size,              # Taille du batch
    class_mode="input",                     # Mode autoencodeur : la sortie = l'entrée
    subset='training',                      # Utilise 80% pour l'entrainement
    shuffle=True                            # Mélange les données pour un meilleur entrainement
)

# validation_generator: charge les données de validation (20% = 480 images)
validation_generator = training_data_generator.flow_from_directory(
    trainPath,                              # Même dossier que l'entrainement
    color_mode=images_color_mode,           # RGB
    target_size=(image_scale, image_scale),  # 256x256
    batch_size=fit_batch_size,              # Taille du batch
    class_mode="input",                     # Mode autoencodeur
    subset='validation',                    # Utilise 20% pour la validation
    shuffle=False                           # Pas de mélange pour la validation
)

# ==========================================
# ==============ENTRAINEMENT================
# ==========================================

# Savegarder le modèle avec le minimum loss sur les données de validation
modelcheckpoint = ModelCheckpoint(filepath=model_path,
                                  monitor='val_loss', verbose=1, save_best_only=True, mode='auto')

# EarlyStopping : arrête l'entrainement si le val_loss ne s'améliore plus
# pendant 10 époques consécutives (patience=10)
# restore_best_weights=True : restaure les poids du meilleur modèle à la fin
earlystopping = EarlyStopping(monitor='val_loss', patience=10, verbose=1, restore_best_weights=True)

# ReduceLROnPlateau : réduit le learning rate d'un facteur 0.5 si le val_loss
# ne s'améliore plus pendant 5 époques consécutives (patience=5)
# Permet un ajustement plus fin des poids avant que l'EarlyStopping n'arrête l'entrainement
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)

# Enregistrement du temps de début
start_time = time.time()

# Entrainement du modèle avec les générateurs
autoencoder = model.fit(
    training_generator,                    # Données d'entrainement
    epochs=fit_epochs,                     # Nombre maximal d'époques
    verbose=1,                             # Affiche les détails d'entrainement
    callbacks=[modelcheckpoint, earlystopping, reduce_lr],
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
print(f"\nTemps d'exécution total : {execution_time:.2f} secondes ({execution_time/60:.2f} minutes)")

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