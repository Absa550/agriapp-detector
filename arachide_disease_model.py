# train_arachide_disease.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.utils.class_weight import compute_class_weight

print("=== ENTRAÎNEMENT DU MODÈLE MALADIES ARACHIDE ===")

# Configuration (identique à votre script)
IMG_SIZE = (225, 225)
BATCH_SIZE = 32
EPOCHS = 50
NUM_CLASSES = 3

# Chemins des données - MÊME STRUCTURE QUE VOTRE SCRIPT
train_dir = "datasets/arachide_diseases/train"
val_dir = "datasets/arachide_diseases/val"

# Classes EXACTEMENT comme dans votre script
CLASSES = ['Peanut__early_leaf_spot', 'Peanut__early_rust', 'Peanut__healthy_leaf']

# Vérifier la structure des données
def check_data_structure():
    print("📁 Vérification de la structure des données...")

    if not os.path.exists(train_dir):
        print(f"❌ Dossier train introuvable: {train_dir}")
        return False
    if not os.path.exists(val_dir):
        print(f"❌ Dossier val introuvable: {val_dir}")
        return False

    # Vérifier les classes EXACTEMENT comme dans votre script
    for class_name in CLASSES:
        train_path = os.path.join(train_dir, class_name)
        val_path = os.path.join(val_dir, class_name)

        train_count = len(os.listdir(train_path)) if os.path.exists(train_path) else 0
        val_count = len(os.listdir(val_path)) if os.path.exists(val_path) else 0

        print(f"  {class_name}: Train={train_count}, Val={val_count}")

        if train_count == 0:
            print(f"  ⚠️ Attention: Aucune image d'entraînement pour {class_name}")

    return True

# Vérification des données
if not check_data_structure():
    print("❌ Structure des données incorrecte. Arrêt.")
    exit()

# Data Augmentation - IDENTIQUE À VOTRE SCRIPT
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

# Chargement des données - IDENTIQUE À VOTRE SCRIPT
print("📦 Chargement des données...")
try:
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )

    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    print(f"✅ Classes détectées: {train_generator.class_indices}")

except Exception as e:
    print(f"❌ Erreur lors du chargement des données: {e}")
    exit()

# Construction du modèle - ARCHITECTURE SIMPLE COMME VOTRE SCRIPT
def create_simple_model():
    print("🏗️ Construction d'un modèle CNN simple...")

    model = keras.Sequential([
        # Première couche de convolution
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*IMG_SIZE, 3)),
        layers.MaxPooling2D(2, 2),

        # Deuxième couche
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),

        # Troisième couche
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),

        # Quatrième couche
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),

        # Couches fully connected
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])

    return model

# Création du modèle
model = create_simple_model()

# Compilation - IDENTIQUE À VOTRE SCRIPT
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("📊 Architecture du modèle:")
model.summary()

# Callbacks - IDENTIQUE À VOTRE SCRIPT
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=5,
        min_lr=1e-7
    ),
    keras.callbacks.ModelCheckpoint(
        'models/best_disease_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max'
    )
]

# Entraînement - IDENTIQUE À VOTRE SCRIPT
print("🎯 Début de l'entraînement...")
try:
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
except Exception as e:
    print(f"❌ Erreur pendant l'entraînement: {e}")
    exit()

# Évaluation finale - IDENTIQUE À VOTRE SCRIPT
print("📈 Évaluation finale...")
test_loss, test_accuracy = model.evaluate(val_generator)
print(f"✅ Accuracy finale: {test_accuracy:.4f}")

# Visualisation des résultats - IDENTIQUE À VOTRE SCRIPT
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy pendant l\'entraînement')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss pendant l\'entraînement')
plt.legend()

plt.tight_layout()
plt.savefig('training_history.png')
print("📊 Graphique sauvegardé: training_history.png")

# Sauvegarde du modèle - NOMS IDENTIQUES À VOTRE SCRIPT
print("💾 Sauvegarde du modèle...")
model.save('models/arachide_disease_model_trained.h5')

# Conversion en TFLite - IDENTIQUE À VOTRE SCRIPT
print("🔄 Conversion en TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('models/arachide_disease_model_trained.tflite', 'wb') as f:
    f.write(tflite_model)

print("🎉 ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
print("Modèles sauvegardés:")
print("  - models/arachide_disease_model_trained.h5")
print("  - models/arachide_disease_model_trained.tflite")
print("  - training_history.png")

# Prédiction de test - IDENTIQUE À VOTRE SCRIPT
print("\n🧪 Test de prédiction sur une image de validation...")
sample_batch = next(val_generator)
sample_image = sample_batch[0][0]
sample_label = sample_batch[1][0]

prediction = model.predict(np.expand_dims(sample_image, axis=0))
predicted_class = np.argmax(prediction[0])
true_class = np.argmax(sample_label)

class_names = list(train_generator.class_indices.keys())
print(f"Prédit: {class_names[predicted_class]} (confiance: {np.max(prediction[0]):.3f})")
print(f"Vrai: {class_names[true_class]}")