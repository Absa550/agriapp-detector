# retrain_disease_model.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.utils.class_weight import compute_class_weight

print("=== RÉENTRAÎNEMENT DU MODÈLE DE MALADIE ===")

# Configuration
IMG_SIZE = (225, 225)
BATCH_SIZE = 32
EPOCHS = 50
NUM_CLASSES = 3

# Chemins des données
train_dir = "data/disease/train"
val_dir = "data/disease/val"

# Vérifier la structure des données
def check_data_structure():
    print("📁 Vérification de la structure des données...")

    classes = ['Alternaria', 'Healthy', 'Virosis']
    for class_name in classes:
        train_path = os.path.join(train_dir, class_name)
        val_path = os.path.join(val_dir, class_name)

        train_count = len(os.listdir(train_path)) if os.path.exists(train_path) else 0
        val_count = len(os.listdir(val_path)) if os.path.exists(val_path) else 0

        print(f"  {class_name}: Train={train_count}, Val={val_count}")

    return True

# Data Augmentation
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

# Chargement des données
print("📦 Chargement des données...")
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

print(f"Classes détectées: {train_generator.class_indices}")

# Construction d'un modèle SIMPLE et FONCTIONNEL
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

# Compilation
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("📊 Architecture du modèle:")
model.summary()

# Callbacks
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

# Entraînement
print("🎯 Début de l'entraînement...")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=callbacks,
    verbose=1
)

# Évaluation finale
print("📈 Évaluation finale...")
test_loss, test_accuracy = model.evaluate(val_generator)
print(f"✅ Accuracy finale: {test_accuracy:.4f}")

# Visualisation des résultats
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

# Sauvegarde du modèle
print("💾 Sauvegarde du modèle...")
model.save('models/disease_model_retrained.h5')

# Conversion en TFLite
print("🔄 Conversion en TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('models/disease_model_retrained.tflite', 'wb') as f:
    f.write(tflite_model)

print("🎉 Réentraînement terminé avec succès!")
print("Modèles sauvegardés:")
print("  - models/disease_model_retrained.h5")
print("  - models/disease_model_retrained.tflite")
print("  - training_history.png")

# Prédiction de test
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