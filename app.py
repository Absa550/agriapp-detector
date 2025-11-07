# app.py - VERSION COMPLÈTEMENT CORRIGÉE AVEC TOUS LES IMPORTS
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import io
import traceback
import os
import json  # ← IMPORT MANQUANT AJOUTÉ

app = Flask(__name__)
CORS(app)

# Custom JSON encoder pour gérer les types NumPy
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super(NumpyEncoder, self).default(obj)

app.json_encoder = NumpyEncoder

print("🔄 Chargement des modèles multi-cultures...")

# 1. MODÈLE CLASSIFICATION PLANTES
plant_model = load_model("models/mycnnmodel.keras")
PLANT_LABELS = ["Arachide", "Oignon", "Riz"]
print("✅ Modèle classification plantes chargé")

# 2. MODÈLES MALADIES PAR PLANTE - AVEC LES BONS FICHIERS
models = {}
input_details = {}
output_details = {}

# Arachide - CORRECT
try:
    models['arachide'] = tf.lite.Interpreter(model_path="models/arachide_disease_model_trained.tflite")
    models['arachide'].allocate_tensors()
    input_details['arachide'] = models['arachide'].get_input_details()
    output_details['arachide'] = models['arachide'].get_output_details()
    print("✅ Modèle arachide chargé")
except Exception as e:
    print(f"❌ Erreur modèle arachide: {e}")

# Oignon - CORRIGÉ : bon fichier
try:
    models['oignon'] = tf.lite.Interpreter(model_path="models/disease_model_retrained.tflite")
    models['oignon'].allocate_tensors()
    input_details['oignon'] = models['oignon'].get_input_details()
    output_details['oignon'] = models['oignon'].get_output_details()
    print("✅ Modèle oignon chargé (disease_model_retrained.tflite)")
except Exception as e:
    print(f"❌ Erreur modèle oignon: {e}")

# Riz - CORRECT
try:
    models['riz'] = tf.lite.Interpreter(model_path="models/riz_disease_model_trained.tflite")
    models['riz'].allocate_tensors()
    input_details['riz'] = models['riz'].get_input_details()
    output_details['riz'] = models['riz'].get_output_details()
    print("✅ Modèle riz chargé")
except Exception as e:
    print(f"❌ Erreur modèle riz: {e}")

# Diagnostic des dimensions
print("🔍 Dimensions des modèles chargés:")
MODEL_TARGET_SIZES = {}
for plant_type in models.keys():
    input_detail = input_details[plant_type][0]
    shape = tuple(input_detail['shape'])
    MODEL_TARGET_SIZES[plant_type] = (int(shape[1]), int(shape[2]))  # Conversion en int Python
    print(f"   {plant_type}: {shape} -> Taille cible: {MODEL_TARGET_SIZES[plant_type]}")

# LABELS EXACTES COMME DANS VOS MODÈLES
DISEASE_LABELS = {
    'arachide': ["Peanut__early_leaf_spot", "Peanut__early_rust", "Peanut__healthy_leaf"],
    'oignon': ["Alternaria", "Healthy", "Virosis"],
    'riz': ["BrownSpot", "Healthy", "LeafBlast"]
}

# Traductions pour l'affichage
DISEASE_TRANSLATIONS = {
    'arachide': {
        "Peanut__early_leaf_spot": "Taches foliaires (Arachide)",
        "Peanut__early_rust": "Rouille (Arachide)",
        "Peanut__healthy_leaf": "Arachide saine"
    },
    'oignon': {
        "Alternaria": "Alternaria (Oignon)",
        "Healthy": "Oignon sain",
        "Virosis": "Virosis (Oignon)"
    },
    'riz': {
        "BrownSpot": "Taches brunes (Riz)",
        "Healthy": "Riz sain",
        "LeafBlast": "Blast (Riz)"
    }
}

print("🎯 Tous les modèles chargés avec succès!")

def preprocess_plant_image(file):
    """Pour le modèle de plante - 150×150"""
    image = Image.open(file)
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image = image.resize((150, 150))
    array = np.array(image).astype('float32') / 255.0
    return np.expand_dims(array, axis=0)

def preprocess_disease_image(file, plant_type):
    """Prétraitement adapté à chaque modèle"""
    try:
        image = Image.open(file)
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Utiliser la taille spécifique au modèle
        target_size = MODEL_TARGET_SIZES.get(plant_type, (224, 224))
        image = image.resize(target_size)

        array = np.array(image).astype(np.float32) / 255.0
        input_data = np.expand_dims(array, axis=0)

        if input_data.dtype != np.float32:
            input_data = input_data.astype(np.float32)

        print(f"   → Image prétraitée pour {plant_type}: {input_data.shape} -> {target_size}")
        return input_data

    except Exception as e:
        print(f"❌ Erreur prétraitement pour {plant_type}: {e}")
        raise

def predict_with_model(interpreter, input_data, input_detail, output_detail):
    """Prédiction générique pour les modèles TFLite"""
    interpreter.set_tensor(input_detail[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_detail[0]['index'])
    raw_output = output_data[0]
    probabilities = tf.nn.softmax(raw_output).numpy()
    predicted_class = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities))
    return predicted_class, confidence, probabilities

def convert_numpy_types(obj):
    """Convertit les types NumPy en types Python natifs pour JSON"""
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

@app.route("/detect/plant", methods=["POST"])
def detect_plant():
    """Détection du type de plante"""
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        file = request.files["image"]
        img = preprocess_plant_image(file)
        preds = plant_model.predict(img)
        predicted_class = int(np.argmax(preds, axis=1)[0])
        plant_name = PLANT_LABELS[predicted_class]

        response = {
            "predicted_class": predicted_class,
            "probabilities": convert_numpy_types(preds.tolist()),
            "confidence": float(np.max(preds[0])),
            "class_label": plant_name,
            "type": "plant_classification"
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": f"Plant detection failed: {str(e)}"}), 500

@app.route("/detect/disease", methods=["POST"])
def detect_disease():
    """Détection de maladie avec plante spécifiée"""
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    plant_type = request.form.get('plant_type', 'oignon')

    try:
        file = request.files["image"]
        print(f"🌿 Détection maladie - Plante: {plant_type}")

        if plant_type not in models:
            return jsonify({"error": f"Modèle non disponible pour {plant_type}"}), 400

        # Prétraitement adapté au modèle
        img = preprocess_disease_image(file, plant_type)

        # Vérification shape
        expected_shape = tuple(input_details[plant_type][0]['shape'])
        if img.shape != expected_shape:
            return jsonify({
                "error": f"Shape mismatch. Attendu: {expected_shape}, Reçu: {img.shape}",
                "plant_type": plant_type,
                "expected_size": MODEL_TARGET_SIZES[plant_type]
            }), 400

        # Inference
        predicted_class, confidence, probabilities = predict_with_model(
            models[plant_type], img,
            input_details[plant_type],
            output_details[plant_type]
        )

        # NOM EXACT DE LA CLASSE
        class_label = DISEASE_LABELS[plant_type][predicted_class]
        display_label = DISEASE_TRANSLATIONS[plant_type].get(class_label, class_label)

        response = {
            "predicted_class": predicted_class,
            "probabilities": convert_numpy_types(probabilities.tolist()),
            "confidence": confidence,
            "class_label": class_label,
            "display_label": display_label,
            "plant_type": plant_type,
            "model_used": f"{plant_type}_model",
            "image_size": MODEL_TARGET_SIZES[plant_type]
        }

        return jsonify(response)

    except Exception as e:
        print(f"❌ Erreur détection maladie: {e}")
        return jsonify({"error": f"Disease detection failed: {str(e)}"}), 500

@app.route("/detect/smart", methods=["POST"])
def detect_smart():
    """DÉTECTION INTELLIGENTE - 2 ÉTAPES AUTOMATIQUES"""
    print(f"🔍 Détection intelligente démarrée...")

    # Recherche du fichier
    file = None
    for possible_name in ['file', 'image', 'upload', 'picture']:
        if possible_name in request.files:
            file_candidate = request.files[possible_name]
            if file_candidate and file_candidate.filename != '':
                file = file_candidate
                break

    if file is None:
        return jsonify({"error": "No valid file found"}), 400

    try:
        # ÉTAPE 1: Identifier la plante
        print("🌱 Étape 1: Identification de la plante...")
        img_plant = preprocess_plant_image(file)
        plant_preds = plant_model.predict(img_plant)
        plant_class = int(np.argmax(plant_preds, axis=1)[0])
        plant_name = PLANT_LABELS[plant_class]
        plant_confidence = float(np.max(plant_preds[0]))

        print(f"   → Plante identifiée: {plant_name} (confiance: {plant_confidence:.3f})")

        # ÉTAPE 2: Détection maladie avec le bon modèle
        plant_type_map = {0: 'arachide', 1: 'oignon', 2: 'riz'}
        plant_type = plant_type_map[plant_class]

        print(f"🌿 Étape 2: Détection maladie avec modèle {plant_type}...")

        if plant_type not in models:
            return jsonify({"error": f"Modèle non disponible pour {plant_type}"}), 400

        # Réutiliser le fichier pour la détection maladie
        file.seek(0)

        # Prétraitement adapté au modèle spécifique
        img_disease = preprocess_disease_image(file, plant_type)

        # Vérification shape avant inference
        expected_shape = tuple(input_details[plant_type][0]['shape'])
        if img_disease.shape != expected_shape:
            return jsonify({
                "error": f"Shape mismatch. Attendu: {expected_shape}, Reçu: {img_disease.shape}",
                "plant_type": plant_type
            }), 400

        # Inference maladie
        disease_class, disease_confidence, disease_probs = predict_with_model(
            models[plant_type], img_disease,
            input_details[plant_type],
            output_details[plant_type]
        )

        # NOMS EXACTS DES CLASSES
        disease_label = DISEASE_LABELS[plant_type][disease_class]
        display_label = DISEASE_TRANSLATIONS[plant_type].get(disease_label, disease_label)

        # Classe globale (0-8) pour la compatibilité
        global_class = plant_class * 3 + disease_class

        print(f"   → Maladie détectée: {disease_label} (confiance: {disease_confidence:.3f})")
        print(f"   → Résultat final: {display_label}")
        print(f"   → Modèle utilisé: {plant_type} - Taille: {MODEL_TARGET_SIZES[plant_type]}")

        response = {
            "success": True,
            "predicted_class": global_class,
            "confidence": disease_confidence,
            "class_label": disease_label,
            "display_label": display_label,
            "plant_detected": plant_name,
            "disease_detected": disease_label,
            "plant_confidence": plant_confidence,
            "probabilities": convert_numpy_types(disease_probs.tolist()),
            "metadata": {
                "plant_class": plant_class,
                "disease_class": disease_class,
                "global_class": global_class,
                "plant_type": plant_type,
                "model_used": f"{plant_type}_model",
                "image_size": MODEL_TARGET_SIZES[plant_type]
            }
        }

        return jsonify(response)

    except Exception as e:
        print(f"❌ Erreur détection intelligente: {e}")
        traceback.print_exc()
        return jsonify({"error": f"Smart detection failed: {str(e)}"}), 500

@app.route("/health", methods=["GET"])
def health_check():
    response = {
        "status": "healthy",
        "models_loaded": list(models.keys()),
        "model_files": {
            "arachide": "arachide_disease_model_trained.tflite",
            "oignon": "disease_model_retrained.tflite",
            "riz": "riz_disease_model_trained.tflite",
            "plant_classification": "mycnnmodel.keras"
        },
        "model_sizes": {k: list(v) for k, v in MODEL_TARGET_SIZES.items()},
        "plant_labels": PLANT_LABELS,
        "disease_labels": DISEASE_LABELS,
        "available_endpoints": {
            "POST /detect/plant": "Plant classification",
            "POST /detect/disease": "Disease detection (specify plant_type)",
            "POST /detect/smart": "Smart detection (auto plant + disease)",
            "GET /health": "Health check"
        }
    }
    return jsonify(response)

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Flask ML Server - Multi-Cultures",
        "available_plants": ["arachide", "oignon", "riz"],
        "model_configuration": {
            "arachide": "arachide_disease_model_trained.tflite",
            "oignon": "disease_model_retrained.tflite",
            "riz": "riz_disease_model_trained.tflite",
            "plant_classifier": "mycnnmodel.keras"
        },
        "example_usage": {
            "plant_classification": "POST /detect/plant with 'image' file",
            "disease_detection": "POST /detect/disease with 'image' file and 'plant_type' form data",
            "smart_detection": "POST /detect/smart with 'file' or 'image' file"
        }
    })

if __name__ == "__main__":
    print("=== SERVEUR MULTI-CULTURES DÉMARRÉ ===")
    print("🌿 Plantes supportées: Arachide, Oignon, Riz")
    print("📁 Modèles chargés:")
    print("   • Classification plantes: mycnnmodel.keras")
    print("   • Arachide: arachide_disease_model_trained.tflite")
    print("   • Oignon: disease_model_retrained.tflite")
    print("   • Riz: riz_disease_model_trained.tflite")
    print("")
    print("📡 Endpoints disponibles:")
    print("   POST /detect/plant     - Classification plante")
    print("   POST /detect/disease   - Détection maladie (spécifier plant_type)")
    print("   POST /detect/smart     - Détection intelligente auto")
    print("   GET  /health          - Statut des modèles")
    print("")
    print("🔍 Noms de classes exacts:")
    for plant, labels in DISEASE_LABELS.items():
        print(f"   {plant}: {labels}")

    app.run(host="0.0.0.0", port=5000, debug=True)