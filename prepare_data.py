# prepare_data.py
import os
import shutil
import random

def prepare_dataset(source_dir, output_dir, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    """
    Prépare le dataset en train/val/test sans scikit-learn
    """
    classes = ['Alternaria', 'Healthy', 'Virosis']

    for class_name in classes:
        class_path = os.path.join(source_dir, class_name)

        if not os.path.exists(class_path):
            print(f"⚠️  Dossier {class_path} non trouvé, création...")
            os.makedirs(class_path, exist_ok=True)
            continue

        images = [f for f in os.listdir(class_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
        print(f"📁 {class_name}: {len(images)} images")

        if len(images) == 0:
            print(f"❌ Aucune image dans {class_name}, passez à la classe suivante")
            continue

        # Mélanger les images
        random.shuffle(images)

        # Calcul des tailles
        total = len(images)
        train_count = int(total * train_ratio)
        val_count = int(total * val_ratio)

        # Séparation manuelle
        train_files = images[:train_count]
        val_files = images[train_count:train_count + val_count]
        test_files = images[train_count + val_count:]

        # Création des dossiers
        for split in ['train', 'val', 'test']:
            split_dir = os.path.join(output_dir, split, class_name)
            os.makedirs(split_dir, exist_ok=True)

        # Copie des fichiers
        for file in train_files:
            src = os.path.join(class_path, file)
            dst = os.path.join(output_dir, 'train', class_name, file)
            shutil.copy2(src, dst)

        for file in val_files:
            src = os.path.join(class_path, file)
            dst = os.path.join(output_dir, 'val', class_name, file)
            shutil.copy2(src, dst)

        for file in test_files:
            src = os.path.join(class_path, file)
            dst = os.path.join(output_dir, 'test', class_name, file)
            shutil.copy2(src, dst)

        print(f"✅ {class_name}: Train={len(train_files)}, Val={len(val_files)}, Test={len(test_files)}")

def create_sample_data():
    """
    Crée une structure de dossiers exemple si aucun données n'existe
    """
    base_dir = "data"
    raw_dir = os.path.join(base_dir, "raw_disease")
    output_dir = os.path.join(base_dir, "disease")

    classes = ['Alternaria', 'Healthy', 'Virosis']

    # Création des dossiers
    for class_name in classes:
        os.makedirs(os.path.join(raw_dir, class_name), exist_ok=True)

    print("📁 Structure créée. Ajoutez vos images dans:")
    for class_name in classes:
        print(f"   data/raw_disease/{class_name}/")

if __name__ == "__main__":
    source_dir = "data/raw_disease"
    output_dir = "data/disease"

    # Vérifier si le dossier source existe
    if not os.path.exists(source_dir):
        print("❌ Dossier source non trouvé. Création de la structure...")
        create_sample_data()
    else:
        print("📦 Préparation des données...")
        prepare_dataset(source_dir, output_dir)
        print("🎉 Préparation terminée!")