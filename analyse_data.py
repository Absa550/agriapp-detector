# analyze_data.py
import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def analyze_dataset():
    dataset_path = "data/disease"
    splits = ['train', 'val', 'test']
    classes = ['Alternaria', 'Healthy', 'Virosis']

    print("📊 Analyse du dataset:")

    for split in splits:
        print(f"\n🔍 {split.upper()}:")
        split_counts = {}

        for class_name in classes:
            class_path = os.path.join(dataset_path, split, class_name)
            if os.path.exists(class_path):
                count = len([f for f in os.listdir(class_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
                split_counts[class_name] = count
                print(f"   {class_name}: {count} images")
            else:
                print(f"   {class_name}: DOSSIER NON TROUVÉ")

        # Graphique
        if split_counts:
            plt.figure(figsize=(10, 6))
            plt.bar(split_counts.keys(), split_counts.values())
            plt.title(f'Distribution des classes - {split}')
            plt.xlabel('Classes')
            plt.ylabel('Nombre d\'images')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(f'data_analysis_{split}.png')
            plt.show()

def check_image_quality():
    """Vérifie la qualité des images"""
    print("\n🔍 Vérification de la qualité des images...")

    issues = []
    for root, dirs, files in os.walk("data/disease"):
        for file in files:
            if file.endswith(('.jpg', '.jpeg', '.png')):
                file_path = os.path.join(root, file)
                try:
                    with Image.open(file_path) as img:
                        width, height = img.size
                        if width < 100 or height < 100:
                            issues.append(f"Petite image: {file_path} ({width}x{height})")
                except Exception as e:
                    issues.append(f"Image corrompue: {file_path} - {e}")

    if issues:
        print("❌ Problèmes détectés:")
        for issue in issues[:10]:  # Affiche seulement les 10 premiers
            print(f"   {issue}")
    else:
        print("✅ Toutes les images sont valides")

if __name__ == "__main__":
    analyze_dataset()
    check_image_quality()