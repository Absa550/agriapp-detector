# create_riz_structure_SEPARATE.py
import os

def create_riz_structure():
    print("📁 Création de la structure SÉPARÉE pour le RIZ...")

    # STRUCTURE SÉPARÉE pour le riz
    base_dir = "datasets/riz_diseases"

    # Dossiers à créer
    folders = [
        "train/BrownSpot",
        "train/Healthy",
        "train/LeafBlast",
        "val/BrownSpot",
        "val/Healthy",
        "val/LeafBlast"
    ]

    # Créer les dossiers
    for folder in folders:
        full_path = os.path.join(base_dir, folder)
        os.makedirs(full_path, exist_ok=True)
        print(f"✅ Créé: {full_path}")

    print(f"\n🎯 STRUCTURE RIZ CRÉÉE!")
    print(f"📁 Dossier principal: {base_dir}")
    print("\n📝 Instructions:")
    print("1. Placez vos images de riz avec taches brunes dans: datasets/riz_diseases/train/BrownSpot/")
    print("2. Placez vos images de riz sain dans: datasets/riz_diseases/train/Healthy/")
    print("3. Placez vos images de riz avec blast dans: datasets/riz_diseases/train/LeafBlast/")
    print("4. Faites de même pour les dossiers val/")

if __name__ == "__main__":
    create_riz_structure()