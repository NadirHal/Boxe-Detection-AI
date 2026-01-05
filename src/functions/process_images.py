"""
    Nom du fichier  : process_images.py
    Description     : Pipeline ETL (Extract, Transform, Load) pour le traitement des données vidéo.
                      Gère l'extraction MediaPipe, la normalisation, l'augmentation des données
                      et la répartition rigoureuse entre les jeux d'entraînement et de validation.
"""

import os
import shutil
import random
import pandas as pd
import numpy as np

# Importation des modules du pipeline de traitement
import flux_to_mediapipe_to_csv
import normalize_csv
import csv_to_image
import reogarnize_csv 

# Configuration globale et constantes
DOSSIERS_CLASSES = [
    "cross_down", "cross_up", "jab_down", "jab_up",
    "left_hook_down", "left_hook_up", "left_uppercut_down",
    "left_uppercut_up", "right_hook_down", "right_hook_up",
    "right_uppercut_down", "right_uppercut_up"
]

# Définition des chemins relatifs
PATH_MP4 = "./src/data/dataset_mp4"
PATH_CSV = "./src/data/dataset_csv"
PATH_CSV_NORM = "./src/data/dataset_csv_normalized"
PATH_CSV_REORG = "./src/data/dataset_csv_reorganized"
PATH_PNG = "./src/data/dataset_png"
PATH_TRAIN_VAL = "./src/data/dataset_train-val"

def apply_augmentation(csv_path, output_csv_path, noise_level=0.02, time_shift_range=5):
    """
    Applique une augmentation de données stochastique sur les séries temporelles.
    Génère de nouvelles variations via injection de bruit et décalage temporel.
    """
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        # Gestion des fichiers corrompus ou vides
        return

    if df.empty:
        return

    # Injection de bruit gaussien sur les coordonnées spatiales
    noise = np.random.normal(0, noise_level, size=(len(df), 3))
    df[['x', 'y', 'z']] = df[['x', 'y', 'z']] + noise

    # Application d'un décalage temporel aléatoire (Time Shifting)
    shift = np.random.randint(-time_shift_range, time_shift_range)
    frames = sorted(df['frame_number'].unique())
    
    # Le décalage nécessite une séquence d'une longueur minimale
    if len(frames) > 10: 
        if shift > 0:
            frames_to_keep = frames[shift:]
            df = df[df['frame_number'].isin(frames_to_keep)]
        elif shift < 0:
            frames_to_keep = frames[:shift]
            df = df[df['frame_number'].isin(frames_to_keep)]
            
    df.to_csv(output_csv_path, index=False)


def generer_images_pour_classe(classe_traite):
    """
    Exécute le pipeline de transformation complet pour une classe spécifique :
    Extraction -> Normalisation -> Augmentation -> Génération d'image.
    """
    chemin_du_dossier = os.path.join(PATH_MP4, classe_traite)
    print(f"Traitement de la classe : {classe_traite}")

    if not os.path.exists(chemin_du_dossier):
        return

    elements = os.listdir(chemin_du_dossier)
    count_ok = 0

    for element in elements:
        chemin_complet = os.path.join(chemin_du_dossier, element)

        # Vérification de la validité du fichier source
        if os.path.isfile(chemin_complet) and not element.startswith("."):
            base_name = element[:-4]
            
            # Extraction des landmarks via le module MediaPipe
            csv_raw = os.path.join(PATH_CSV, classe_traite, f"{base_name}.csv")
            flux_to_mediapipe_to_csv.flux_to_mediapipe_to_csv(chemin_complet, csv_raw)

            if not os.path.exists(csv_raw):
                continue

            # Normalisation des coordonnées squelettiques
            csv_norm = os.path.join(PATH_CSV_NORM, classe_traite, f"{base_name}.csv")
            normalize_csv.normalize_csv(csv_raw, csv_norm)
            
            if not os.path.exists(csv_norm):
                continue

            # Boucle de génération des variations (Original + Augmentées)
            nb_variations = 10
            
            for i in range(nb_variations):
                suffix = "" if i == 0 else f"_aug_{i}"
                
                csv_variant = os.path.join(PATH_CSV_REORG, classe_traite, f"{base_name}{suffix}.csv")
                png_out = os.path.join(PATH_PNG, classe_traite, f"{base_name}{suffix}.png")
                
                # Évitement du recalcul si le fichier cible existe déjà
                if os.path.exists(png_out): 
                    continue 

                if i == 0:
                    # Traitement de la séquence originale
                    reogarnize_csv.reorganize_csv(csv_norm, csv_variant)
                else:
                    # Traitement des séquences augmentées
                    csv_temp_aug = f"temp_aug_{base_name}.csv"
                    apply_augmentation(csv_norm, csv_temp_aug, noise_level=0.015, time_shift_range=4)
                    
                    if os.path.exists(csv_temp_aug):
                        reogarnize_csv.reorganize_csv(csv_temp_aug, csv_variant)
                        os.remove(csv_temp_aug)
                
                # Transformation finale en représentation graphique
                if os.path.exists(csv_variant):
                    csv_to_image.csv_to_image(csv_variant, png_out)
            
            count_ok += 1
            
    if count_ok > 0:
        print(f" > Traitement terminé pour {classe_traite} : {count_ok} sources traitées.")


def split_dataset_train_val(ratio=0.8):
    """
    Répartit les données en ensembles d'entraînement et de validation.
    Assure l'intégrité des données en groupant par source vidéo pour éviter le Data Leakage.
    """
    print("Démarrage du partitionnement Train/Val...")
    
    # Réinitialisation de l'environnement de destination
    if os.path.exists(PATH_TRAIN_VAL):
        shutil.rmtree(PATH_TRAIN_VAL)
    
    os.makedirs(os.path.join(PATH_TRAIN_VAL, "train"), exist_ok=True)
    os.makedirs(os.path.join(PATH_TRAIN_VAL, "val"), exist_ok=True)

    total_images = 0

    for classe in DOSSIERS_CLASSES:
        src_class_path = os.path.join(PATH_PNG, classe)
        if not os.path.exists(src_class_path):
            continue

        fichiers = [f for f in os.listdir(src_class_path) if f.endswith('.png')]
        
        # Ignorer les classes vides pour préserver l'intégrité du DataLoader
        if not fichiers:
            print(f"   Avertissement : Classe {classe} vide.")
            continue

        # Création des répertoires de classe
        os.makedirs(os.path.join(PATH_TRAIN_VAL, "train", classe), exist_ok=True)
        os.makedirs(os.path.join(PATH_TRAIN_VAL, "val", classe), exist_ok=True)

        # Regroupement logique par identifiant de vidéo source
        groupes_videos = {}
        for f in fichiers:
            if "_aug_" in f:
                base_name = f.split("_aug_")[0]
            else:
                base_name = f[:-4]
            
            if base_name not in groupes_videos:
                groupes_videos[base_name] = []
            groupes_videos[base_name].append(f)

        # Mélange aléatoire des identifiants vidéo
        noms_videos = list(groupes_videos.keys())
        random.shuffle(noms_videos)

        # Détermination de l'indice de coupure
        split_idx = int(len(noms_videos) * ratio)
        train_videos = noms_videos[:split_idx]
        val_videos = noms_videos[split_idx:]

        # Transfert des fichiers vers le jeu d'entraînement
        count_train = 0
        for vid in train_videos:
            for img in groupes_videos[vid]:
                shutil.copy2(os.path.join(src_class_path, img), os.path.join(PATH_TRAIN_VAL, "train", classe, img))
                count_train += 1
        
        # Transfert des fichiers vers le jeu de validation
        count_val = 0
        for vid in val_videos:
            for img in groupes_videos[vid]:
                shutil.copy2(os.path.join(src_class_path, img), os.path.join(PATH_TRAIN_VAL, "val", classe, img))
                count_val += 1

        total_images += count_train + count_val
        print(f"   {classe}: {count_train} (Train) / {count_val} (Val)")

    print(f"Partitionnement terminé. Total images : {total_images}")


# Point d'entrée du script
if __name__ == "__main__":
    print("Initialisation du pipeline de traitement de données.")

    # Vérification et création de l'arborescence nécessaire
    print("Vérification de la structure des dossiers...")
    for p in [PATH_CSV, PATH_CSV_NORM, PATH_CSV_REORG, PATH_PNG]:
        for d in DOSSIERS_CLASSES:
            os.makedirs(os.path.join(p, d), exist_ok=True)

    # Exécution de la génération de données
    print("Lancement de la génération et de l'augmentation...")
    for dossier in DOSSIERS_CLASSES:
        generer_images_pour_classe(dossier)
    
    # Exécution du partitionnement final
    print("Lancement de la répartition Train/Validation...")
    split_dataset_train_val()
    
    print("Script terminé avec succès.")