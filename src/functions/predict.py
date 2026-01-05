"""
    Nom du fichier  : predict.py
    Description     : Script d'inférence pour la classification de mouvements de boxe.
                      Exécute le pipeline complet (Vidéo -> Image Spectrale -> Inférence CNN)
                      sur un fichier vidéo unique.
"""

import os
import sys
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# Importation des modules locaux pour le pré-traitement
import flux_to_mediapipe_to_csv
import normalize_csv
import reogarnize_csv
import csv_to_image



# Chemin vers les poids du modèle entraîné
MODEL_PATH = "boxe_model_vrai_86acc.pth" 

# Chemin vers la vidéo cible pour l'inférence
VIDEO_PATH = "1.mp4"

# Définition des labels de classe
# Doit correspondre strictement à l'ordre alphabétique des dossiers d'entraînement
CLASS_NAMES = [
    "cross_up",
    "jab_up",
    "left_hook_up",
    "left_uppercut_up",
    "right_hook_up",
    "right_uppercut_up"
]

def predict_single_video(video_path):
    """
    Orchestre le processus de prédiction :
    1. Transformation de la vidéo en image représentative (Série temporelle).
    2. Chargement du modèle ResNet18 et des poids.
    3. Passage avant (Forward pass) pour obtenir la classification.
    """
    print(f"Initialisation de l'analyse pour : {os.path.basename(video_path)}")
    
    # Définition des chemins pour les artefacts temporaires
    base_filename = "temp_predict"
    csv_raw = f"{base_filename}.csv"
    csv_norm = f"{base_filename}_norm.csv"
    csv_reorg = f"{base_filename}_reorg.csv"
    png_out = f"{base_filename}.png"

    # --- PHASE 1 : PIPELINE ETL (EXTRACTION & TRANSFORMATION) ---
    try:
        # Extraction des landmarks via MediaPipe
        flux_to_mediapipe_to_csv.flux_to_mediapipe_to_csv(video_path, csv_raw)
        if not os.path.exists(csv_raw):
            print("Erreur : Aucun landmark détecté dans la vidéo (Extraction MediaPipe échouée).")
            return

        # Normalisation des données squelettiques
        normalize_csv.normalize_csv(csv_raw, csv_norm)
        
        # Réorganisation des axes pour la projection
        reogarnize_csv.reorganize_csv(csv_norm, csv_reorg)
        
        # Génération de l'image (Spectrogramme/Graphique)
        csv_to_image.csv_to_image(csv_reorg, png_out)
        
    except Exception as e:
        print(f"Exception critique durant le pré-traitement : {e}")
        return

    # Vérification de la présence de l'image d'entrée pour le modèle
    if not os.path.exists(png_out):
        print("Erreur : L'image d'entrée pour le modèle n'a pas pu être générée.")
        return

    # Prétraitement de l'image 
    image = Image.open(png_out).convert('RGB')
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)), # Redimensionnement standard ResNet
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) # Normalisation ImageNet
    ])
    
    # Ajout de la dimension de batch (B, C, H, W) -> (1, 3, 224, 224)
    input_tensor = preprocess(image).unsqueeze(0) 

    # Configuration du dispositif de calcul (GPU/CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Reconstruction de l'architecture du modèle
    # Nécessaire pour charger le dictionnaire d'états (state_dict)
    model = models.resnet18(weights=None) 
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    
    # Chargement des poids entraînés
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("Modèle chargé avec succès.")
    except FileNotFoundError:
        print(f"Erreur fatale : Fichier modèle introuvable à l'emplacement {MODEL_PATH}")
        return

    # Passage du modèle en mode évaluation (désactive Dropout, BatchNorm, etc.)
    model = model.to(device)
    model.eval()

    # Exécution de l'inférence
    input_tensor = input_tensor.to(device)
    with torch.no_grad():
        outputs = model(input_tensor)
        # Application de Softmax pour obtenir des probabilités
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        score, predicted = torch.max(probabilities, 1)

    # Interprétation des résultats
    class_idx = predicted.item()
    confidence = score.item()
    predicted_label = CLASS_NAMES[class_idx].upper()
    
    print(f"Prédiction : {predicted_label}")
    print(f"Indice de confiance : {confidence*100:.2f}%")

    # Nettoyage es fichiers temporaires
    for f in [csv_raw, csv_norm, csv_reorg, png_out]:
        if os.path.exists(f):
            os.remove(f)

if __name__ == "__main__":
    predict_single_video(VIDEO_PATH)