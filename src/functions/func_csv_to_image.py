"""
Script modifié : convert_csv_to_png.py
Description : Prend un chemin de fichier CSV et un chemin de fichier PNG en arguments, 
              puis exécute la transformation des landmarks en image.
"""
import pandas as pd
import numpy as np
import cv2
from scipy import interpolate
import sys
import os

def process_csv_to_png(input_path, output_path):
    """
    Charge les données d'un CSV, les transforme en une image de 244x244, et la sauvegarde en PNG.
    """
    
    print(f"Début du traitement de : {input_path}")
    
    try:
        # -------------------------------------------------------
        # 1. Charger le CSV
        # -------------------------------------------------------
        df = pd.read_csv(input_path)

        # Si le DataFrame est vide après chargement, on arrête
        if df.empty:
            print(f"⚠️ AVERTISSEMENT : Le fichier CSV est vide : {input_path}")
            return False

        # On prend ces paramètres pour gérer la taille de l'image
        n_frames = df["frame_number"].max() + 1
        # MediaPipe Pose a 33 landmarks
        n_landmarks = 33 
        
        # Le redimensionnement final est à 244x244, donc l'image intermédiaire (landmarks x frames) peut être grande.
        # Matrice brute : (landmarks, frames, 3)
        A = np.full((n_landmarks, n_frames, 3), np.nan, dtype=np.float32)

        # -------------------------------------------------------
        # 2. Remplir la matrice (x,y,z uniquement)
        # -------------------------------------------------------
        for _, row in df.iterrows():
            f = int(row["frame_number"])
            l = int(row["landmark_id"])
            if l < n_landmarks:
                A[l, f, 0] = row["x"]
                A[l, f, 1] = row["y"]
                A[l, f, 2] = row["z"]

        # -------------------------------------------------------
        # 3. Interpolation des trous
        # -------------------------------------------------------
        for l in range(n_landmarks):
            for c in range(3):
                series = A[l, :, c]
                nan_mask = np.isnan(series)

                if nan_mask.all():
                    # Remplir par zéro si toute la colonne est manquante
                    A[l, :, c] = 0.0
                    continue

                if nan_mask.any():
                    x = np.arange(n_frames)
                    x_good = x[~nan_mask]
                    y_good = series[~nan_mask]

                    # Interpolation linéaire pour remplir les valeurs manquantes
                    f_interp = interpolate.interp1d(
                        x_good, y_good,
                        fill_value=(y_good[0], y_good[-1]), # Utilise la première/dernière valeur pour extrapoler
                        bounds_error=False
                    )
                    A[l, :, c] = f_interp(x)

        # -------------------------------------------------------
        # 4. Normalisation 0-255
        # -------------------------------------------------------
        minv = np.min(A)
        maxv = np.max(A)
        # Éviter la division par zéro si minv=maxv
        epsilon = 1e-9 
        A_norm = (A - minv) / (maxv - minv + epsilon)
        A_norm = np.clip(A_norm, 0, 1)
        
        # Convertir en entiers 8-bit (0-255) pour l'image
        img = (A_norm * 255).astype(np.uint8)  # (H=L, W=T, 3)

        # -------------------------------------------------------
        # 5. Resize à 244×244 (Correction : votre script original utilisait 244x244)
        # -------------------------------------------------------
        # Note : Le format de cv2.resize est (width, height) ou (cols, rows)
        img_resized = cv2.resize(img, (244, 244), interpolation=cv2.INTER_LINEAR)

        # -------------------------------------------------------
        # 6. Sauvegarde
        # -------------------------------------------------------
        cv2.imwrite(output_path, img_resized)

        print(f"✅ Image générée avec succès : {output_path}")
        return True
        
    except FileNotFoundError:
        print(f"❌ ERREUR : Le fichier d'entrée n'a pas été trouvé : {input_path}")
        return False
    except Exception as e:
        print(f"❌ ERREUR inattendue lors du traitement de {input_path}: {e}")
        return False

# --- Point d'entrée du script ---

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python convert_csv_to_png.py <input_csv_path> <output_png_path>")
        sys.exit(1)
        
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    # Exécuter la fonction
    process_csv_to_png(input_file, output_file)