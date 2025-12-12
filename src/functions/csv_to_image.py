"""
    Nom du fichier  : csv_to_png
    Auteur          : BOYER Roman
    Corps           : Polytech Sorbonne - Sorbonne Université
    Date de création: 14/11/2025
    Dernière modif  : 12/12/2025
    Description     : 
        - Récupère le fichier CSV des landmarks
        - Transforme le fichier CSV en image
        - Ordonnée de l'image : landmarks
        - Abcisse de l'image : temps
        - Les paramètres des landmarks X, Y, Z en  deviennent les paramètres des pixels R, G, B
        - Sauvegarde sous format PNG
"""

import pandas as pd
import numpy as np
import cv2
from scipy import interpolate

def csv_to_image(input_path: str, outpout_path: str):

    # -------------------------------------------------------
    # 1. Charger le CSV
    # -------------------------------------------------------
    df = pd.read_csv(input_path)

    # On prend ces paramètres pour gérer la taille de l'image
    n_frames = df["frame_number"].max() + 1
    n_landmarks = 33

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
                A[l, :, c] = 0.0
                continue

            if nan_mask.any():
                x = np.arange(n_frames)
                x_good = x[~nan_mask]
                y_good = series[~nan_mask]

                f_interp = interpolate.interp1d(
                    x_good, y_good,
                    fill_value=(y_good[0], y_good[-1]),
                    bounds_error=False
                )
                A[l, :, c] = f_interp(x)

    # -------------------------------------------------------
    # 4. Normalisation 0-255
    # -------------------------------------------------------
    minv = np.min(A)
    maxv = np.max(A)
    A_norm = (A - minv) / (maxv - minv + 1e-9)
    A_norm = np.clip(A_norm, 0, 1)
    img = (A_norm * 255).astype(np.uint8)  # (H=L, W=T, 3)

    # -------------------------------------------------------
    # 5. Resize à 224×224
    # -------------------------------------------------------
    img_resized = cv2.resize(img, (244, 244), interpolation=cv2.INTER_LINEAR)

    # -------------------------------------------------------
    # 6. Sauvegarde
    # -------------------------------------------------------

    cv2.imwrite(outpout_path, img_resized)

    print("image générée")
