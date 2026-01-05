"""
    Nom du fichier  : normalize_csv.py
    Description     : Script de normalisation des données CSV pour l'analyse de mouvements de boxe.
                      Utilise la largeur des épaules comme facteur d'échelle pour plus de stabilité
                      face à la garde (gants devant le visage).
"""

import pandas as pd
from math import sqrt

def normalize_csv(input_path: str, outpout_path: str):
    # Chargement du fichier CSV source contenant les données brutes MediaPipe
    try:
        df = pd.read_csv(input_path)
    except pd.errors.EmptyDataError:
        print(f"Avertissement : Le fichier est vide et sera ignoré -> {input_path}")
        return

    if df.empty:
        return

    # Initialisation de la structure de données pour le fichier normalisé
    output = {
        "frame_number": [],
        "landmark_id": [],
        "x": [],
        "y": [],
        "z": []
    }

    # Identification des frames uniques pour le traitement séquentiel
    frames = sorted(df["frame_number"].unique())
    
    largeur_epaules = 0
    
    for frame in frames:
        # Isolation des données de la frame courante
        df_frame = df[df["frame_number"] == frame]

        # Définition du point de référence (Origine du repère)
        # Le nez (Landmark 0) reste un bon point central pour la tête du boxeur
        ref_point = df_frame.loc[df_frame["landmark_id"] == 0]
        
        # Si le point de référence est absent (ex: tête hors champ), la frame est ignorée
        if ref_point.empty:
            continue
            
        x_ref = ref_point["x"].item()
        y_ref = ref_point["y"].item()
        z_ref = ref_point["z"].item()

        # Calcul du facteur d'échelle basé sur la carrure (Épaules)
        # Landmark 11 : Épaule gauche / Landmark 12 : Épaule droite
        # Ce calcul est effectué une seule fois pour figer l'échelle du boxeur
        if largeur_epaules == 0:
            shoulder_l = df_frame.loc[df_frame["landmark_id"] == 11]
            shoulder_r = df_frame.loc[df_frame["landmark_id"] == 12]
            
            if not shoulder_l.empty and not shoulder_r.empty:
                diff_x = shoulder_l["x"].item() - shoulder_r["x"].item()
                diff_y = shoulder_l["y"].item() - shoulder_r["y"].item()
                diff_z = shoulder_l["z"].item() - shoulder_r["z"].item()
                
                largeur_epaules = sqrt(diff_x**2 + diff_y**2 + diff_z**2)

        # Si la carrure n'a pas encore pu être déterminée, la normalisation est impossible
        if largeur_epaules == 0:
            continue

        # Application de la normalisation sur l'ensemble des points squelettiques
        for _, row in df_frame.iterrows():
            # Translation : Centrage par rapport au nez
            norm_x = row["x"] - x_ref
            norm_y = row["y"] - y_ref
            norm_z = row["z"] - z_ref
            
            # Mise à l'échelle : Division par la largeur des épaules
            # Permet de rendre le modèle invariant à la distance de la caméra
            norm_x /= largeur_epaules
            norm_y /= largeur_epaules
            norm_z /= largeur_epaules

            # Enregistrement des coordonnées normalisées
            output["frame_number"].append(frame)
            output["landmark_id"].append(row["landmark_id"])
            output["x"].append(norm_x)
            output["y"].append(norm_y)
            output["z"].append(norm_z)

    # Exportation des données traitées vers le fichier de sortie
    if output["frame_number"]:
        outpout_df = pd.DataFrame(output)
        outpout_df.to_csv(outpout_path, index=False)
    else:
        print(f"Avertissement : Normalisation impossible (données insuffisantes) pour {input_path}")