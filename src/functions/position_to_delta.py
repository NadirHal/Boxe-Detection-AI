"""
    Nom du fichier  : position_to_delta
    Auteur          : BOYER Roman
    Corps           : Polytech Sorbonne - Sorbonne Université
    Date de création: 08/12/2025
    Dernière modif  : 12/12/2025
    Description     : 
        - Recupère un CSV avec les positions de chaque landmarks, et calcule le delta entre 
        la frame t et t+1, et sauvegarde dans un nouveau csv.
"""

import pandas as pd

def position_to_delta(input_path: str, outpout_path: str):
    # Charger le CSV original
    df = pd.read_csv(input_path)

    # S’assurer de l'ordre correct
    df = df.sort_values(by=["landmark_id", "frame_number"])

    # Calcul des déplacements
    df["dx"] = df.groupby("landmark_id")["x"].diff().fillna(0)
    df["dy"] = df.groupby("landmark_id")["y"].diff().fillna(0)
    df["dz"] = df.groupby("landmark_id")["z"].diff().fillna(0)

    # Ne garder que l’essentiel : frame, landmark, déplacements
    df_out = df[["frame_number", "landmark_id", "dx", "dy", "dz"]]

    df_out = df_out.rename(columns={
        "dx": "x",
        "dy": "y",
        "dz": "z"
    })

    df_out = df_out.sort_values(by=["landmark_id", "frame_number"])

    # Sauvegarde
    df_out.to_csv(outpout_path, index=False)

    print("CSV des déplacements créé : pose_landmarks_displacements.csv")
