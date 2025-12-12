"""
    Nom du fichier  : normalize_csv
    Auteur          : FERRARI Simon
    Corps           : Polytech Sorbonne - Sorbonne Université
    Date de création: 12/12/2025
    Dernière modif  : 12/12/2025
    Description     : 
        Récupère un fichier csv de coordonnées MediPipe afin de les normalisés,
        en mettant le nez en (0, 0, 0) et en ajustant la taille par rapport à 
        la distance entre les hanches ou les épaules (translation + normalisation)
"""

import pandas as pd
from math import sqrt


def normalize_csv(input_path: str, outpout_path: str):
    df = pd.read_csv(input_path)

    output = {
        "frame_number": [],
        "landmark_id": [],
        "x": [],
        "y": [],
        "z": []
    }

    distance_yeux = 0

    for frame in range(9):
        # selectionner les lignes pour la bonne frame
        df1 = df[df["frame_number"] == frame]

        # récuperer la distance entre les deux yeux pour mettre a la bonne taille le squelette (q'une seule fois du coup)
        if frame == 0:
            x_yeux = df1.loc[df1["landmark_id"] == 2, "x"].item() - df1.loc[df1["landmark_id"] == 5, "x"].item()
            y_yeux = df1.loc[df1["landmark_id"] == 2, "y"].item() - df1.loc[df1["landmark_id"] == 5, "y"].item()
            z_yeux = df1.loc[df1["landmark_id"] == 2, "z"].item() - df1.loc[df1["landmark_id"] == 5, "z"].item()
            distance_yeux = sqrt(x_yeux**2+y_yeux**2+z_yeux**2)
            print("distance entre les yeux : ", distance_yeux)

        # récuperer les coordonnées de références du nez
        x_ref, y_ref, z_ref = df1.loc[df1["landmark_id"] == 0, "x"].item(), df1.loc[df1["landmark_id"] == 0, "y"].item(), df1.loc[df1["landmark_id"] == 0, "z"].item()

        for landmark in range(33):
            new_x = df1.loc[df1["landmark_id"] == landmark, "x"].item()
            new_y = df1.loc[df1["landmark_id"] == landmark, "y"].item()
            new_z = df1.loc[df1["landmark_id"] == landmark, "z"].item()
            # translation
            new_x -= x_ref
            new_y -= y_ref
            new_z -= z_ref
            #normalisation
            new_x /= distance_yeux
            new_y /= distance_yeux
            new_z /= distance_yeux

            output["frame_number"].append(frame)
            output["landmark_id"].append(landmark)
            output["x"].append(new_x)
            output["y"].append(new_y)
            output["z"].append(new_z)

    outpout_df = pd.DataFrame(output)
    outpout_df.to_csv(outpout_path, index=False)

    print("csv translaté et normalisé")


