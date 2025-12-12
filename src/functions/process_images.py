"""
    Nom du fichier  : process_images.py
    Auteur          : FERRARI Simon
    Corps           : Polytech Sorbonne - Sorbonne Université
    Date de création: 12/12/2025
    Dernière modif  : 12/12/2025
    Description     : 
        - combine toutes les fonctions, parcours les fichiers mp4 et créer les csv etc jusqu'aux images,
        qui serviront a entrainer le modèle.
"""

import os
import flux_to_mediapipe_to_csv
import normalize_csv
import csv_to_image
import position_to_delta
import reogarnize_csv 

def lister_fichiers_dans_dossier(classe_traite):
    chemin_du_dossier = "./src/data/dataset_mp4/" + classe_traite
    print(f"--- Parcours du dossier : {chemin_du_dossier} ---")

    try:
        # os.listdir() retourne une liste de tous les fichiers et dossiers
        # contenus dans le chemin spécifié.
        elements = os.listdir(chemin_du_dossier)

        # On itère sur chaque élément trouvé
        for element in elements:
            # os.path.join() crée le chemin complet (nécessaire pour vérifier si c'est un fichier)
            chemin_complet = os.path.join(chemin_du_dossier, element)

            # os.path.isfile() vérifie si l'élément est un fichier (et non un sous-dossier)
            # on verifie aussi que c'est pas un fichier .gitkeep
            if os.path.isfile(chemin_complet) and element[0] != ".":
                print(f"Fichier trouvé : {element}")
                
                # on crée un premier csv
                # on garde pas le .mp4, donc les 4 dernier charactères
                outpout_csv = "./src/data/dataset_csv/" + classe_traite + "/" + element[:-4] + ".csv"
                print("Traitement video")
                flux_to_mediapipe_to_csv.flux_to_mediapipe_to_csv(chemin_complet, outpout_csv)

                # on crée un deuxieme csv qui est normalisé
                outpout_csv_normalized = "./src/data/dataset_csv_normalized/" + classe_traite + "/" + element[:-4] + ".csv"
                print("Normalisation du csv")
                normalize_csv.normalize_csv(outpout_csv, outpout_csv_normalized)

                # troisieme CSV pour les delta
                #outpout_csv_delta = "./src/data/dataset_csv_delta/" + classe_traite + "/" + element[:-4] + ".csv"
                #print("Calcul des delta")
                #position_to_delta.position_to_delta(outpout_csv_normalized, outpout_csv_delta)

                #reorganisation du CSV
                oupout_csv_reorg = "./src/data/dataset_csv_reorganized/" + classe_traite + "/" + element[:-4] + ".csv"
                reogarnize_csv.reorganize_csv(outpout_csv_normalized, oupout_csv_reorg)

                # on crée l'image
                outpout_png = "./src/data/dataset_png/" + classe_traite + "/" + element[:-4] + ".png"
                print("Creation de l'image")
                csv_to_image.csv_to_image(oupout_csv_reorg, outpout_png)

    except FileNotFoundError:
        print(f"Erreur : Le chemin spécifié '{chemin_du_dossier}' n'existe pas.")
    except Exception as e:
        print(f"Une erreur s'est produite : {e}")


# --- Exemple d'utilisation (à adapter) ---
# Remplacez ce chemin par le chemin réel de votre dossier contenant les CSV
# chemin_a_analyser = "/chemin/vers/votre/dossier/de_csv"
# lister_fichiers_dans_dossier(chemin_a_analyser)

# classe à parcourir
dossiers = [
    "cross_down",
    "cross_up",
    "jab_down",
    "jab_up",
    "left_hook_down",
    "left_hook_up",
    "left_uppercut_down",
    "left_uppercut_up",
    "right_hook_down",
    "right_hook_up",
    "right_uppercut_down",
    "right_uppercut_up"
]

for dossier in dossiers:
    lister_fichiers_dans_dossier(dossier)
    print()
    print("Fin de traitement pour", dossier)
    print()