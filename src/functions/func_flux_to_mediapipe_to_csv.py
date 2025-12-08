# Importation des librairies
import mediapipe as mp
import cv2
import pandas as pd
import os
import sys

# Instanciation de l'outil de dessin et du modèle
mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

def process_video_to_csv(input_path, output_path):
    """
    Traite un fichier MP4 avec MediaPipe Holistic et enregistre les landmarks dans un fichier CSV.
    """
    
    print(f"Début du traitement de : {input_path}")
    
    # Source de la vidéo
    cap = cv2.VideoCapture(input_path)
    
    # Vérification de la bonne ouverture de la vidéo
    if not cap.isOpened():
        print(f"❌ ERREUR : Impossible d'ouvrir le fichier vidéo : {input_path}")
        return False

    # Instanciation du tableau dans lequel les données seront sauvegardées
    columns = ["frame_number", "landmark_id", "x", "y", "z", "visibility"]
    # Initialisation de la liste pour les données (plus efficace que d'ajouter des lignes à un DataFrame)
    data_rows = []
    
    frame_number = 0

    # On charge le modèle
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()

            if not ret or frame is None:
                # Fin de la vidéo ou frame illisible
                break

            # MediaPipe ne lit que du RGB, on fait donc la conversion
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # On applique le modèle sur l'image RGB
            results = holistic.process(image)

            # Insertion dans la liste de données
            if results.pose_landmarks:
                for idx, landmark in enumerate(results.pose_landmarks.landmark):
                    data_rows.append({
                        "frame_number": frame_number,
                        "landmark_id": idx,
                        "x": landmark.x,
                        "y": landmark.y,
                        "z": landmark.z,
                        "visibility": landmark.visibility
                    })

            # On passe à la frame d'après
            frame_number += 1

    # On libère les ressources
    cap.release()
    cv2.destroyAllWindows()
    
    # Sauvegarde du CSV
    if data_rows:
        df = pd.DataFrame(data_rows, columns=columns)
        df.to_csv(output_path, index=False)
        print(f"✅ Terminé : {frame_number} images traitées.")
        print(f"CSV créé avec succès : {output_path}")
        return True
    else:
        print(f"⚠️ AVERTISSEMENT : Aucune donnée de landmark enregistrée pour {input_path}.")
        return False


# --- Point d'entrée du script (pour l'appel depuis le script d'automatisation) ---

if __name__ == "__main__":
    # Ce bloc permet d'appeler le script directement : python convert_mp4_to_csv.py input.mp4 output.csv
    
    if len(sys.argv) < 3:
        print("Usage: python convert_mp4_to_csv.py <input_mp4_path> <output_csv_path>")
        sys.exit(1)
        
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    # Exécuter la fonction
    process_video_to_csv(input_file, output_file)