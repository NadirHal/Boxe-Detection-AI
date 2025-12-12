"""
    Nom du fichier  : flux_to_mediapipe_to_csv
    Auteur          : FERRARI Simon
    Corps           : Polytech Sorbonne - Sorbonne Université
    Date de création: 13/10/2025
    Dernière modif  : 12/12/2025
    Description     : 
        - Récupère un flux par webcam à l'aide d'OpenCV
        - Reconnait le modèle du corps, tête et mains à l'aide de MediaPipe
        - Affiche en direct le modèle
        - Sauvegarde chaque point du modèle dans un fichier CSV, en prenant en compte la donnée temporelle
"""

# Importation des librairies
import mediapipe as mp
import cv2
import pandas as pd

# Instanciation de l'outil de dessin et du modèle
mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

def flux_to_mediapipe_to_csv(input_path: str, outpout_path: str):
    # Source de la vidéo, ici 0 pour la webcam, ou le paff vers le fichier .mp4
    cap = cv2.VideoCapture(input_path)

    #liste pour sauvegarder les landmarks a chaque frame
    all_landmarks_data = []

    # Instanciation du tableau dans lequel les données seront sauvegardées
    columns = ["frame_number", "landmark_id", "x", "y", "z", "visibility"]
    df = pd.DataFrame(columns=columns)

    # Variable pour compter le nombre d'image et le prendre en compte dans le tableau de données
    frame_number = 0

    # On charge le modèle
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        # Tant que la vidéo tourne
        while cap.isOpened():
            # frame prend l'image, ret est un bool pour savoir si la lecture a réussi
            ret, frame = cap.read()

            # Si plus de frame → fin de la vidéo → on arrête proprement
            if not ret or frame is None:
                print("Fin de la vidéo ou frame illisible.")
                break

            # MediaPipe ne lit que du RGB, on fait donc la conversion qu'on stocke dans une variable
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # On applique le modèle sur l'image RGB. Les coordonnées de chaques points sont dans result
            # Remarque : results contient les données pour le visage "complexe", les mains "complexes" et le corps
            # Pour y accèder : results.x_landmarks, avec x : pose, face, left_hand, right_hand
            results = holistic.process(image)
            #print(results.pose_landmarks)

            # Insertion dans le tableau de données
            if results.pose_landmarks:
                for idx, landmark in enumerate(results.pose_landmarks.landmark):
                    all_landmarks_data.append({
                        "frame_number": frame_number,
                        "landmark_id": idx,
                        "x": landmark.x,
                        "y": landmark.y,
                        "z": landmark.z,
                        "visibility": landmark.visibility
                    })

            # Affichage en temps réel
            # OpenCV ne lit que du BGR, on fait donc la conversion qu'on stocke dans une variable
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            # Dessiner les repères sur l'image
            #mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)

            # Affichage
            #cv2.imshow("", image)

            # On passe à la frame d'après, on indique pour le tableau de données
            frame_number += 1

            # Pour arrêter le flux
            #if cv2.waitKey(10) & 0xFF == ord('q'):
            #    break

    # On libère
    cap.release()
    #cv2.destroyAllWindows()

    df = pd.DataFrame(all_landmarks_data)

    # Sauvegarde du CSV
    df.to_csv(outpout_path, index=False)
    
    print("CSV créé avec succès !")