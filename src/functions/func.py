# Importation des librairies
import mediapipe as mp
import cv2
import pandas as pd
import numpy as np
from scipy import interpolate


def flux_to_mediapipe_to_csv(path: str, outpout_path: str) -> int:
    """
    Load the clip from the path and create a CSV file located and named "outpout_path".
    It's filled with landmarks positions X, Y, Z based on time.
    Return 0 if all's good.
    """
    
    # Instanciation de l'outil de dessin et du modèle
    mp_drawing = mp.solutions.drawing_utils
    mp_holistic = mp.solutions.holistic

    # Source de la vidéo, ici 0 pour la webcam, ou le paff vers le fichier .mp4
    cap = cv2.VideoCapture(path)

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
                    df = pd.concat([df, pd.DataFrame([{
                        "frame_number": frame_number,
                        "landmark_id": idx,
                        "x": landmark.x,
                        "y": landmark.y,
                        "z": landmark.z,
                        "visibility": landmark.visibility
                    }])], ignore_index=True)

            # Affichage en temps réel
            # OpenCV ne lit que du BGR, on fait donc la conversion qu'on stocke dans une variable
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            # Dessiner les repères sur l'image
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)

            # Affichage
            cv2.imshow("", image)

            # On passe à la frame d'après, on indique pour le tableau de données
            frame_number += 1

            # Pour arrêter le flux
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    # On libère
    cap.release()
    cv2.destroyAllWindows()

    # Sauvegarde du CSV
    df.to_csv(".\converted_data\pose_landmarks.csv" + outpout_path + ".csv", index=False)
    print("CSV créé avec succès !")

    return 0


def csv_to_png (path: str, outpout_path: str) -> int:
    """
    Take the path of a CSV file filled with landmarks positions x, y, z based on time
    Convert it and save it as a PNG picture located and named "outpout_path"
    Return 0 if all's good
    """
    # -------------------------------------------------------
    # 1. Charger le CSV
    # -------------------------------------------------------
    df = pd.read_csv(path)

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

    cv2.imwrite(outpout_path + ".png", img_resized)

    print("Image générée")

    return 0
