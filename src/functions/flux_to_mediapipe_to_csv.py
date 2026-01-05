"""
    Nom du fichier  : flux_to_mediapipe_to_csv.py
    Auteur          : FERRARI Simon
    Corps           : Polytech Sorbonne - Sorbonne Université
    Description     : Module d'extraction de pose via MediaPipe.
                      Assure la compatibilité entre l'ancienne API (Solutions) et 
                      la nouvelle API (Tasks) pour générer des séries temporelles de landmarks.
"""

# Importation des librairies nécessaires
import cv2
import pandas as pd
import mediapipe as mp
import os

# Détection dynamique de la version de MediaPipe installée
# Permet d'assurer la rétrocompatibilité du script sur différents environnements
try:
    mp_drawing = mp.solutions.drawing_utils
    mp_holistic = mp.solutions.holistic
    USE_OLD_API = True
    print("Configuration : Utilisation de l'ancienne API MediaPipe (mp.solutions)")
except AttributeError:
    USE_OLD_API = False
    print("Configuration : Utilisation de la nouvelle API MediaPipe (mp.tasks)")

def flux_to_mediapipe_to_csv(input_path: str, outpout_path: str):
    """
    Traite un flux vidéo pour extraire les coordonnées squelettiques et les sauvegarder au format CSV.
    """
    # Initialisation de la capture vidéo via OpenCV
    cap = cv2.VideoCapture(input_path)
    
    if not cap.isOpened():
        print(f"Erreur critique : Impossible d'accéder au flux vidéo {input_path}")
        return

    # Récupération du taux de rafraîchissement (FPS)
    # Cette valeur est cruciale pour le calcul précis des timestamps requis par la nouvelle API
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: 
        fps = 30.0 # Valeur par défaut standard en cas de métadonnée manquante

    # Structure de stockage temporaire des données
    all_landmarks_data = []

    # Compteur de frames pour la synchronisation temporelle
    frame_number = 0

    # Branche d'exécution pour l'ancienne API (Legacy)
    if USE_OLD_API:
        with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
            while cap.isOpened():
                ret, frame = cap.read()

                if not ret or frame is None:
                    # Fin du flux vidéo ou erreur de lecture
                    break

                # Conversion de l'espace colorimétrique BGR (OpenCV) vers RGB (MediaPipe)
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Inférence du modèle Holistic
                results = holistic.process(image)

                # Extraction et structuration des données si une pose est détectée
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

                frame_number += 1
                
    # Branche d'exécution pour la nouvelle API (Tasks)
    else:
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
            from mediapipe.tasks.python import BaseOptions
            
            # Définition du chemin vers le modèle de tâches (Task file)
            model_path = 'pose_landmarker_heavy.task'
            
            if not os.path.exists(model_path):
                print(f"Erreur critique : Le fichier modèle '{model_path}' est introuvable à la racine.")
                cap.release()
                return
            
            # Configuration du détecteur de pose
            options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=RunningMode.VIDEO,
                min_pose_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            
            with PoseLandmarker.create_from_options(options) as landmarker:
                while cap.isOpened():
                    ret, frame = cap.read()
                    
                    if not ret or frame is None:
                        break

                    # Conversion et préparation de l'image pour l'API Tasks
                    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
                    
                    # Calcul du timestamp en millisecondes
                    # Nécessaire pour assurer la monotonicité stricte requise par le moteur d'inférence
                    timestamp_ms = int((frame_number * 1000) / fps)
                    
                    # Exécution de la détection asynchrone sur la frame vidéo
                    results = landmarker.detect_for_video(mp_image, timestamp_ms)
                    
                    # Extraction des landmarks normalisés
                    if results.pose_landmarks:
                        for pose_landmarks in results.pose_landmarks:
                            for idx, landmark in enumerate(pose_landmarks):
                                all_landmarks_data.append({
                                    "frame_number": frame_number,
                                    "landmark_id": idx,
                                    "x": landmark.x,
                                    "y": landmark.y,
                                    "z": landmark.z,
                                    "visibility": getattr(landmark, 'visibility', 1.0)
                                })
                    
                    frame_number += 1
                        
        except ImportError as e:
            print(f"Erreur d'importation des modules MediaPipe Tasks : {e}")
            cap.release()
            return
        except Exception as e:
            print(f"Exception non gérée durant le traitement MediaPipe : {e}")
            cap.release()
            return

    # Libération des ressources système
    cap.release()

    # Conversion des données en DataFrame et exportation CSV
    if all_landmarks_data:
        df = pd.DataFrame(all_landmarks_data)
        df.to_csv(outpout_path, index=False)
    else:
        # Aucun landmark détecté sur l'ensemble de la vidéo
        pass