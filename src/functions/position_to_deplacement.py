import pandas as pd

# Charger le CSV original
df = pd.read_csv("pose_landmarks.csv")

# S’assurer de l'ordre correct
df = df.sort_values(by=["landmark_id", "frame_number"])

# Calcul des déplacements
df["dx"] = df.groupby("landmark_id")["x"].diff().fillna(0)
df["dy"] = df.groupby("landmark_id")["y"].diff().fillna(0)
df["dz"] = df.groupby("landmark_id")["z"].diff().fillna(0)

# Ne garder que l’essentiel : frame, landmark, déplacements
df_out = df[["frame_number", "landmark_id", "dx", "dy", "dz"]]

# Sauvegarde
df_out.to_csv("pose_landmarks_displacements.csv", index=False)

print("CSV des déplacements créé : pose_landmarks_displacements.csv")
