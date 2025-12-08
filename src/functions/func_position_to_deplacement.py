"""
Script modifié : calculate_displacements.py
Description : Prend un chemin de fichier CSV de landmarks en entrée et un chemin de fichier 
              CSV de déplacements en sortie.
"""
import pandas as pd
import sys
import os

def process_csv_to_displacements(input_path, output_path):
    """
    Calcule la différence (déplacement) des coordonnées (x, y, z) entre chaque frame 
    pour chaque landmark et sauvegarde le résultat dans un nouveau CSV.
    """
    
    print(f"Début du calcul des déplacements pour : {input_path}")
    
    try:
        # 1. Charger le CSV original
        df = pd.read_csv(input_path)

        if df.empty:
            print(f"⚠️ AVERTISSEMENT : Le fichier CSV est vide : {input_path}")
            return False

        # 2. S'assurer de l'ordre correct
        # L'ordre doit être par landmark_id, puis par frame_number, 
        # pour que la fonction .diff() calcule la différence par rapport à la frame précédente.
        df = df.sort_values(by=["landmark_id", "frame_number"])

        # 3. Calcul des déplacements (Différence par rapport à la frame précédente DANS le MÊME groupe de landmark_id)
        df["x"] = df.groupby("landmark_id")["x"].diff().fillna(0)
        df["y"] = df.groupby("landmark_id")["y"].diff().fillna(0)
        df["z"] = df.groupby("landmark_id")["z"].diff().fillna(0)
        
        # 4. Ne garder que l’essentiel : frame, landmark, déplacements
        df_out = df[["frame_number", "landmark_id", "x", "y", "z"]]
        
        # 5. Sauvegarde
        df_out.to_csv(output_path, index=False)

        print(f"✅ CSV des déplacements créé avec succès : {output_path}")
        return True
        
    except FileNotFoundError:
        print(f"❌ ERREUR : Le fichier d'entrée n'a pas été trouvé : {input_path}")
        return False
    except Exception as e:
        print(f"❌ ERREUR inattendue lors du traitement de {input_path}: {e}")
        return False

# --- Point d'entrée du script ---

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python calculate_displacements.py <input_csv_path> <output_csv_path>")
        sys.exit(1)
        
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    # Exécuter la fonction
    process_csv_to_displacements(input_file, output_file)