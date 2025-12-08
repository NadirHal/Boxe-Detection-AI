import os
import subprocess

# --- CONFIGURATION ---

# Dossier Racine contenant TOUS vos fichiers CSV (ex: dataset_csv/cross_up/1.csv)
INPUT_ROOT_DIR = r"C:\Users\simon\Documents\ecole\ei4\s7\projet_ia\Boxe-Detection-AI\src\data\dataset_displacement_csv\right_uppercut_up"

# Dossier Racine où les images PNG de sortie seront enregistrées
OUTPUT_ROOT_DIR = r"C:\Users\simon\Documents\ecole\ei4\s7\projet_ia\Boxe-Detection-AI\src\data\dataset_png\right_uppercut_up"

# Nom du script de conversion CSV -> PNG
CONVERSION_SCRIPT = r"C:\Users\simon\Documents\ecole\ei4\s7\projet_ia\Boxe-Detection-AI\src\functions\func_csv_to_image.py"

# --- AUTOMATISATION ---

def automate_csv_to_png(input_root, output_root, script_name):
    """
    Parcourt l'arborescence des dossiers pour trouver et traiter tous les fichiers CSV.
    """
    
    # Assurez-vous que le répertoire de sortie existe
    os.makedirs(output_root, exist_ok=True)
    
    print(f"Recherche de fichiers .csv dans : {input_root}")
    
    # os.walk permet de parcourir tous les sous-dossiers
    for root, _, files in os.walk(input_root):
        # Détermine le chemin relatif pour reproduire la structure de dossiers dans la sortie
        # Ex: 'dataset_csv/cross_up' devient 'cross_up'
        relative_path = os.path.relpath(root, input_root)
        
        for file in files:
            if file.endswith(".csv"):
                input_file_path = os.path.join(root, file)
                
                # 1. Déterminer le chemin de sortie PNG
                
                # Le nom de fichier PNG sera le même que le CSV, mais avec l'extension .png
                png_file_name = file.replace(".csv", ".png")
                
                # Créer le répertoire de sortie correspondant (ex: dataset_png/cross_up)
                output_sub_dir = os.path.join(output_root, relative_path)
                os.makedirs(output_sub_dir, exist_ok=True)
                
                output_file_path = os.path.join(output_sub_dir, png_file_name)

                print(f"\n--- Préparation au traitement ---")
                print(f"Source CSV: {input_file_path}")
                print(f"Cible PNG: {output_file_path}")
                
                try:
                    # Appel du script de conversion via la ligne de commande
                    command = [
                        "python", 
                        script_name, 
                        input_file_path, 
                        output_file_path
                    ]
                    
                    # Exécute la commande et attend qu'elle se termine
                    # check=True lève une erreur si le script échoue
                    subprocess.run(command, check=True)
                    
                except subprocess.CalledProcessError as e:
                    print(f"❌ ERREUR CRITIQUE lors du traitement de {input_file_path}. Code d'erreur: {e.returncode}")
                except FileNotFoundError:
                    print(f"❌ ERREUR : Le script de conversion '{script_name}' est introuvable. Vérifiez son chemin.")
                    return # Arrêter l'automatisation si le script principal est introuvable

# Exécution
if __name__ == "__main__":
    automate_csv_to_png(INPUT_ROOT_DIR, OUTPUT_ROOT_DIR, CONVERSION_SCRIPT)
    print("\n\n--- FIN DE L'AUTOMATISATION ---")