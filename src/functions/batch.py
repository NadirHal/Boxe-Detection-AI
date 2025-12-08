import os
import subprocess

# --- CONFIGURATION ---

# Dossier contenant les fichiers MP4
INPUT_DIR = r"C:\Users\simon\Documents\ecole\ei4\s7\projet_ia\Boxe-Detection-AI\src\data\dataset_mp4\right_uppercut_up"

# Dossier où les fichiers CSV de sortie seront enregistrés
OUTPUT_DIR = r"C:\Users\simon\Documents\ecole\ei4\s7\projet_ia\Boxe-Detection-AI\src\data\dataset_csv\right_uppercut_up"

# Nom du script de conversion (doit être le même que celui sauvegardé ci-dessus)
CONVERSION_SCRIPT = r"C:\Users\simon\Documents\ecole\ei4\s7\projet_ia\Boxe-Detection-AI\src\functions\func_flux_to_mediapipe_to_csv.py"

# --- AUTOMATISATION ---

def automate_conversion(input_folder, output_folder, script_name):
    """
    Parcourt l'arborescence des dossiers pour trouver et traiter tous les fichiers MP4.
    """
    
    # Assurez-vous que le répertoire de sortie existe
    os.makedirs(output_folder, exist_ok=True)
    
    print(f"Recherche de fichiers .mp4 dans : {input_folder}")
    
    # os.walk permet de parcourir les sous-dossiers (utile pour les structures comme cross_up/1.mp4)
    for root, _, files in os.walk(input_folder):
        # Détermine le chemin relatif pour reproduire la structure de dossiers dans la sortie
        relative_path = os.path.relpath(root, input_folder)
        
        for file in files:
            if file.endswith(".mp4"):
                input_file_path = os.path.join(root, file)
                
                # Construit le chemin de sortie pour le CSV
                # Ex: INPUT_DIR/cross_up/1.mp4 devient OUTPUT_DIR/cross_up/1.csv
                
                # Le nom de fichier CSV sera le même que l'MP4, mais avec l'extension .csv
                csv_file_name = file.replace(".mp4", ".csv")
                
                # Créer le répertoire de sortie correspondant (ex: dataset_csv/cross_up)
                output_sub_dir = os.path.join(output_folder, relative_path)
                os.makedirs(output_sub_dir, exist_ok=True)
                
                output_file_path = os.path.join(output_sub_dir, csv_file_name)

                print(f"\n--- Préparation au traitement ---")
                print(f"Source: {input_file_path}")
                print(f"Cible: {output_file_path}")
                
                try:
                    # Appel du script de conversion via la ligne de commande
                    command = [
                        "python", 
                        script_name, 
                        input_file_path, 
                        output_file_path
                    ]
                    
                    # Exécute la commande et attend qu'elle se termine
                    subprocess.run(command, check=True)
                    
                except subprocess.CalledProcessError as e:
                    print(f"❌ ERREUR CRITIQUE lors du traitement de {input_file_path}. Code d'erreur: {e.returncode}")
                except FileNotFoundError:
                    print(f"❌ ERREUR : Le script de conversion '{script_name}' est introuvable. Vérifiez son chemin.")
                    return # Arrêter l'automatisation si le script principal est introuvable

# Exécution
if __name__ == "__main__":
    automate_conversion(INPUT_DIR, OUTPUT_DIR, CONVERSION_SCRIPT)
    print("\n\n--- FIN DE L'AUTOMATISATION ---")