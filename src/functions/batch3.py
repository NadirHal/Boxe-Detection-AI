import os
import subprocess

# --- CONFIGURATION (À ADAPTER) ---

# Dossier Racine contenant les fichiers CSV originaux (en entrée)
INPUT_ROOT_DIR = r"C:\Users\simon\Documents\ecole\ei4\s7\projet_ia\Boxe-Detection-AI\src\data\dataset_csv\right_uppercut_up"

# NOUVEAU Dossier Racine où les fichiers CSV de déplacements seront enregistrés (en sortie)
OUTPUT_ROOT_DIR = r"C:\Users\simon\Documents\ecole\ei4\s7\projet_ia\Boxe-Detection-AI\src\data\dataset_displacement_csv\right_uppercut_up"

# Nom du script de conversion
CONVERSION_SCRIPT = r"C:\Users\simon\Documents\ecole\ei4\s7\projet_ia\Boxe-Detection-AI\src\functions\func_position_to_deplacement.py"

# --- AUTOMATISATION ---

def automate_displacements(input_root, output_root, script_name):
    """
    Parcourt l'arborescence des dossiers d'entrée, calcule les déplacements 
    et enregistre les résultats dans la même structure dans le répertoire de sortie.
    """
    
    print(f"Recherche de fichiers .csv originaux dans : {input_root}")
    print(f"Les résultats seront enregistrés dans : {output_root}")
    
    # os.walk permet de parcourir tous les sous-dossiers de la source
    for root, _, files in os.walk(input_root):
        # 1. Déterminer le chemin relatif (ex: 'jab_up')
        relative_path = os.path.relpath(root, input_root)
        
        # 2. Déterminer le dossier de sortie correspondant et le créer
        output_sub_dir = os.path.join(output_root, relative_path)
        os.makedirs(output_sub_dir, exist_ok=True)
        
        for file in files:
            # On vérifie que le fichier est un CSV ET qu'il ne contient PAS déjà '_dep.csv'
            if file.endswith(".csv") and "_dep.csv" not in file:
                
                input_file_path = os.path.join(root, file)
                
                # Le nom du fichier de sortie
                base_name, _ = os.path.splitext(file)
                output_file_name = f"{base_name}_dep.csv"
                output_file_path = os.path.join(output_sub_dir, output_file_name)

                print(f"\n--- Préparation au traitement ---")
                print(f"Source CSV: {input_file_path}")
                print(f"Cible CSV (dépl.): {output_file_path}")
                
                try:
                    # Appel du script de conversion via la ligne de commande
                    command = [
                        "python", 
                        script_name, 
                        input_file_path, 
                        output_file_path
                    ]
                    
                    subprocess.run(command, check=True)
                    
                except subprocess.CalledProcessError as e:
                    print(f"❌ ERREUR CRITIQUE lors du calcul des déplacements de {input_file_path}. Code d'erreur: {e.returncode}")
                except FileNotFoundError:
                    print(f"❌ ERREUR : Le script de conversion '{script_name}' est introuvable. Vérifiez son chemin.")
                    return 

# Exécution
if __name__ == "__main__":
    automate_displacements(INPUT_ROOT_DIR, OUTPUT_ROOT_DIR, CONVERSION_SCRIPT)
    print("\n\n--- FIN DE L'AUTOMATISATION ---")