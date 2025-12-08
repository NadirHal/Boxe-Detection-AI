import os
from pathlib import Path

def renommer_mp4_dans_sous_dossiers(repertoire_racine='.'):
    """
    Parcourt tous les sous-dossiers du répertoire racine et renomme 
    séquentiellement tous les fichiers .mp4 de 0.mp4 à X.mp4 dans chaque sous-dossier.
    """
    
    # Convertit la chaîne en objet Path pour une manipulation plus facile
    racine = Path(repertoire_racine)
    
    print(f"Démarrage du renommage à partir du répertoire : {racine.resolve()}")
    print("-" * 30)

    # Parcourt tous les sous-dossiers du répertoire racine
    for sous_dossier in sorted([d for d in racine.iterdir() if d.is_dir()]):
        
        print(f"Traitement du sous-dossier : **{sous_dossier.name}**")
        
        # 1. Trouver tous les fichiers .mp4 dans ce sous-dossier
        fichiers_mp4 = sorted(list(sous_dossier.glob("*.mp4")))
        
        if not fichiers_mp4:
            print("  Aucun fichier .mp4 trouvé. Passage au suivant.")
            continue
            
        compteur = 0
        
        # 2. Renommer chaque fichier .mp4
        for ancien_chemin in fichiers_mp4:
            
            # Crée le nouveau nom de fichier (ex: 0.mp4, 1.mp4, ...)
            nouveau_nom = f"{compteur}{ancien_chemin.suffix}" # Utilise le suffixe existant (.mp4)
            nouveau_chemin = sous_dossier / nouveau_nom
            
            # Vérifie si l'ancien nom est déjà le nouveau nom (pour éviter des opérations inutiles)
            if ancien_chemin.name == nouveau_nom:
                 print(f"  Fichier {ancien_chemin.name} déjà correctement nommé. Ignoré.")
            else:
                try:
                    # Effectue l'opération de renommage
                    ancien_chemin.rename(nouveau_chemin)
                    print(f"  Renommé : **{ancien_chemin.name}** -> **{nouveau_nom}**")
                    compteur += 1 # Incrémente uniquement si le renommage a réussi
                except Exception as e:
                    print(f"  ERREUR lors du renommage de {ancien_chemin.name} : {e}")

        print(f"  **{compteur}** fichier(s) .mp4 renommé(s) dans ce sous-dossier.")
        print("-" * 30)
        
    print("Renommage terminé pour tous les sous-dossiers.")

# Exécute la fonction
# Le '.' signifie le répertoire actuel où vous exécutez le script.
renommer_mp4_dans_sous_dossiers(r"C:\Users\simon\Documents\ecole\ei4\s7\projet_ia\Boxe-Detection-AI\src\data\dataset_mp4")