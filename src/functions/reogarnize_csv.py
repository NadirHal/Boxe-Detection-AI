"""
    Nom du fichier  : reorganize_csv
    Auteur          : FERRARI Simon
    Corps           : Polytech Sorbonne - Sorbonne Université
    Date de création: 12/12/2025
    Dernière modif  : 12/12/2025
    Description     : 
        - Reogarnise le csv pour que les parties du corps soient contigus.
"""

import pandas as pd

LANDMARK_ORDER_MAP = {
    # 1. TÊTE (0-10) -> Nouveaux IDs 0-10
    0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10,
    
    # 2. CORPS/TRONC (Épaules et Hanches) -> Nouveaux IDs 11-14
    11: 11, # Épaule G
    12: 12, # Épaule D
    23: 13, # Hanche G
    24: 14, # Hanche D

    # 3. JAMBE DROITE (25, 27, 29, 31) -> Nouveaux IDs 15-18
    25: 15, # Genou D
    27: 16, # Cheville D
    29: 17, # Talon D
    31: 18, # Orteil D
    
    # 4. JAMBE GAUCHE (26, 28, 30, 32) -> Nouveaux IDs 19-22
    26: 19, # Genou G
    28: 20, # Cheville G
    30: 21, # Talon G
    32: 22, # Orteil G

    # 5. BRAS DROIT (13, 15, 17, 19, 21) -> Nouveaux IDs 23-27
    13: 23, # Coude D
    15: 24, # Poignet D
    17: 25, # Pouce D
    19: 26, # Index D
    21: 27, # Auriculaire D

    # 6. BRAS GAUCHE (14, 16, 18, 20, 22) -> Nouveaux IDs 28-32
    14: 28, # Coude G
    16: 29, # Poignet G
    18: 30, # Pouce G
    20: 31, # Index G
    22: 32  # Auriculaire G
}

def reorganize_csv(input_path: str, outpout_path: str):
    df = pd.read_csv(input_path)

    df['landmark_id'] = df['landmark_id'].apply(lambda x: LANDMARK_ORDER_MAP.get(x, x))

    df = df.sort_values(by=['frame_number', 'landmark_id']).reset_index(drop=True)

    df.to_csv(outpout_path, index=False)
