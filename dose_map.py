"""
Module traitant de la conversion d'une image de film irradié en distribution de dose 2D (Gy/UM).
"""

import numpy as np
import tifffile
from calibration import model_func

def extract_dose_map(image_path, background_mean_val, channel_idx, calib_params):
    """
    Génère une carte de dose 2D à partir d'un film irradié numérisé.
    
    image_path: str, chemin de l'image TIFF
    background_mean_val: float, intensité moyenne trouvée pour le film non irradié (bruit de fond)
    channel_idx: int, l'indice du canal utilisé pour la calibration
    calib_params: tuple/list, paramètres a, b, c du modèle de calibration
    """
    img = tifffile.imread(image_path)
    if img.ndim < 3:
        # Fausse image ou image N&B, fallback gracieux
        channel_data = img.astype(np.float32)
    else:
        channel_data = img[:, :, channel_idx].astype(np.float32)
    
    # Éviter les calculs instables
    channel_data[channel_data <= 0] = 1e-6
    bg_val = max(background_mean_val, 1e-6)
    
    # Limitation : le pixel ne doit pas avoir une intensité de lumière mesurée supérieure au fond
    # (Pas de fluorescence). Ainsi, netOD ne devient jamais négatif.
    channel_data = np.clip(channel_data, None, bg_val)
    
    # Net OD 2D map
    net_od_map = np.log10(bg_val / channel_data)
    
    # Application du modèle de dose vectorisée: Dose = b / (OD - a) - c
    a, b, c = calib_params
    dose_map = model_func(net_od_map, a, b, c)
    
    # Post-traitement: Les doses réelles issues du modèle ne peuvent physiquement pas être négatives
    dose_map = np.where(dose_map < 0, 0, dose_map)
    # Remplacement des valeurs absurdes de saturation/division par 0
    dose_map = np.nan_to_num(dose_map, posinf=np.max(dose_map[np.isfinite(dose_map)]))
    
    return dose_map

def convert_to_relative(dose_map, norm_x, norm_y):
    """Convertit la carte de dose en dose relative (en %) par rapport à un point de référence (pixel norm_x, norm_y)."""
    h, w = dose_map.shape
    norm_x = np.clip(norm_x, 0, w-1)
    norm_y = np.clip(norm_y, 0, h-1)
    
    ref_dose = dose_map[norm_y, norm_x]
    
    if ref_dose == 0:
        return dose_map * 0
    return (dose_map / ref_dose) * 100.0

def get_profile(dose_map, position, axis='h'):
    """
    Extrait un profil 1D à une position donnée.
    axis: 'h' (horizontal, index des lignes constantes), 'v' (vertical, index des colonnes constantes).
    """
    if axis == 'h':
        y_idx = int(np.clip(position, 0, dose_map.shape[0] - 1))
        return dose_map[y_idx, :]
    elif axis == 'v':
        x_idx = int(np.clip(position, 0, dose_map.shape[1] - 1))
        return dose_map[:, x_idx]
    else:
        raise ValueError("L'axe doit être défini sur 'h' ou 'v'.")
