"""
Module calculant le Gamma Index entre une dose de référence et une dose évaluée.
Utilise la bibliothèque officielle en physique médicale: pymedphys.
"""

import numpy as np
import pymedphys
from scipy.ndimage import zoom

def align_and_resample(ref_dose, eval_dose):
    """
    Aligne et redimensionne simplement l'image cible (référence) 
    pour qu'elle corresponde exactement aux dimensions de l'image de dose obtenue du film d'évaluation.
    """
    if ref_dose.shape == eval_dose.shape:
        return ref_dose
        
    zoom_factors = (eval_dose.shape[0] / ref_dose.shape[0], 
                    eval_dose.shape[1] / ref_dose.shape[1])
    
    # Ordre de spline 1 = interpolation linéaire (rapide)
    resampled_ref = zoom(ref_dose, zoom_factors, order=1)
    return resampled_ref

def calculate_2d_gamma(ref_dose, eval_dose, resolution_mm=0.1, 
                       dose_percent=3.0, distance_mm=3.0, threshold_percent=10.0):
    """
    Calcule la matrice gamma 2D et s'assure de l'alignement des matrices.
    """
    ref_dose = align_and_resample(ref_dose, eval_dose)
        
    h, w = ref_dose.shape
    
    # Axes construits via la résolution (taille réelle du pixel du scanner, typiquement 254 dpi -> ~0.1 mm/px)
    x_axes = np.arange(w) * resolution_mm
    y_axes = np.arange(h) * resolution_mm

    # pymedphys utilise des points réels sur l'axe : tuple(y, x)
    axes_reference = (y_axes, x_axes)
    axes_evaluation = (y_axes, x_axes)

    gamma_map = pymedphys.gamma(
        axes_reference, ref_dose,
        axes_evaluation, eval_dose,
        distance_mm, dose_percent, threshold_percent,
        lower_percent_dose_cutoff=threshold_percent,
        quiet=True
    )
    
    return gamma_map

def get_gamma_statistics(gamma_map):
    """
    Extrait les statistiques principales (Pass Rate, nombre de points et moyenne)
    de manière robuste.
    """
    # Exclure les valeurs NaN qui correspondent aux points en dessous du seuil isodose `threshold_percent`
    valid_gamma = gamma_map[~np.isnan(gamma_map)]
    if len(valid_gamma) == 0:
        return 0.0, 0, 0.0
        
    pass_rate = np.mean(valid_gamma <= 1.0) * 100.0
    return pass_rate, len(valid_gamma), np.mean(valid_gamma)
