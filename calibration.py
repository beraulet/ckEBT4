"""
Module de calibration pour les films radiochromiques.
Gère la lecture des images TIFF, l'extraction de la densité optique (OD) et l'ajustement de courbe (curve fitting).
"""

import numpy as np
import tifffile
from scipy.optimize import curve_fit
import json

def read_tiff(filepath):
    """Lit une image TIFF (idéalement 48-bit RGB) et la retourne sous forme de tableau Numpy."""
    img = tifffile.imread(filepath)
    return img

def get_channel_roi_mean(image, channel_idx=0, center=None, dpi=72, roi_mm=2.0):
    """
    Extrait la valeur moyenne du canal spécifié dans un ROI circulaire pour définir la baseline.
    channel_idx: 0=Rouge, 1=Vert, 2=Bleu
    dpi: Résolution du scan (en DPI)
    roi_mm: Rayon du ROI en mm
    """
    if image.ndim < 3:
        raise ValueError("L'image doit avoir 3 canaux (RGB).")
        
    h, w = image.shape[:2]
    if center is None:
        center = (w // 2, h // 2)
    
    px_per_mm = dpi / 25.4
    radius_px = roi_mm * px_per_mm
    
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
    mask = dist_from_center <= radius_px
    
    channel_data = image[:, :, channel_idx]
    return np.mean(channel_data[mask])

def calculate_net_od(intensity_exp, intensity_bg):
    """
    Calcule la densité optique nette (netOD).
    netOD = log10(I_bg / I_exp)
    """
    intensity_exp = max(intensity_exp, 1e-6)
    intensity_bg = max(intensity_bg, 1e-6)
    return np.log10(intensity_bg / intensity_exp)

def model_func(net_od, a, b, c):
    """
    Modèle de calibration: Dose = b / (netOD - a) - c
    Note: l'optimiseur cherchera a, b, c.
    """
    net_od = np.asarray(net_od)
    denom = net_od - a
    # Protéger contre la division par zéro en remplaçant par un très petit flottant si proche de 0
    denom = np.where(np.abs(denom) < 1e-6, 1e-6 * np.sign(denom), denom)
    # L'ajustement va optimiser b au numérateur
    return b / denom - c

def fit_calibration(net_ods, doses, p0=[-0.1, 10.0, 5.0]):
    """
    Ajuste le modèle Dose = b / (netOD - a) - c sur les points expérimentaux.
    Retourne les paramètres (a, b, c) de l'ajustement optimal.
    """
    try:
        # Augmentation maximale de tolérance de convergence pour faciliter le fit initial
        popt, pcov = curve_fit(model_func, net_ods, doses, p0=p0, maxfev=100000)
        return popt
    except Exception as e:
        raise ValueError(f"L'ajustement a échoué: {str(e)}")

def save_calibration(popt, filename="calibration.json"):
    """Sauvegarde les paramètres a, b, c dans un fichier JSON."""
    with open(filename, 'w') as f:
        json.dump({"a": popt[0], "b": popt[1], "c": popt[2]}, f)

def load_calibration(filename="calibration.json"):
    """Charge les paramètres a, b, c existants depuis JSON."""
    with open(filename, 'r') as f:
        data = json.load(f)
    return [data["a"], data["b"], data["c"]]
