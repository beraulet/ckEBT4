"""
Point d'entrée principal de l'application Streamlit pour l'analyse des films EBT4 (ckEBT4)
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import os
import io

from calibration import read_tiff, get_channel_roi_mean, calculate_net_od, fit_calibration, model_func
from dose_map import extract_dose_map, convert_to_relative, get_profile
from gamma_analysis import calculate_2d_gamma, get_gamma_statistics

st.set_page_config(page_title="ckEBT4 - Dosimétrie", page_icon="☢️", layout="wide")

st.title("Dosimétrie par Films EBT4 (ckEBT4)")

tab1, tab2, tab3 = st.tabs(["1. Calibration", "2. Carte de Dose", "3. Analyse Gamma"])

# --- TAB 1 : CALIBRATION ---
with tab1:
    st.header("Calibration des Films")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Bruit de fond (Film non irradié)")
        bg_files = st.file_uploader("Importer le ou les films non irradiés", type=['tif', 'tiff'], accept_multiple_files=True, key="bg")
        
        dpi = st.number_input("Résolution du scan (DPI)", value=72, step=1)
        roi_mm = st.number_input("Rayon du ROI (mm) pour moyenne centrale", value=2.0, step=0.1)
        channel_name = st.selectbox("Canal analysé", ["Rouge (0)", "Vert (1)", "Bleu (2)"])
        channel_idx = int(channel_name[-2])
    
    with col2:
        st.subheader("Films Irradiés (Doses connues)")
        exp_files = st.file_uploader("Importer les images étalons", type=['tif', 'tiff'], accept_multiple_files=True, key="exp")
        doses_str = st.text_input("Doses correspondantes, séparées par des virgules (ex: 0.5, 1.0, 2.0)", "")

    if st.button("Lancer la Calibration"):
        if not bg_files:
            st.error("Veuillez importer au moins un film non irradié (bruit de fond).")
        elif not exp_files or not doses_str:
            st.error("Veuillez importer les films irradiés et fournir les valeurs de doses connues.")
        else:
            try:
                # 1. Traitement Background (référence d'intensité sans radiation)
                bg_means = []
                for bgf in bg_files:
                    with open("temp_bg.tif", "wb") as f:
                        f.write(bgf.getbuffer())
                    img = read_tiff("temp_bg.tif")
                    bg_means.append(get_channel_roi_mean(img, channel_idx=channel_idx, dpi=dpi, roi_mm=roi_mm))
                bg_mean_final = np.mean(bg_means)
                
                # Mise en cache session
                st.session_state['bg_mean_val'] = bg_mean_final
                st.session_state['channel_idx'] = channel_idx
                
                # 2. Traitement Expérimental
                doses = [float(d.strip()) for d in doses_str.split(",")]
                if len(doses) != len(exp_files):
                    st.error(f"Incohérence: {len(exp_files)} fichiers importés contre {len(doses)} valeurs de dose fournies.")
                else:
                    net_ods = []
                    for i, fexp in enumerate(exp_files):
                        with open("temp_exp.tif", "wb") as f:
                            f.write(fexp.getbuffer())
                        img = read_tiff("temp_exp.tif")
                        i_exp = get_channel_roi_mean(img, channel_idx=channel_idx, dpi=dpi, roi_mm=roi_mm)
                        net_ods.append(calculate_net_od(i_exp, bg_mean_final))
                    
                    # 3. Fit d'ajustement
                    popt = fit_calibration(net_ods, doses)
                    st.session_state['calib_params'] = popt
                    
                    st.success("Calibration réussie !")
                    st.write(f"Paramètres trouvés (Dose = b / (OD - a) - c) : a={popt[0]:.4f}, b={popt[1]:.4f}, c={popt[2]:.4f}")
                    
                    # 4. Affichage Graphique
                    fig, ax = plt.subplots(figsize=(8,4))
                    net_ods_sorted = np.sort(net_ods)
                    x_fit = np.linspace(min(0, min(net_ods_sorted)*0.9), max(net_ods_sorted)*1.1, 100)
                    y_fit = model_func(x_fit, *popt)
                    
                    ax.plot(net_ods, doses, 'ro', label="Mesures Film")
                    ax.plot(x_fit, y_fit, 'b-', label="Courbe de Calibration")
                    ax.set_xlabel("Densité Optique Nette (netOD)")
                    ax.set_ylabel("Dose (Gy ou UM)")
                    ax.legend()
                    ax.grid()
                    st.pyplot(fig)
                    
            except Exception as e:
                st.error(f"Erreur technique lors de l'exécution: {str(e)}")
            finally:
                if os.path.exists("temp_bg.tif"): os.remove("temp_bg.tif")
                if os.path.exists("temp_exp.tif"): os.remove("temp_exp.tif")

# --- TAB 2 : CARTE DE DOSE ---
with tab2:
    st.header("Visualisation de la Carte de Dose")
    
    if 'calib_params' not in st.session_state:
        st.warning("Veuillez d'abord réaliser l'étape de calibration.")
    
    eval_film = st.file_uploader("Importer le film d'évaluation à analyser (sans compression, .tif)", type=['tif', 'tiff'], key="eval")
    
    col3, col4 = st.columns([1, 3])
    with col3:
        colormap = st.selectbox("Type de Couleurs (Colormap)", ["turbo", "viridis", "inferno", "plasma", "jet"])
        apply_rel = st.checkbox("Dose relative (%)", value=False)
        if apply_rel:
            norm_x = st.number_input("Coordonnée X Norm (%)", value=0)
            norm_y = st.number_input("Coordonnée Y Norm (%)", value=0)
            
        show_prof = st.radio("Afficher un profil 1D", ["Aucun", "Horizontal", "Vertical"])
        if show_prof != "Aucun":
            pos_prof = st.slider("Position du profil transversal (pixels)", min_value=0, max_value=2000, value=500, step=1)
            
    with col4:
        if eval_film and 'calib_params' in st.session_state:
            with open("temp_eval.tif", "wb") as f:
                f.write(eval_film.getbuffer())
                
            try:
                dose_map = extract_dose_map("temp_eval.tif", 
                                            st.session_state['bg_mean_val'], 
                                            st.session_state['channel_idx'], 
                                            st.session_state['calib_params'])
                h, w = dose_map.shape
                
                if apply_rel:
                    dose_map = convert_to_relative(dose_map, norm_x, norm_y)
                    unit = "% (Relatif)"
                else:
                    unit = "Absolu (Gy/UM)"
                    
                # Stockage pour le dernier onglet (Gamma)
                st.session_state['dose_map'] = dose_map
                
                # Visualisation Map
                fig2, ax2 = plt.subplots(figsize=(8,6))
                im = ax2.imshow(dose_map, cmap=colormap)
                fig2.colorbar(im, label=f"Dose {unit}")
                
                # Indicateurs de découpe
                if show_prof == "Horizontal":
                    real_pos = min(pos_prof, h-1)
                    ax2.axhline(real_pos, color='r', linestyle='--')
                elif show_prof == "Vertical":
                    real_pos = min(pos_prof, w-1)
                    ax2.axvline(real_pos, color='r', linestyle='--')
                    
                st.pyplot(fig2)
                
                # Visualisation Profils 1D
                if show_prof != "Aucun":
                    fig_prof, ax_prof = plt.subplots(figsize=(8,3))
                    if show_prof == "Horizontal":
                        ax_prof.plot(get_profile(dose_map, pos_prof, 'h'), color='red')
                        ax_prof.set_xlabel("Pixels X (Latéral)")
                    else:
                        ax_prof.plot(get_profile(dose_map, pos_prof, 'v'), color='red')
                        ax_prof.set_xlabel("Pixels Y (Longitudinal)")
                    ax_prof.set_ylabel(f"Dose {unit}")
                    ax_prof.grid()
                    ax_prof.set_title("Examen 1D du profil de dose")
                    st.pyplot(fig_prof)
                
            except Exception as e:
                st.error(f"Erreur d'extraction de la carte: {e}")
            finally:
                if os.path.exists("temp_eval.tif"): os.remove("temp_eval.tif")

# --- TAB 3 : ANALYSE GAMMA ---
with tab3:
    st.header("Analyse Gamma Index")
    
    col5, col6 = st.columns(2)
    with col5:
        st.subheader("Fichier Référence TPS (Standard)")
        ref_file = st.file_uploader("Fichier Dose (Format .npy - standard ou .csv matriciel)", type=["npy", "csv"])
        
    with col6:
        st.subheader("Fichier d'Évaluation Modélisé")
        if 'dose_map' in st.session_state:
            st.success("Carte de dose du film disponible et en attente.")
        else:
            st.warning("Aucune dose disponible. Veuillez extraire l'image sur l'onglet 'Carte de Dose'.")
            
    st.subheader("Paramétrages des critères (DD/DTA)")
    cp1, cp2, cp3, cp4 = st.columns(4)
    with cp1: dd = st.number_input("Différence de Dose (DD %)", value=3.0, step=0.5)
    with cp2: dta = st.number_input("Distance to Agreement (DTA mm)", value=3.0, step=0.5)
    with cp3: res = st.number_input("Résolution Scanner (mm/pixel)", value=0.1, format="%.3f") # typiquement 0.1 pour un scanner 254 dpi (1 in = 25.4mm, 25.4/254 = 0.1)
    with cp4: th = st.number_input("Seuil basal analyse Gamma (%)", value=10.0, step=1.0)
    
    if st.button("Construire l'Analyse Gamma 2D"):
        if ref_file and 'dose_map' in st.session_state:
            try:
                # Lecture des données de référence
                if ref_file.name.endswith(".npy"):
                    ref_matrix = np.load(ref_file)
                else:
                    content_string = ref_file.getvalue().decode("utf-8")
                    ref_matrix = np.loadtxt(io.StringIO(content_string), delimiter=',')
                
                eval_matrix = st.session_state['dose_map']
                
                with st.spinner("Calcul Gamma via PyMedPhys, veuillez patienter... Les volumes massifs de pixels prennent un peu de temps."):
                    # Traitement de l'analyse (alignements dimensionnels réalisés en interne par module Gamma)
                    gamma_map = calculate_2d_gamma(ref_matrix, eval_matrix, res, dd, dta, th)
                    pass_rate, n_pts, mean_g = get_gamma_statistics(gamma_map)
                    
                    # Affichage
                    st.subheader("Résultat du Protocole d'Évaluation")
                    st.success(f"**Taux de Validité Global (Gamma Pass Rate - {dd}% /{dta}mm) : {pass_rate:.1f} %**")
                    st.info(f"Échantillons validés : {n_pts}")
                    
                    fig3, axes3 = plt.subplots(1, 2, figsize=(14, 6))
                    
                    # Map
                    im_g = axes3[0].imshow(gamma_map, cmap='coolwarm', vmin=0, vmax=2)
                    axes3[0].set_title("Cartographie du Gamma Index")
                    fig3.colorbar(im_g, ax=axes3[0], label="Indice Gamma")
                    
                    # Histogram
                    val_g = gamma_map[~np.isnan(gamma_map)]
                    if len(val_g) > 0:
                        axes3[1].hist(val_g, bins=50, color='darkblue', alpha=0.7)
                        axes3[1].axvline(1.0, color='red', linestyle='dashed', linewidth=2, label="Pass-Threshold (>1 échoue)")
                        axes3[1].set_title("Répartition Spectrale (Gamma Index)")
                        axes3[1].set_xlabel("Indice Gamma")
                        axes3[1].set_ylabel("Pixels évalués")
                        axes3[1].legend()
                    else:
                        axes3[1].text(0.5, 0.5, 'Aucune donnée au-dessus du seuil (basal)', ha='center', va='center')
                    
                    st.pyplot(fig3)
                    
            except Exception as e:
                st.error(f"Une anomalie est survenue pendant le calcul du Gamma 2D: {e}")
