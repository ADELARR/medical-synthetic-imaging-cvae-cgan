"""
Application interactive Streamlit — Sujet 2 : Images médicales contrôlées (CVAE vs cGAN).
Permet de choisir la classe (Normal / Lésion) et la zone anatomique, puis génère des images
explicitement estampillées « SYNTHÉTIQUE — USAGE PÉDAGOGIQUE ».
"""
import pathlib
import sys
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
import tensorflow as tf

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models import encode_condition

st.set_page_config(page_title="Sujet 2 — Images Médicales Synthétiques", layout="centered")
st.title("Génération Contrôlée d'Images Médicales (CVAE vs cGAN)")
st.caption("EMSI 5SDIA7 • Sous-groupe 2 — Sujet 2 • Kerdad Mohammed Amine, El Ghazouani Mehdi, El Ayachi Achraf")

col1, col2, col3 = st.columns(3)
with col1:
    model_choice = st.selectbox("Modèle génératif", ["CVAE", "cGAN"])
with col2:
    classe = st.selectbox("Classe cible", [0, 1], format_func=lambda x: "0 — Normal" if x == 0 else "1 — Opacité / Lésion (Classe rare)")
with col3:
    zone = st.selectbox(
        "Zone anatomique contrôlée",
        [0, 1, 2, 3],
        disabled=(classe == 0),
        format_func=lambda z: ["Lobe Gauche Sup.", "Lobe Gauche Inf.", "Lobe Droit Sup.", "Lobe Droit Inf."][z],
    )

seed = st.slider("Graine aléatoire (z latent)", 0, 500, 42)

weights_dir = ROOT / "results" / "weights"
model_file = weights_dir / ("cvae_decoder.keras" if model_choice == "CVAE" else "cgan_generator.keras")

if st.button("Générer 4 variantes contrôlées", type="primary"):
    if not model_file.exists():
        st.error("Modèle non trouvé. Lancez d'abord `python -m src.evaluate` pour entraîner CVAE et cGAN.")
    else:
        net = tf.keras.models.load_model(model_file)
        rng = np.random.default_rng(seed)
        z_vec = rng.normal(0.0, 1.0, size=(4, 24)).astype(np.float32)
        conds = encode_condition(np.array([classe] * 4), np.array([zone] * 4))
        imgs = net.predict([z_vec, conds], verbose=0)

        cols = st.columns(4)
        for i in range(4):
            arr = (np.clip(imgs[i, :, :, 0], 0, 1) * 255).astype(np.uint8)
            pil_im = Image.fromarray(arr, mode="L").resize((224, 224), Image.NEAREST).convert("RGB")
            draw = ImageDraw.Draw(pil_im)
            draw.rectangle([(0, 0), (224, 24)], fill=(185, 28, 28))
            draw.text((10, 5), "SYNTHETIQUE - NON CLINIQUE", fill=(255, 255, 255))
            cols[i].image(pil_im, caption=f"{model_choice} #{i+1}")
