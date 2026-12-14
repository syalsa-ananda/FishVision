import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from src.ui import apply_style, sidebar_brand, section_heading
from src.model_utils import load_model, predict

st.set_page_config(page_title="Klasifikasi Ikan | FishVision", page_icon="🐟", layout="wide")
apply_style(); sidebar_brand()
section_heading("Identifikasi Jenis Ikan", "Unggah foto ikan untuk memperoleh prediksi menggunakan model ViT-B/16.")

uploaded = st.file_uploader("Unggah gambar ikan", type=["jpg", "jpeg", "png", "webp"])
if uploaded:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        with st.spinner("Memuat model dan melakukan klasifikasi..."):
            model, config = load_model()
            probs = predict(model, image, config)
        idx = int(np.argmax(probs))
        left, right = st.columns([1.05, 1])
        with left:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.image(image, caption="Gambar masukan", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with right:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("#### ✅ Hasil klasifikasi")
            st.markdown(f"<h1 style='color:#079c91;margin:.1rem 0'>{config['classes'][idx]}</h1>", unsafe_allow_html=True)
            st.metric("Tingkat keyakinan", f"{probs[idx]*100:.2f}%")
            st.markdown("**Probabilitas setiap kelas**")
            for name, prob in zip(config["classes"], probs):
                st.markdown(f"**{name}** · {prob*100:.2f}%")
                st.progress(float(prob))
            st.markdown('</div>', unsafe_allow_html=True)
        st.caption("Probabilitas merupakan keluaran softmax model, bukan jaminan kepastian identifikasi.")
    except Exception as exc:
        st.error(f"Gambar tidak dapat diproses: {exc}")
else:
    st.info("Pilih gambar Cakalang, Layang, atau Tongkol untuk memulai klasifikasi.")
