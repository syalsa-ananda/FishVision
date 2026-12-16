import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from src.model_utils import load_model, predict
from src.ui import FISH, asset_uri, footer, html, page_header, probability_bars, section

st.set_page_config(page_title="Klasifikasi Ikan | FishVision", page_icon="🐟", layout="wide",
                   initial_sidebar_state="collapsed")
page_header("Klasifikasi ikan", "Unggah satu foto ikan untuk mengetahui jenisnya.", "Klasifikasi")
section("Unggah foto", "Gunakan foto yang terang, dengan satu ikan terlihat utuh dari samping.")

uploaded = st.file_uploader("Unggah gambar ikan", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
if uploaded:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        with st.spinner("Memuat model dan mengenali ikan. Pemakaian pertama bisa beberapa menit."):
            model, config = load_model()
            probs = predict(model, image, config)
        name = config["classes"][int(np.argmax(probs))]
        left, right = st.columns([1, 1], gap="large")
        with left:
            st.image(image, caption="Foto yang diunggah", use_container_width=True)
        with right:
            html(f'<div class="result"><img src="{asset_uri(f"fish_{name.lower()}.webp")}" alt="">'
                 f'<h2>{name}</h2><em>{FISH[name]["latin"]}</em></div>')
            st.write("")
            probability_bars(config["classes"], probs)
        st.caption("Model hanya mengenal tiga kelas, sehingga foto ikan lain tetap akan diberi salah satu nama ini. "
                   "Persentase adalah keluaran softmax, bukan jaminan kebenaran.")
    except Exception as exc:
        st.error(f"Gambar tidak dapat diproses: {exc}")
footer()
