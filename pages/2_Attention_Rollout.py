import streamlit as st
from PIL import Image, ImageOps
from src.ui import apply_style, sidebar_brand, section_heading
from src.model_utils import load_model
from src.attention import predict_with_rollout, make_overlay

st.set_page_config(page_title="Attention Rollout | FishVision", page_icon="🧠", layout="wide")
apply_style(); sidebar_brand()
section_heading("Interpretabilitas Model — Attention Rollout",
                "Visualisasi agregasi perhatian antarlapisan Transformer pada citra yang diproses model.")
uploaded = st.file_uploader("Unggah gambar ikan", type=["jpg", "jpeg", "png", "webp"], key="rollout")
if uploaded:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        with st.spinner("Menghitung prediksi dan attention rollout..."):
            model, config = load_model()
            probs, rollout = predict_with_rollout(model, image, config)
            model_view, overlay = make_overlay(image, rollout, config)
        idx = int(probs.argmax())
        c1, c2, c3 = st.columns(3)
        c1.image(model_view, caption="Citra yang diproses model", use_container_width=True)
        c2.image(rollout, caption="Attention map", clamp=True, use_container_width=True)
        c3.image(overlay, caption="Overlay heatmap", use_container_width=True)
        st.success(f"Prediksi model: {config['classes'][idx]} ({probs[idx]*100:.2f}%)")
        st.caption("Area dengan intensitas lebih tinggi menunjukkan perhatian relatif model; visualisasi ini bukan bukti hubungan kausal.")
    except Exception as exc:
        st.error(f"Attention Rollout gagal dijalankan: {exc}")
else:
    st.info("Unggah gambar untuk melihat citra masukan, attention map, dan overlay heatmap.")
