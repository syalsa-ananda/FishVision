import streamlit as st
from PIL import Image, ImageOps

from src.attention import make_overlay, predict_with_rollout
from src.model_utils import load_model
from src.ui import footer, page_header, probability_bars, section

st.set_page_config(page_title="Attention Rollout | FishVision", page_icon="🐟", layout="wide",
                   initial_sidebar_state="collapsed")
page_header("Attention Rollout", "Lihat bagian gambar yang paling diperhatikan model saat menebak jenis ikan.", "Attention Rollout")
section("Unggah foto", "Pada overlay, merah berarti perhatian tinggi. Pada attention map, semakin terang semakin tinggi.")

uploaded = st.file_uploader("Unggah gambar ikan", type=["jpg", "jpeg", "png", "webp"], key="rollout",
                            label_visibility="collapsed")
if uploaded:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        with st.spinner("Menghitung attention rollout. Pemakaian pertama bisa beberapa menit."):
            model, config = load_model()
            probs, rollout = predict_with_rollout(model, image, config)
            model_view, overlay = make_overlay(image, rollout, config)
        c1, c2, c3 = st.columns(3)
        c1.image(model_view, caption="Citra yang diproses model", use_container_width=True)
        c2.image(rollout, caption="Attention map", clamp=True, use_container_width=True)
        c3.image(overlay, caption="Overlay heatmap", use_container_width=True)
        section(f"Prediksi: {config['classes'][int(probs.argmax())]}")
        probability_bars(config["classes"], probs)
        st.caption("Peta ini menunjukkan perhatian relatif model, bukan bukti hubungan sebab-akibat.")
    except Exception as exc:
        st.error(f"Attention Rollout gagal dijalankan: {exc}")
footer()
