from pathlib import Path
import streamlit as st
from src.ui import apply_style, sidebar_brand, section_heading
from src.model_utils import load_config

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="FishVision | Beranda", page_icon="🐟", layout="wide")
apply_style()
sidebar_brand()
config = load_config()
metrics = config.get("test_metrics", {})

banner = ROOT / "assets" / "fishvision_banner.png"
if banner.exists():
    st.image(str(banner), use_container_width=True)

st.markdown("""
<div class="hero-copy">
  <div class="eyebrow">SISTEM KLASIFIKASI JENIS IKAN TANGKAPAN</div>
  <h1>FishVision</h1>
  <p>Identifikasi Cakalang, Layang, dan Tongkol menggunakan Vision Transformer
  (ViT-B/16), dilengkapi visualisasi interpretabilitas Attention Rollout.</p>
</div>
""", unsafe_allow_html=True)

section_heading("Ringkasan Model", "Kinerja pada pengujian independen")
cards = [
    ("Arsitektur", "ViT-B/16", "Vision Transformer"),
    ("Kelas ikan", str(len(config.get("classes", []))).zfill(2), "Cakalang • Layang • Tongkol"),
    ("Akurasi", f"{metrics.get('accuracy', 0)*100:.2f}%", "Independent test"),
    ("Macro-F1", f"{metrics.get('macro_f1', 0)*100:.2f}%", "Independent test"),
]
cols = st.columns(4)
for col, (label, value, note) in zip(cols, cards):
    with col:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
            unsafe_allow_html=True
        )

section_heading("Jelajahi FishVision", "Fitur utama aplikasi")
features = [
    ("📷", "Klasifikasi Ikan", "Unggah citra dan lihat prediksi beserta probabilitas setiap kelas."),
    ("🧠", "Attention Rollout", "Amati peta perhatian dan overlay pada citra yang diproses model."),
    ("📊", "Evaluasi Model", "Tinjau metrik, confusion matrix, dan riwayat pelatihan."),
]
cols = st.columns(3)
for col, (icon, title, desc) in zip(cols, features):
    with col:
        st.markdown(
            f'<div class="feature-card"><div class="feature-icon">{icon}</div>'
            f'<h3>{title}</h3><p>{desc}</p></div>', unsafe_allow_html=True
        )

st.markdown('<div class="notice">Gunakan navigasi di sisi kiri untuk membuka setiap fitur FishVision.</div>',
            unsafe_allow_html=True)
st.caption("Metrik evaluasi berasal dari independent test dan tidak berubah akibat prediksi gambar unggahan.")
