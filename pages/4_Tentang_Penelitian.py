import streamlit as st
from src.ui import apply_style, sidebar_brand, section_heading
from src.model_utils import load_config

st.set_page_config(page_title="Tentang Penelitian | FishVision", page_icon="ℹ️", layout="wide")
apply_style(); sidebar_brand()
config = load_config()
section_heading("Tentang Penelitian", "Klasifikasi jenis ikan tangkapan menggunakan ViT-B/16 dengan interpretabilitas Attention Rollout.")
banner = __import__("pathlib").Path(__file__).resolve().parents[1] / "assets" / "fishvision_banner.png"
if banner.exists():
    st.image(str(banner), use_container_width=True)

a,b,c = st.columns(3)
cards = [
    (a,"🎯","Tujuan","Mengembangkan sistem klasifikasi citra untuk mengenali Cakalang, Layang, dan Tongkol."),
    (b,"🧩","Metode","Fine-tuning Vision Transformer ViT-B/16 dan interpretabilitas Attention Rollout."),
    (c,"🗂️","Dataset","238 citra dari dokumentasi sendiri dan sumber online; distribusi kelas tidak seimbang."),
]
for col,icon,title,desc in cards:
    with col:
        st.markdown(f'<div class="feature-card"><h3>{icon} {title}</h3><p>{desc}</p></div>', unsafe_allow_html=True)

st.markdown("### Kelas yang dikenali")
st.write(" • ".join(config["classes"]))
st.markdown("### Attention Rollout")
st.write("Attention Rollout menggabungkan informasi perhatian dari beberapa lapisan Transformer untuk memvisualisasikan perhatian relatif model terhadap patch citra. Peta ini membantu interpretasi, tetapi tidak membuktikan hubungan sebab-akibat.")
st.markdown("### Informasi model")
st.write(f"Arsitektur: **ViT-B/16**  \nJumlah kelas: **{len(config['classes'])}**  \nMetrik pengujian independen: **Akurasi {config['test_metrics']['accuracy']*100:.2f}% · Macro-F1 {config['test_metrics']['macro_f1']*100:.2f}%**")
st.caption("FishVision dikembangkan sebagai bagian dari implementasi penelitian tugas akhir.")
