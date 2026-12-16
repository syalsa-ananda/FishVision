import streamlit as st

from src.model_utils import load_config
from src.ui import footer, page_header, section

st.set_page_config(page_title="Tentang Penelitian | FishVision", page_icon="🐟", layout="wide",
                   initial_sidebar_state="collapsed")
page_header("Tentang penelitian",
            "Klasifikasi jenis ikan tangkapan dengan ViT-B/16 dan interpretabilitas Attention Rollout.", "Tentang")
config = load_config()
m = config["test_metrics"]

section("Tujuan")
st.write("Mengembangkan sistem klasifikasi citra untuk mengenali Cakalang, Layang, dan Tongkol.")
section("Metode")
st.write("Fine-tuning Vision Transformer ViT-B/16. Attention Rollout menggabungkan perhatian dari seluruh lapisan "
         "Transformer untuk menunjukkan patch gambar yang relatif paling diperhatikan. Peta tersebut membantu "
         "interpretasi, tetapi tidak membuktikan sebab-akibat.")
section("Dataset")
st.write(f"{config['dataset_n']} citra dari dokumentasi sendiri dan sumber online dengan distribusi kelas tidak seimbang. "
         f"Sebanyak {config['development_n']} citra untuk pengembangan dan {config['test_n']} citra untuk pengujian independen.")
section("Hasil")
st.write(f"Akurasi **{m['accuracy'] * 100:.2f}%** dan Macro-F1 **{m['macro_f1'] * 100:.2f}%** pada data uji independen.")
footer()
