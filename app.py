import streamlit as st

from src.model_utils import load_config
from src.ui import FISH, apply_style, asset_uri, footer, html, navbar, section

st.set_page_config(page_title="FishVision | Beranda", page_icon="🐟", layout="wide",
                   initial_sidebar_state="collapsed")
apply_style()
navbar()
config = load_config()
m = config["test_metrics"]
names = list(config["classes"])

html(f"""
<div class="bleed hero">
  <h1>Kenali ikan hasil tangkapan <br>dari satu foto</h1>
  <p>Unggah foto Cakalang, Layang, atau Tongkol. Vision Transformer menebak jenisnya
  dan menunjukkan bagian gambar yang ia perhatikan.</p>
</div>
""")
_, mid, _ = st.columns([2, 1.2, 2])
with mid, st.container(key="cta_hero"):
    st.page_link("pages/1_Klasifikasi_Ikan.py", label="Klasifikasikan foto ikan")

# Busur jenis ikan: digambar dulu di atas, dipilih lewat tombol di bawahnya.
arc_slot = st.empty()
with st.container(key="species"):
    selected = st.segmented_control("Pilih jenis ikan", names, default=names[0],
                                    label_visibility="collapsed") or names[0]
figures = "".join(
    f'<figure class="f{i}{" on" if n == selected else ""}">'
    f'<img src="{asset_uri(f"fish_{n.lower()}.webp")}" alt="Ilustrasi ikan {n}"><figcaption>{n}</figcaption></figure>'
    for i, n in enumerate(names))
with arc_slot:
    html(f'<div class="arc"><div class="ring"></div><div class="bowl"></div>'
         f'<div class="cap">Jenis yang dikenali</div>{figures}</div>')

i = names.index(selected)
info = FISH[selected]
section(f"Mengenal {selected}", "Ciri yang bisa diperiksa langsung pada ikan")
html(f"""
<div class="dish">
  <img src="{asset_uri(f'fish_{selected.lower()}.webp')}" alt="Ilustrasi ikan {selected}">
  <div>
    <h3>{selected}</h3><em>{info['latin']}</em>
    <p>{info['ciri']} {info['beda']}</p>
    <div class="scores">
      <div><b>{m['per_class_precision'][i] * 100:.1f}%</b><span>Precision</span></div>
      <div><b>{m['per_class_recall'][i] * 100:.1f}%</b><span>Recall</span></div>
      <div><b>{m['per_class_f1'][i] * 100:.1f}%</b><span>F1-score</span></div>
    </div>
  </div>
</div>
""")

html('<div class="wave"></div>')
section("Kinerja model", f"Diukur pada {m['n']} gambar uji yang tidak dipakai saat pelatihan")
html(f"""
<div class="stats">
  <div><b>{m['accuracy'] * 100:.2f}%</b><span>Akurasi</span></div>
  <div><b>{m['macro_f1'] * 100:.2f}%</b><span>Macro-F1</span></div>
  <div><b>{config['dataset_n']}</b><span>Gambar dalam dataset</span></div>
  <div><b>ViT-B/16</b><span>Arsitektur</span></div>
</div>
""")

section("Lihat lebih jauh")
for col, (path, label, desc) in zip(st.columns(3), [
    ("pages/2_Attention_Rollout.py", "Buka Attention Rollout", "Peta area gambar yang paling diperhatikan model."),
    ("pages/3_Evaluasi_Model.py", "Buka hasil evaluasi", "Confusion matrix, metrik per kelas, dan riwayat pelatihan."),
    ("pages/4_Tentang_Penelitian.py", "Baca tentang penelitian", "Tujuan, metode, dan dataset yang digunakan."),
]):
    with col:
        st.write(desc)
        with st.container(key=f"cta_{label.split()[-1]}"):
            st.page_link(path, label=label)
footer()
