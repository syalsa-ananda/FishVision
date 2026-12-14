from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from src.ui import apply_style, sidebar_brand, section_heading
from src.model_utils import load_config

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Evaluasi Model | FishVision", page_icon="📊", layout="wide")
apply_style(); sidebar_brand()
section_heading("Hasil Evaluasi Model", "Kinerja ViT-B/16 pada data pengujian independen.")
config = load_config()
m = config["test_metrics"]
metrics = [("Akurasi",m["accuracy"]),("Macro-Precision",m["macro_precision"]),
           ("Macro-Recall",m["macro_recall"]),("Macro-F1",m["macro_f1"])]
cols = st.columns(4)
for col,(label,value) in zip(cols,metrics):
    col.metric(label, f"{value*100:.2f}%")
st.caption(f"Jumlah data pengujian independen: {m.get('n', '—')} gambar.")

left, right = st.columns([1.05,1])
with left:
    st.markdown("### Confusion Matrix — Independent Test")
    pred_path = ROOT / "data" / "test_predictions.csv"
    if pred_path.exists():
        df = pd.read_csv(pred_path)
        true_col = next((c for c in ["true_label","label","actual","y_true","ground_truth"] if c in df.columns), None)
        pred_col = next((c for c in ["predicted_class","predicted_label","prediction","y_pred","predicted"] if c in df.columns), None)
        if true_col and pred_col:
            cm = confusion_matrix(df[true_col].astype(str), df[pred_col].astype(str), labels=config["classes"])
            fig, ax = plt.subplots(figsize=(6,4))
            ConfusionMatrixDisplay(cm, display_labels=config["classes"]).plot(
                ax=ax, cmap="Blues", colorbar=False, values_format="d"
            )
            ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
        else:
            st.warning(f"Kolom label pada CSV tidak dikenali. Kolom tersedia: {', '.join(df.columns)}")
    else:
        st.warning("data/test_predictions.csv tidak ditemukan.")
with right:
    st.markdown("### Classification Report")
    report = pd.DataFrame({
        "Kelas": config["classes"],
        "Precision": m["per_class_precision"],
        "Recall": m["per_class_recall"],
        "F1-score": m["per_class_f1"],
    })
    st.dataframe(report.style.format({c:"{:.2f}" for c in report.columns if c!="Kelas"}),
                 hide_index=True, use_container_width=True)

hist_path = ROOT / "data" / "final_training_history.csv"
if hist_path.exists():
    hist = pd.read_csv(hist_path)
    st.markdown("### Riwayat Pelatihan")
    loss_cols = [c for c in hist.columns if "loss" in c.lower()]
    if loss_cols:
        st.line_chart(hist[loss_cols])
    st.dataframe(hist, hide_index=True, use_container_width=True)
st.caption("Metrik ini berasal dari hasil eksperimen independent test; prediksi gambar unggahan tidak mengubah hasil evaluasi.")
