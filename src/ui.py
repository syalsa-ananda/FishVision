from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

def apply_style():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: Inter, sans-serif; }
    .stApp { background: #f1f7fa; color: #102b43; }
    [data-testid="stHeader"] { background: rgba(241,247,250,.92); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg,#061b2d 0%,#0b3048 100%); }
    [data-testid="stSidebar"] * { color: #f3fbff; }
    [data-testid="stSidebar"] [data-testid="stImage"] { margin-bottom: .3rem; }
    h1,h2,h3,h4 { color: #102b43; font-weight: 750; letter-spacing: -.025em; }
    .hero-copy { background: linear-gradient(115deg,#071d31 0%,#07566a 72%,#0c8c91 100%);
      border-radius: 0 0 20px 20px; padding: 1.5rem 2rem 1.8rem; margin: -1rem 0 1.2rem; color:white; }
    .hero-copy h1 { color:white; font-size:2.8rem; margin:.25rem 0; }
    .hero-copy p { color:#e0f3f5; font-size:1.02rem; max-width:850px; margin-bottom:0; }
    .eyebrow { color:#71e5d6; font-weight:800; letter-spacing:.12em; font-size:.76rem; }
    .section-kicker { color:#0b8e8e; font-size:.76rem; font-weight:800; letter-spacing:.1em; text-transform:uppercase; }
    .metric-card { background:white; border:1px solid #dce9ef; border-radius:16px; padding:1.05rem;
      min-height:116px; box-shadow:0 5px 18px rgba(10,45,65,.045); }
    .metric-label { color:#557080; font-size:.82rem; font-weight:650; }
    .metric-value { color:#08283d; font-size:1.72rem; line-height:1.4; font-weight:850; }
    .metric-note { color:#718896; font-size:.76rem; }
    .feature-card { background:white; border:1px solid #dce9ef; border-radius:17px; padding:1.15rem;
      min-height:170px; box-shadow:0 5px 18px rgba(10,45,65,.04); }
    .feature-card h3 { font-size:1.12rem; margin:.45rem 0; }
    .feature-card p { color:#617989; font-size:.9rem; }
    .feature-icon { font-size:1.6rem; }
    .notice { background:#dceef7; color:#174b69; padding:1rem 1.15rem; border-radius:12px; margin-top:1rem; }
    .panel { background:white; border:1px solid #dce9ef; border-radius:16px; padding:1rem 1.1rem; }
    [data-testid="stMetric"] { background:white; border:1px solid #dce9ef; border-radius:13px; padding:13px; }
    div.stButton > button[kind="primary"] { background:#0b9f99; color:white; border:0; border-radius:10px; font-weight:700; }
    div.stButton > button[kind="primary"]:hover { background:#087d7a; color:white; }
    [data-testid="stFileUploader"] { background:white; border:1px dashed #83b8c2; border-radius:14px; padding:.5rem; }
    hr { border-color:#dce9ef; }
    </style>
    """, unsafe_allow_html=True)

def sidebar_brand():
    with st.sidebar:
        logo = ROOT / "assets" / "fishvision_logo.png"
        if logo.exists():
            st.image(str(logo), use_container_width=True)
        else:
            st.markdown("## 🐟 FishVision")
        st.markdown("<div style='text-align:center;color:#b9dce5;font-size:.78rem;margin-top:-8px'>FISH CLASSIFICATION SYSTEM</div>",
                    unsafe_allow_html=True)
        st.divider()
        st.markdown("**Model**  \nViT-B/16")
        st.markdown("**Kelas**  \nCakalang • Layang • Tongkol")
        st.markdown("<div style='color:#8eb9c7;font-size:.72rem;margin-top:1.5rem'>VISION TRANSFORMER · ATTENTION ROLLOUT</div>",
                    unsafe_allow_html=True)

def section_heading(title, subtitle=None):
    st.markdown(f'<div class="section-kicker">FISHVISION</div><h2 style="margin:.1rem 0">{title}</h2>',
                unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)
