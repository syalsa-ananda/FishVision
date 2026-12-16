"""Komponen tampilan FishVision."""
import base64
from functools import lru_cache
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parents[1] / "assets"

PAGES = [
    ("app.py", "Beranda"),
    ("pages/1_Klasifikasi_Ikan.py", "Klasifikasi"),
    ("pages/2_Attention_Rollout.py", "Attention Rollout"),
    ("pages/3_Evaluasi_Model.py", "Evaluasi"),
    ("pages/4_Tentang_Penelitian.py", "Tentang"),
]

FISH = {
    "Cakalang": {
        "latin": "Katsuwonus pelamis",
        "ciri": "Badan gemuk berbentuk torpedo dengan beberapa garis gelap memanjang di sisi bawah dan perut.",
        "beda": "Garisnya lurus memanjang di bagian bawah badan, sedangkan corak Tongkol bergelombang di punggung.",
    },
    "Layang": {
        "latin": "Decapterus spp.",
        "ciri": "Badan ramping dan memanjang, perut keperakan, dengan sirip ekor yang sering berwarna kekuningan.",
        "beda": "Jauh lebih ramping daripada Cakalang dan Tongkol.",
    },
    "Tongkol": {
        "latin": "Euthynnus affinis dan Auxis spp.",
        "ciri": "Badan padat berbentuk torpedo dengan corak gelap bergelombang di punggung bagian belakang.",
        "beda": "Coraknya ada di punggung, sementara perutnya polos keperakan.",
    },
}


@lru_cache(maxsize=None)
def asset_uri(name):
    path = ASSETS / name
    kind = {"jpg": "jpeg", "png": "png", "webp": "webp"}[path.suffix[1:]]
    return f"data:image/{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def html(markup):
    # Baris diratakan agar Markdown tidak menganggap indentasi sebagai blok kode.
    st.markdown("".join(line.strip() + " " for line in markup.splitlines()), unsafe_allow_html=True)


def _wave(color):
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 240 40'>"
           f"<path d='M0 20 C40 -4 80 -4 120 20 S200 44 240 20' fill='none' stroke='{color}' stroke-width='2'/></svg>")
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


CSS = """
@import url('https://fonts.googleapis.com/css2?family=PT+Sans:wght@400;700&family=PT+Serif:ital,wght@0,400;0,700;1,400&display=swap');
:root { --navy:#12324A; --deep:#062338; --teal:#0C8C91; --leaf:#8DBB3F; --leaf-dark:#4F7A17; --mist:#F1F5EC; }
.stApp { background:#fff; color:var(--navy); }
.stMain { overflow-x:hidden; }
[data-testid="stElementContainer"]:has(style) { display:none; }
.stApp p, .stApp li, .stApp label, .stApp button { font-family:'PT Sans',sans-serif; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family:'PT Serif',serif; color:var(--navy); letter-spacing:0; }
header[data-testid="stHeader"] { display:none; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"],
[data-testid="stDecoration"], [data-testid="stToolbar"] { display:none; }
.stMainBlockContainer, .block-container { max-width:1100px; padding:.8rem 1.2rem 0 !important; }

/* navigasi */
.st-key-nav { background:var(--leaf); border-radius:999px; padding:.45rem 1rem; position:relative; z-index:5; }
.st-key-nav p { margin:0; }
.st-key-nav [data-testid="stMarkdownContainer"] { margin:0; }
.st-key-nav [data-testid="stHorizontalBlock"] { align-items:center; gap:.3rem; }
.st-key-nav a { justify-content:center; border-radius:999px; padding:.3rem .5rem; }
.st-key-nav a p { color:#fff; font-weight:700; font-size:.92rem; white-space:nowrap; }
.st-key-nav a:hover { background:rgba(6,35,56,.25); }
.brand { display:flex; align-items:center; gap:.5rem; font-family:'PT Serif',serif; font-weight:700; font-size:1.25rem; color:#fff; }
.brand img { width:40px; height:40px; object-fit:contain; background:#fff; border-radius:50%; padding:3px; }

/* hero */
.bleed { width:100vw; margin-left:calc(50% - 50vw); }
.hero { background-image:linear-gradient(to bottom, transparent min(25vw,420px), #062338 min(33.4vw,560px)), url('__BANNER__');
  margin-top:-5.4rem; padding:calc(min(33.4vw, 560px) + 1.6rem) 1rem 3.4rem; text-align:center;
  background-color:var(--deep); background-repeat:no-repeat; background-position:center top; background-size:max(100vw,900px) auto; }
.hero h1 { color:#fff !important; font-size:clamp(2rem,4.2vw,3.1rem); font-weight:400; line-height:1.2; margin:0; padding:0; }
.hero p { color:#CFE9EE; max-width:620px; margin:.8rem auto 0; font-size:1.05rem; }

/* busur ikan */
.arc { position:relative; width:100%; aspect-ratio:980/330; margin:0 auto; }
.arc .ring, .arc .bowl { position:absolute; top:0; border-radius:0 0 999px 999px / 0 0 100% 100%; }
.arc .ring { left:0; width:100%; height:100%; background:#E7EBE8; }
.arc .bowl { left:6%; width:88%; height:80%; background:var(--mist); box-shadow:inset 0 14px 22px rgba(6,35,56,.08); }
.arc .cap { position:absolute; left:50%; top:0; transform:translateX(-50%); background:var(--leaf); color:#fff;
  padding:.35rem 2.2rem .8rem; border-radius:0 0 999px 999px; font-size:clamp(.7rem,1.5vw,.9rem); font-weight:700; white-space:nowrap; }
.arc figure { position:absolute; width:23%; margin:0; text-align:center; opacity:.62; }
.arc figure img { width:100%; }
.arc figcaption { font-family:'PT Serif',serif; font-size:clamp(.75rem,1.7vw,1.05rem); }
.arc figure.on { opacity:1; }
.arc figure.on img { filter:drop-shadow(0 9px 8px rgba(6,35,56,.3)); }
.arc figure.on figcaption { color:var(--leaf-dark); font-weight:700; }
.arc .f0 { left:13.5%; top:18%; transform:rotate(9deg); }
.arc .f1 { left:38.5%; top:34%; }
.arc .f2 { left:63.5%; top:18%; transform:rotate(-9deg); }
.st-key-species { margin-top:-.4rem; }
.st-key-cta_hero { margin-top:.6rem; }
.st-key-species [data-testid="stElementContainer"] { width:100% !important; }
.st-key-species [data-testid="stButtonGroup"], .st-key-species [data-testid="stButtonGroup"] > div { display:flex; justify-content:center; width:100% !important; }

/* judul bagian */
.title { margin:2.6rem 0 1rem; }
.title h2 { font-weight:400; font-size:2rem; margin:0; padding:0; }
.title p { color:#5C7383; margin:.15rem 0 0; }
.wave { height:44px; margin:2.6rem 0 0; background:url('__WAVE__') repeat-x center / 240px 40px; }

.dish { display:grid; grid-template-columns:1fr 1.2fr; gap:2.2rem; align-items:center; }
.dish img { width:100%; filter:drop-shadow(0 14px 12px rgba(6,35,56,.22)); }
.dish h3 { font-size:2.2rem; color:var(--leaf-dark) !important; margin:0; padding:0; }
.dish em { font-family:'PT Serif',serif; color:#5C7383; }
.scores { display:flex; gap:2rem; flex-wrap:wrap; border-top:1px solid #DFE7DA; padding-top:.8rem; }
.scores b, .stats b { display:block; font-family:'PT Serif',serif; font-size:1.6rem; }
.scores span, .stats span { color:#5C7383; font-size:.86rem; }

.stats { display:grid; grid-template-columns:repeat(4,1fr); background:var(--mist); border-radius:999px; padding:1.1rem 2rem; text-align:center; }
.stats b { color:var(--navy); font-size:2rem; }

/* tombol, kartu, unggah */
.stApp [data-testid="stPageLink"] a[href] { border-radius:999px; }
[class*="st-key-cta"] a { background:var(--leaf-dark); justify-content:center; padding:.55rem 1.2rem; }
[class*="st-key-cta"] a p { color:#fff; font-weight:700; }
[class*="st-key-cta"] a:hover { background:var(--deep); }
[data-testid="stFileUploaderDropzone"] { background:var(--mist); border:2px dashed var(--leaf); border-radius:22px; padding:1.6rem; }
a:focus-visible, button:focus-visible { outline:3px solid #F2B63C !important; outline-offset:2px; }

/* halaman dalam */
.banner { margin-top:-5.4rem; padding:6.2rem 1rem 2.4rem; text-align:center;
  background:linear-gradient(rgba(6,35,56,.35),rgba(6,35,56,.9)), url('__BANNER__') center 30% / cover; }
.banner h1 { color:#fff !important; font-weight:400; font-size:clamp(1.8rem,3.6vw,2.6rem); margin:0; padding:0; }
.banner p { color:#D5ECF0; margin:.5rem auto 0; max-width:680px; }
.result { text-align:center; background:var(--mist); border-radius:28px; padding:1.4rem; }
.result img { width:80%; }
.result h2 { font-size:2.6rem; color:var(--leaf-dark) !important; margin:0; padding:0; }
.bar { display:grid; grid-template-columns:90px 1fr 70px; align-items:center; gap:.7rem; margin:.55rem 0; }
.bar i { display:block; height:10px; background:#E3EADD; border-radius:9px; overflow:hidden; }
.bar i u { display:block; height:100%; background:var(--leaf); }
.bar span:last-child { text-align:right; }

.foot { margin-top:3rem; padding:1.6rem 1rem; background:var(--deep); text-align:center; color:#B9D9E0; }

@media (max-width:760px) {
  .st-key-nav { border-radius:18px; }
  .st-key-nav [data-testid="stHorizontalBlock"] { flex-direction:row; flex-wrap:wrap; justify-content:center; }
  .st-key-nav [data-testid="stColumn"] { width:auto !important; flex:0 0 auto !important; min-width:0 !important; }
  .hero { margin-top:-8rem; padding-top:18.5rem; background-position:center top, center 6.5rem; background-size:100% 100%, 150% auto;
    background-image:linear-gradient(to bottom, #062338 6.5rem, transparent 9rem, transparent 15rem, #062338 18.5rem), url('__BANNER__'); }
  .hero br { display:none; }
  .st-key-cta_hero a { width:100%; }
  .banner { margin-top:-8rem; padding-top:10.5rem; }
  .dish { grid-template-columns:1fr; gap:.8rem; }
  .stats { grid-template-columns:1fr 1fr; gap:1rem; border-radius:28px; }
}
"""


def apply_style():
    css = CSS.replace("__WAVE__", _wave("#8DBB3F")).replace("__BANNER__", asset_uri("banner.jpg"))
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def navbar(active="Beranda"):
    i = [label for _, label in PAGES].index(active) + 2
    st.markdown(f"<style>.st-key-nav [data-testid='stColumn']:nth-child({i}) a {{ background:#062338; }}</style>",
                unsafe_allow_html=True)
    with st.container(key="nav"):
        cols = st.columns([1.7, 1, 1.1, 1.5, 1, 1])
        with cols[0]:
            html(f'<div class="brand"><img src="{asset_uri("logo_small.png")}" alt="">FishVision</div>')
        for col, (path, label) in zip(cols[1:], PAGES):
            with col:
                st.page_link(path, label=label)


def page_header(title, subtitle, active):
    apply_style()
    navbar(active)
    html(f'<div class="bleed banner"><h1>{title}</h1><p>{subtitle}</p></div>')


def section(title, subtitle=""):
    html(f'<div class="title"><h2>{title}</h2><p>{subtitle}</p></div>')


def probability_bars(names, probs):
    html("".join(
        f'<div class="bar"><span>{n}</span><i><u style="width:{p * 100:.2f}%"></u></i><span>{p * 100:.2f}%</span></div>'
        for n, p in zip(names, probs)))


def footer():
    html('<div class="bleed foot">FishVision, klasifikasi ikan tangkapan dengan Vision Transformer. '
         'Penelitian mahasiswa Informatika Universitas Halu Oleo, Kendari.</div>')
