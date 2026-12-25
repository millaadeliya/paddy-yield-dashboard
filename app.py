# =============================================================================
# DASHBOARD PREDIKSI HASIL PANEN PADI - VERSI 2 (menu di samping)
# Jalankan: streamlit run app.py   (perlu streamlit >= 1.36)
#
# Letakkan di folder yang sama:
#   .streamlit/config.toml   -> tema dasar
#   hasil_notebook.json      -> agar angka sama dengan notebook & langsung tampil
#
# Yang sering diubah ada di BAGIAN 1: WARNA, UKURAN, dan TEKS.
# Susunan menu samping ada di bagian paling bawah (MENU).
# =============================================================================
import base64
import html
import io
import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import gpytorch
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightgbm import LGBMRegressor
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from tabdpt import TabDPTRegressor
from tabm import TabM
from torch.utils.data import DataLoader, TensorDataset

# =============================================================================
# BAGIAN 1. PENGATURAN: WARNA, UKURAN, TEKS
# =============================================================================
SHEET_ID = "1iju2bPCwPx1i2EOz57ac4IAxV4bcipCBwE4nN7nGpk0"
FILE_HASIL = Path(__file__).with_name("hasil_notebook.json")

ALL_MODEL_NAMES = [
    "LGBM Baseline",
    "LGBM Tuned",
    "DKL Baseline",
    "DKL Tuned",
    "TabM Baseline",
    "TabM Tuned",
    "TabDPT",
]

# Warna air irigasi dan langit di atas petak sawah.
# Jika diubah, samakan juga .streamlit/config.toml.
WARNA = {
    "c_primary": "#1F6FB2",  # biru air: batang grafik, tombol, tautan
    "c_dark": "#0F3350",  # biru tua: sidebar, judul, angka
    "c_accent": "#D95F3B",  # jingga bata: hal yang disorot
    "c_second": "#0E9A8A",  # hijau toska: residual
    "c_neutral": "#7B61B8",  # ungu: data kategorik
    "c_low": "#9CC8EA",  # biru muda: nilai fitur rendah (SHAP)
    "c_text": "#24394B",
    "c_redup": "#566B7D",  # keterangan
    "c_bg": "#FFFFFF",
    "c_panel": "#F1F6FA",  # panel isian, kepala tabel
    "c_border": "#D5E1EA",
}

UKURAN = {
    "font": "Plus Jakarta Sans",
    "lebar_isi": 1240,  # lebar maksimum isi halaman (px)
    "lebar_sidebar": 272,
    "g_font": 13,
    "g_title": 16,
    "g_bins": 30,
    "g_point": 7,
    "g_opacity": 0.6,
    "n_rows": 15,  # baris pratinjau data
    "n_top": 12,  # jumlah prediktor teratas pada SHAP
    "model_awal": "TabDPT",
}

# {model}, {target}, {fitur} diisi otomatis
TEKS = {
    "merek": "Prediksi Panen Padi",
    "judul": "Berapa hasil panen dari lahan ini?",
    "subjudul": "Pelajari pola data budidaya padi, bandingkan LightGBM, DKL, TabM, dan TabDPT, "
    "lalu perkirakan hasil panen dari kondisi lahan.",
    "ajakan": "Coba prediksi panen",
    "ajakan_2": "Lihat perbandingan model",
    # Introduction
    "latar_isi": "Padi adalah sumber pangan pokok di Indonesia. Perkiraan hasil panen membantu petani "
    "merencanakan kebutuhan pupuk, tenaga kerja, dan penjualan sebelum masa panen tiba.\n\n"
    "Masalahnya, hasil panen dipengaruhi banyak hal sekaligus: luas lahan, benih, pupuk, hujan, suhu, "
    "angin, dan kelembapan. Pengaruh gabungannya sulit diperkirakan hanya dari pengalaman.\n\n"
    "Dashboard ini memakai machine learning untuk mempelajari pola dari data budidaya padi, lalu "
    "memperkirakan total hasil panen (Kg) dan menjelaskan variabel yang paling berpengaruh.",
    "tujuan_isi": "- Mengenali pola hasil panen lewat eksplorasi data.\n"
    "- Membandingkan empat model dalam tujuh skenario (baseline dan tuned).\n"
    "- Menjelaskan prediksi model dengan SHAP sampai ke variabel asli.\n"
    "- Menyediakan simulasi hasil panen dari kondisi lahan yang dimasukkan pengguna.",
    "alur_isi": "1. **Pembersihan data:** hapus duplikat, kolom konstan, serta Agriblock, Variety, dan Trash.\n"
    "2. **Pembagian data:** 80% data latih dan 20% data uji.\n"
    "3. **Grouped PCA:** variabel sejenis diringkas per kelompok, dipelajari dari data latih saja.\n"
    "4. **Pelatihan model:** LightGBM, DKL, TabM, dan TabDPT.\n"
    "5. **Evaluasi dan interpretasi:** RMSE, MAE, R², lalu SHAP.",
    # Keterangan di bawah judul halaman
    "ket_kamus": "Cari arti, satuan, dan rentang tiap variabel. Angkanya dihitung langsung dari data bersih.",
    "ket_dash": "Pilih variabel dan jenis tanah. Semua angka dan grafik di bawahnya ikut berubah.",
    "ket_eda": "Isi data bersih, uji statistik fitur kategorik, dan korelasi fitur numerik dengan hasil panen.",
    "ket_model": "Empat model diuji dalam tujuh skenario pada data uji yang sama.",
    "ket_shap": "SHAP menunjukkan berapa Kg sebuah fitur menaikkan atau menurunkan prediksi dibanding "
    "rata-rata prediksi. SHAP komponen PCA dikembalikan ke prediktor asli memakai loading dan nilai fiturnya.",
    "ket_sim": "Isi kondisi lahan, pilih model, lalu jalankan prediksi.",
    "ket_export": "Unduh data, hasil evaluasi, dan riwayat simulasi.",
    # Lain-lain
    "sim_ket": "Nilai awal: median (numerik) dan modus (kategorik). Isian dibatasi sesuai rentang pada data.",
    "sim_kosong": "Hasil prediksi akan tampil di sini setelah tombol ditekan.",
    "sim_ekspor_kosong": "Belum ada simulasi. Setiap prediksi yang dijalankan otomatis tersimpan di sini.",
    "sim_ekspor_ket": "Tiap kolom adalah satu simulasi. Riwayat hilang saat halaman dimuat ulang, jadi unduh dulu.",
    "diag_ket": "Jika hasil_notebook.json tersedia, prediksi diambil langsung dari notebook. Jika tidak, "
    "DKL, TabM, dan TabDPT dilatih dulu sehingga butuh waktu lebih lama.",
}

INFO_MODEL = {
    "LightGBM": "Gabungan banyak pohon keputusan yang dibangun bertahap; tiap pohon memperbaiki kesalahan pohon sebelumnya.",
    "DKL": "Deep Kernel Learning: jaringan saraf meringkas variabel, lalu Gaussian Process membuat prediksi.",
    "TabM": "Jaringan saraf untuk data tabel yang meniru banyak model sekaligus dan merata-ratakan prediksinya.",
    "TabDPT": "Model yang sudah dilatih pada banyak data tabel, lalu memakai data latih sebagai contoh saat memprediksi.",
}

C = {**WARNA, **UKURAN}

# =============================================================================
# BAGIAN 2. HALAMAN & ALAT BANTU
# =============================================================================
st.set_page_config(
    page_title=TEKS["merek"], page_icon="🌾", layout="wide", initial_sidebar_state="auto"
)
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_versi = tuple(int(x) for x in st.__version__.split(".")[:2])
LEBAR = {"width": "stretch"} if _versi >= (1, 50) else {"use_container_width": True}


def panel(nama, induk=st):
    """Kotak berlatar biru muda untuk isian dan catatan (gaya: .st-key-panel_...)."""
    return induk.container(key=f"panel_{nama}") if _versi >= (1, 39) else induk.container(border=True)


def campur(a, b, t):
    """Campuran dua warna hex: t=0 -> a, t=1 -> b."""
    pa, pb = (([int(h[i : i + 2], 16) for i in (1, 3, 5)]) for h in (a, b))
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(pa, pb))


def kepala(judul, keterangan):
    st.markdown(
        f'<div class="kepala"><h1>{html.escape(judul)}</h1><p>{html.escape(keterangan)}</p></div>',
        unsafe_allow_html=True,
    )


def deret_angka(daftar):
    """Satu baris angka ringkas dengan garis pemisah. daftar: [(angka, keterangan), ...]"""
    isi = "".join(
        f'<div><div class="ket">{html.escape(str(k))}</div><div class="angka">{html.escape(str(a))}</div></div>'
        for a, k in daftar
    )
    st.markdown(f'<div class="deret">{isi}</div>', unsafe_allow_html=True)


# =============================================================================
# BAGIAN 3. GAYA (CSS)
# =============================================================================
def svg_petak():
    """Petak sawah dilihat dari udara, dipisahkan pematang dan satu saluran irigasi."""
    rng = np.random.default_rng(7)
    kol, bar, lebar, tinggi = 7, 5, 640, 400
    x = np.linspace(-50, lebar + 50, kol + 1)[None, :] + rng.uniform(-24, 24, (bar + 1, kol + 1))
    y = np.linspace(-40, tinggi + 40, bar + 1)[:, None] + rng.uniform(-16, 16, (bar + 1, kol + 1))
    x += np.arange(bar + 1)[:, None] * 16 - 40
    y += np.arange(kol + 1)[None, :] * -9 + 30
    x[:, 4:] += 34  # celah untuk saluran irigasi
    warna = [C["c_primary"], C["c_second"], "#2F86C6", "#57B5A6", "#8CC4E4", "#E9B44C", C["c_second"]]
    isi = [f'<rect width="{lebar}" height="{tinggi}" fill="#E4EFF6"/>']
    saluran = " ".join(f"{(x[i, 3] + x[i, 4]) / 2 + (0 if 0 < i < bar else 0):.0f},{y[i, 3]:.0f}" for i in range(bar + 1))
    for i in range(bar):
        for j in range(kol):
            if j == 3:
                continue
            sudut = np.array([[x[a, b], y[a, b]] for a, b in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))])
            sudut = sudut.mean(0) + (sudut - sudut.mean(0)) * 0.93
            w = warna[rng.integers(len(warna))]
            titik = " ".join(f"{a:.0f},{b:.0f}" for a, b in sudut)
            isi.append(f'<polygon points="{titik}" fill="{w}" stroke="{w}" stroke-width="5" stroke-linejoin="round"/>')
            n = int(rng.integers(5, 9))  # barisan tanam
            for t in np.linspace(0.1, 0.9, n):
                p = sudut[0] + (sudut[3] - sudut[0]) * t
                q = sudut[1] + (sudut[2] - sudut[1]) * t
                p, q = p + (q - p) * 0.05, q + (p - q) * 0.05
                isi.append(
                    f'<line x1="{p[0]:.0f}" y1="{p[1]:.0f}" x2="{q[0]:.0f}" y2="{q[1]:.0f}" '
                    f'stroke="{campur(w, "#FFFFFF", 0.38)}" stroke-width="2" stroke-dasharray="1 6" stroke-linecap="round"/>'
                )
    isi.append(f'<polyline points="{saluran}" fill="none" stroke="{C["c_dark"]}" stroke-width="34" stroke-linejoin="round"/>')
    isi.append(f'<polyline points="{saluran}" fill="none" stroke="#5FA9D8" stroke-width="22" stroke-linejoin="round"/>')
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {lebar} {tinggi}" '
        f'preserveAspectRatio="xMidYMid slice">{"".join(isi)}</svg>'
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def buat_css():
    font = C["font"]
    variabel = f"""
    @import url('https://fonts.googleapis.com/css2?family={font.replace(' ', '+')}:wght@400;500;600;700&display=swap');
    :root {{
        --utama: {C['c_primary']}; --tua: {C['c_dark']}; --aksen: {C['c_accent']};
        --teks: {C['c_text']}; --redup: {C['c_redup']}; --latar: {C['c_bg']};
        --panel: {C['c_panel']}; --garis: {C['c_border']};
        --huruf: '{font}', 'Segoe UI', sans-serif;
    }}
    [data-testid="stMainBlockContainer"] {{ max-width: {C['lebar_isi']}px; }}
    section[data-testid="stSidebar"][aria-expanded="true"] {{
        width: {C['lebar_sidebar']}px !important; min-width: {C['lebar_sidebar']}px !important;
    }}
    """
    return variabel + """
    .stApp, .stApp :is(h1, h2, h3, h4, p, li, label, input, textarea, button, td, th, a, summary),
    .deret, .hasil, .hero, .info-data { font-family: var(--huruf); }
    .stApp { background: var(--latar); color: var(--teks); }
    header[data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { padding: 44px 40px 72px; }
    .stApp [data-testid="stMain"] [data-testid="stMarkdownContainer"] :is(p, li) { font-size: 16px; line-height: 1.65; }
    .stApp [data-testid="stMain"] :is(h2, h3) {
        color: var(--tua); font-size: 22px; font-weight: 700; letter-spacing: -.01em; padding: 20px 0 4px;
    }
    .stApp [data-testid="stMain"] [data-testid="stWidgetLabel"] p { font-size: 14px; font-weight: 500; line-height: 1.4; }
    .stApp [data-testid="stMain"] [data-testid="stCaptionContainer"] p { font-size: 14px; color: var(--redup); line-height: 1.5; }
    .stApp [data-testid="stMain"] [data-testid="stCaptionContainer"] { opacity: 1; color: var(--redup); }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] { background: var(--tua); border-right: 0; }
    [data-testid="stSidebarHeader"] { padding: 22px 0 14px; height: auto; align-items: center; }
    [data-testid="stSidebarHeader"] :is([data-testid="stLogoSpacer"], [data-testid="stSidebarLogo"]) { flex: none; margin: 0; }
    [data-testid="stSidebarHeader"] [data-testid="stSidebarLogo"] { height: 34px; width: auto; max-width: none; margin: 0; }
    [data-testid="stSidebarHeader"] > :first-child { margin-left: 0; padding-left: 0; }
    section[data-testid="stSidebar"] :is([data-testid="stNavSectionHeader"], [data-testid="stNavSectionHeader"] *) {
        color: #9FBBD0; font-size: 13px; font-weight: 500;
    }
    [data-testid="stSidebarNavLink"] {
        padding: 7px 12px; border-radius: 8px; margin: 1px 0; min-height: 0; height: 38px; background: transparent;
    }
    [data-testid="stSidebarNavLink"] :is(span, p) { color: #DCE8F1; font-size: 15px; }
    [data-testid="stSidebarNavLink"]:hover { background: rgba(255,255,255,.09); }
    [data-testid="stSidebarNavLink"][aria-current="page"] { background: #FFFFFF; }
    [data-testid="stSidebarNavLink"][aria-current="page"] :is(span, p) { color: var(--tua); font-weight: 600; }
    [data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] { color: var(--aksen); }
    section[data-testid="stSidebar"] a:focus-visible { outline: 2px solid #FFFFFF; outline-offset: 2px; }
    [data-testid="stSidebarCollapseButton"] :is(button, span) { color: #DCE8F1; }
    .info-data { border-top: 1px solid rgba(255,255,255,.16); padding-top: 16px; font-size: 13px; color: #B9CEDE; }
    .info-data div { display: flex; justify-content: space-between; gap: 12px; padding: 3px 0; }
    .info-data b { color: #FFFFFF; font-weight: 600; text-align: right; }

    /* ---- Kepala halaman & pembuka ---- */
    .kepala { border-bottom: 1px solid var(--garis); padding-bottom: 20px; margin-bottom: 16px; }
    .stApp .kepala h1 { font-size: 34px; font-weight: 700; color: var(--tua); letter-spacing: -.02em; padding: 0; line-height: 1.2; }
    .stApp [data-testid="stMain"] .kepala p { color: var(--redup); margin: 8px 0 0; max-width: 72ch; }
    .hero { display: grid; grid-template-columns: 1.05fr 1fr; gap: 48px; align-items: center; margin-bottom: 4px; }
    .stApp .hero h1 {
        font-size: 48px; font-weight: 700; line-height: 1.1; letter-spacing: -.03em; color: var(--tua);
        padding: 0; text-wrap: balance;
    }
    .stApp [data-testid="stMain"] .hero p { font-size: 18px; color: var(--redup); margin: 18px 0 0; max-width: 46ch; }
    .hero .gambar { height: 320px; border-radius: 4px 72px 4px 4px; background-size: cover; background-position: center; }

    /* ---- Deret angka ---- */
    .deret {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px 0;
        margin: 16px 0 12px;
    }
    .deret > div { padding: 2px 24px; border-left: 1px solid var(--garis); }
    .deret > div:first-child { border-left: 3px solid var(--aksen); }
    .deret .ket { color: var(--redup); font-size: 14px; line-height: 1.4; }
    .deret .angka { color: var(--tua); font-size: 28px; font-weight: 700; line-height: 1.35; letter-spacing: -.01em; overflow-wrap: anywhere; }

    /* ---- Panel isian & catatan ---- */
    [class*="st-key-panel_"] { background: var(--panel); border-radius: 12px; padding: 20px 24px 24px; }
    .st-key-panel_batas { background: #FCF1EC; }
    [class*="st-key-baris_"] { border-bottom: 1px solid var(--garis); padding: 12px 0 16px; }
    .stApp :is([data-testid="stNumberInputContainer"], [data-testid="stSelectbox"] div[role="group"],
        div[data-baseweb="select"] > div, [data-testid="stTextInputRootElement"]) {
        background: #FFFFFF; border: 1px solid #B9CAD7; border-radius: 8px;
    }
    .stApp :is([data-testid="stNumberInputContainer"], [data-testid="stSelectbox"] div[role="group"],
        div[data-baseweb="select"] > div, [data-testid="stTextInputRootElement"]):focus-within { border-color: var(--utama); }

    /* ---- Tombol & tautan ---- */
    :is(div.stButton, div.stDownloadButton) button {
        border-radius: 8px; padding: 8px 16px; border: 1px solid #B9CAD7; background: #FFFFFF; color: var(--tua);
    }
    :is(div.stButton, div.stDownloadButton) button p { font-weight: 600; }
    :is(div.stButton, div.stDownloadButton) button:hover { border-color: var(--utama); color: var(--utama); }
    div.stButton button[kind="primary"] { background: var(--utama); border-color: var(--utama); color: #FFFFFF; }
    div.stButton button[kind="primary"]:hover { background: var(--tua); border-color: var(--tua); color: #FFFFFF; }
    .stApp button:focus-visible { outline: 2px solid var(--aksen); outline-offset: 2px; }
    .st-key-ajakan [data-testid="stPageLink"] a { border-radius: 8px; padding: 10px 18px; border: 1px solid #B9CAD7; }
    .st-key-ajakan [data-testid="stPageLink"] a p { font-weight: 600; color: var(--tua); }
    .st-key-ajakan .st-key-ajakan_utama a { background: var(--utama); border-color: var(--utama); }
    .st-key-ajakan .st-key-ajakan_utama a:hover { background: var(--tua); }
    .st-key-ajakan .st-key-ajakan_utama a :is(p, span) { color: #FFFFFF; }

    /* ---- Tab ---- */
    .stApp [role="tab"] p { font-size: 15px !important; }
    .stApp [role="tab"][aria-selected="true"] p { font-weight: 600; }

    /* ---- Tabel ---- */
    .tabel { overflow: auto; margin: 6px 0 20px; border: 1px solid var(--garis); border-radius: 8px; scrollbar-width: thin; }
    .tabel:focus-visible { outline: 2px solid var(--utama); outline-offset: 2px; }
    .stApp .tabel table { width: 100%; margin: 0; border: 0; border-collapse: separate; border-spacing: 0; }
    .stApp .tabel :is(th, td) {
        border: 0; border-bottom: 1px solid var(--garis); padding: 11px 16px; font-size: 14px;
        text-align: left; white-space: nowrap; color: var(--teks); font-variant-numeric: tabular-nums;
    }
    .stApp .tabel th { position: sticky; top: 0; z-index: 2; background: var(--panel); color: var(--tua); font-weight: 600; }
    .stApp .tabel .n { text-align: right; }
    .stApp .tabel td.n { position: relative; }
    .stApp .tabel td.no { color: var(--redup); }
    .stApp .tabel td.utama { font-weight: 600; color: var(--tua); }
    .stApp .tabel td.bebas { white-space: normal; min-width: 300px; line-height: 1.6; }
    .stApp .tabel td.bebas:has(.nilai) { min-width: 130px; }
    .tabel .nilai { display: block; text-align: right; }
    .tabel td i { position: absolute; right: 16px; bottom: 4px; height: 3px; border-radius: 2px; max-width: calc(100% - 32px); background: var(--utama); opacity: .55; }
    .tabel .par { display: inline-block; margin-right: 14px; white-space: nowrap; font-size: 13px; color: var(--redup); }
    .tabel .par b { color: var(--tua); font-weight: 600; }
    .tabel .redup { color: var(--redup); }
    .tabel .t-ya { color: #0D6B65; font-weight: 600; }
    .tabel .t-tidak { color: var(--redup); }
    .stApp .tabel tbody tr:hover td { background: #F7FAFC; }
    .stApp .tabel tr.juara td { background: #FCF1EC; font-weight: 600; }
    .stApp .tabel tr.juara td:first-child { box-shadow: inset 3px 0 0 var(--aksen); }
    .stApp .tabel tbody tr:last-child td { border-bottom: 0; }

    /* ---- Hasil simulasi ---- */
    .hasil { border-radius: 12px; background: var(--tua); color: #FFFFFF; padding: 24px 26px; }
    .hasil .angka { font-size: 46px; font-weight: 700; line-height: 1.15; letter-spacing: -.02em; }
    .hasil small { font-size: 20px; font-weight: 500; }
    .hasil dl { margin: 16px 0 0; border-top: 1px solid rgba(255,255,255,.2); padding-top: 12px; }
    .hasil dl div { display: flex; justify-content: space-between; gap: 16px; padding: 4px 0; font-size: 14px; }
    .hasil dt { color: #C5D8E6; font-weight: 400; }
    .hasil dd { margin: 0; font-weight: 600; text-align: right; }

    @media (max-width: 760px) {
        [data-testid="stMainBlockContainer"] { padding: 64px 18px 48px; }
        .hero { grid-template-columns: 1fr; gap: 24px; }
        .hero .gambar { height: 150px; order: -1; border-top-right-radius: 40px; }
        .stApp .hero h1 { font-size: 34px; }
        .hero { margin-bottom: 20px; }
        .stApp .kepala h1 { font-size: 28px; }
        .deret { grid-template-columns: 1fr 1fr; }
        .deret > div { padding: 2px 14px; }
        .deret .angka { font-size: 22px; }
        [class*="st-key-panel_"] { padding: 16px; }
    }
    """


st.markdown(f"<style>{buat_css()}</style>", unsafe_allow_html=True)


# =============================================================================
# BAGIAN 4. GRAFIK & TABEL
# =============================================================================
def tampil(fig, wadah=st, key=None, tinggi=400):
    fig.update_layout(
        height=int(fig.layout.height or tinggi),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=f"{C['font']}, sans-serif", size=C["g_font"], color=C["c_redup"]),
        title_font=dict(size=C["g_title"], color=C["c_dark"], weight=600),
        xaxis_title_font_size=C["g_font"],
        yaxis_title_font_size=C["g_font"],
        title_x=0,
        title_xanchor="left",
        margin=dict(t=56, l=8, b=56, r=fig.layout.margin.r or 16),
        hoverlabel=dict(bgcolor=C["c_dark"], bordercolor=C["c_dark"], font=dict(color="#FFFFFF")),
        separators=".,",
        barcornerradius=4,
    )
    mendatar = any(t.type == "bar" and t.orientation == "h" for t in fig.data)
    fig.update_xaxes(showgrid=mendatar, gridcolor=C["c_border"], zeroline=False, automargin=True)
    fig.update_yaxes(showgrid=not mendatar, gridcolor=C["c_border"], zeroline=False, automargin=True)
    wadah.plotly_chart(fig, theme=None, key=key, config={"displaylogo": False}, **LEBAR)


def grafik_batang(nama, nilai, judul, fmt=",.0f", satuan="Rata-rata |SHAP| (Kg)", sorot=False, warna=None):
    """Batang mendatar, terbesar/terbaik di atas. sorot: hanya batang teratas berwarna penuh."""
    nama, nilai = list(nama)[::-1], list(nilai)[::-1]
    warna = warna or C["c_primary"]
    if sorot:
        warna = [C["c_low"]] * (len(nama) - 1) + [C["c_primary"]]
    fig = go.Figure(
        go.Bar(
            x=nilai,
            y=nama,
            orientation="h",
            marker_color=warna,
            text=[format(v, fmt) for v in nilai],
            textposition="outside",
            textfont_color=C["c_text"],
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:" + fmt + "}<extra></extra>",
        )
    )
    fig.update_layout(
        title=judul, height=150 + 30 * len(nama), margin=dict(r=70), bargap=max(0.35, 1 - 0.13 * len(nama)), xaxis_title=satuan
    )
    return fig


def grafik_sebaran_shap(res, feat, judul):
    rng = np.random.default_rng(42)
    fig = go.Figure()
    urut = feat.iloc[::-1].reset_index(drop=True)
    for i, row in urut.iterrows():
        x_raw, s = res["X"][row["kolom"]], res["shap"][row["kolom"]]
        y = i + rng.uniform(-0.26, 0.26, len(s))
        if isinstance(x_raw.dtype, pd.CategoricalDtype):
            marker = dict(size=C["g_point"], color=C["c_neutral"], opacity=0.8)
        else:
            span = x_raw.max() - x_raw.min()
            marker = dict(
                size=C["g_point"],
                opacity=0.8,
                color=(x_raw - x_raw.min()) / (span if span > 0 else 1),
                colorscale=[[0, C["c_low"]], [1, C["c_dark"]]],
                cmin=0,
                cmax=1,
                showscale=False,
            )
        fig.add_trace(
            go.Scatter(
                x=s,
                y=y,
                mode="markers",
                marker=marker,
                customdata=x_raw.astype(str),
                hovertemplate=row["Fitur"] + " = %{customdata}<br>SHAP: %{x:+,.0f} Kg<extra></extra>",
                showlegend=False,
            )
        )
    for nm, col in [("Nilai rendah", C["c_low"]), ("Nilai tinggi", C["c_dark"]), ("Kategorik", C["c_neutral"])]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=nm, marker=dict(size=9, color=col)))
    fig.add_vline(x=0, line_color="#8FA3B3", line_width=1)
    fig.update_layout(
        title=judul,
        height=210 + 30 * len(urut),
        legend=dict(orientation="h", y=-0.24 if len(urut) < 12 else -0.18),
        xaxis_title="Turun ← SHAP (Kg) → naik",
        yaxis=dict(tickvals=list(range(len(urut))), ticktext=urut["Fitur"].tolist()),
    )
    return fig


def histogram(data, x, judul, bins=None, warna=None, label=None):
    fig = px.histogram(
        data, x=x, nbins=bins or C["g_bins"], title=judul, labels=label or {},
        color_discrete_sequence=[warna or C["c_primary"]],
    )
    fig.update_traces(marker_line=dict(color=C["c_bg"], width=2))
    fig.update_yaxes(title_text="Jumlah data")
    return fig


def format_sel(v, fmt=None):
    if pd.isna(v):
        return "–"
    if fmt:
        return format(v, fmt)
    teks = f"{v:,.4f}"
    return teks.rstrip("0").rstrip(".")


def tabel(df, batang=(), skala=None, fmt=None, nama=None, nomor=False, sorot_baris=None, tinggi=520, mentah=()):
    """Tabel bergaya panel gelap yang mengikuti tema.

    batang: kolom angka yang diberi garis nilai; skala: data acuan nilai maksimumnya.
    mentah: kolom yang isinya sudah berupa HTML aman.
    fmt: format angka per kolom; nama: judul kolom pengganti; sorot_baris: indeks baris yang ditonjolkan.
    """
    fmt, nama = fmt or {}, nama or {}
    skala = df if skala is None else skala
    angka = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    kanan = angka | {c for c in mentah if len(df) and 'class="nilai"' in str(df[c].iloc[0])}
    maks = {c: skala[c].abs().max() for c in batang if c in angka}
    kepala = "".join(
        f'<th class="{"n" if c in kanan else ""}">{html.escape(str(nama.get(c, c)))}</th>' for c in df.columns
    )
    if nomor:
        kepala = '<th class="n">No</th>' + kepala
    isi = []
    for i, (_, baris) in enumerate(df.iterrows()):
        sel = [f'<td class="n no">{i + 1}</td>'] if nomor else []
        for j, c in enumerate(df.columns):
            v = baris[c]
            if c in mentah:
                sel.append(f'<td class="bebas">{v}</td>')
            elif c in angka:
                garis = ""
                if maks.get(c, 0) > 0 and not pd.isna(v):
                    garis = f'<i style="width:{min(abs(v) / maks[c], 1) * 100:.1f}%"></i>'
                sel.append(f'<td class="n">{format_sel(v, fmt.get(c))}{garis}</td>')
            elif j == 0 and not nomor:
                sel.append(f'<td class="utama">{html.escape(str(v))}</td>')
            elif len(str(v)) <= 24:
                sel.append(f'<td><span class="tanda t-{html.escape(str(v)).lower()}">{html.escape(str(v))}</span></td>')
            else:
                sel.append(f"<td>{html.escape(str(v))}</td>")
        kelas = ' class="juara"' if sorot_baris == i else ""
        isi.append(f"<tr{kelas}>{''.join(sel)}</tr>")
    st.markdown(
        f'<div class="tabel" tabindex="0" style="max-height:{tinggi}px"><table><thead><tr>{kepala}</tr></thead>'
        f"<tbody>{''.join(isi)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


# =============================================================================
# BAGIAN 5. LOAD DATA & UJI STATISTIK
# =============================================================================
def clean_col_name(col):
    return re.sub(r"[^A-Za-z0-9_]+", "_", col).strip("_")


@st.cache_data
def load_and_clean_data():
    url = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv"
    df = pd.read_csv(url)
    df.columns = df.columns.str.strip()

    categorical_cols = [
        "Agriblock",
        "Variety",
        "Soil Types",
        "Nursery",
        "Wind Direction_D1_D30",
        "Wind Direction_D31_D60",
        "Wind Direction_D61_D90",
        "Wind Direction_D91_D120",
    ]
    for col in df.columns:
        if col in categorical_cols:
            df[col] = df[col].astype("category")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    target_col = "Paddy yield(in Kg)"
    df_clean = df.drop(columns=["Agriblock", "Variety", "Trash(in bundles)"], errors="ignore")
    constant_cols = [c for c in df_clean.columns if df_clean[c].nunique(dropna=False) <= 1]
    df_clean = df_clean.drop_duplicates()
    df_clean = df_clean.drop(columns=constant_cols)
    return df, df_clean, target_col


@st.cache_data
def compute_cat_stats(df_clean, target_col):
    y_all = df_clean[target_col]
    ss_total = ((y_all - y_all.mean()) ** 2).sum()
    results = []
    for col in df_clean.select_dtypes(include="category").columns:
        groups = [g[target_col].dropna().values for _, g in df_clean.groupby(col, observed=False)]
        f_stat, p_anova = stats.f_oneway(*groups)
        h_stat, p_kruskal = stats.kruskal(*groups)
        ss_between = sum(len(g) * (g.mean() - y_all.mean()) ** 2 for g in groups if len(g) > 0)
        results.append(
            {
                "Fitur": col,
                "Jumlah Kategori": len(groups),
                "F-stat (ANOVA)": round(float(f_stat), 3),
                "p-value (ANOVA)": round(float(p_anova), 4),
                "H-stat (Kruskal)": round(float(h_stat), 3),
                "p-value (Kruskal)": round(float(p_kruskal), 4),
                "Eta-squared": round(float(ss_between / ss_total if ss_total > 0 else 0), 4),
                "Signifikan (p<0.05)": "Ya" if (p_anova < 0.05 or p_kruskal < 0.05) else "Tidak",
            }
        )
    return pd.DataFrame(results).sort_values("Eta-squared", ascending=False)


# =============================================================================
# BAGIAN 6. PIPELINE GROUPED PCA (ANTI-DATA LEAKAGE)
# =============================================================================
@st.cache_resource
def build_shared_pca_pipeline(df_clean, target_col):
    X = df_clean.drop(columns=[target_col]).copy()
    y = df_clean[target_col].copy()
    X.columns = [clean_col_name(c) for c in X.columns]
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = X[col].astype("category")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    def bersih(cols):
        return [clean_col_name(c) for c in cols]

    agronomi_cols = bersih(
        [
            "Seedrate(in Kg)",
            "LP_Mainfield(in Tonnes)",
            "Nursery area (Cents)",
            "LP_nurseryarea(in Tonnes)",
            "DAP_20days",
            "Weed28D_thiobencarb",
            "Urea_40Days",
            "Potassh_50Days",
            "Micronutrients_70Days",
            "Pest_60Day(in ml)",
        ]
    )
    rain_ai_cols = bersih(
        [
            "30DRain( in mm)",
            "30DAI(in mm)",
            "30_50DRain( in mm)",
            "30_50DAI(in mm)",
            "51_70DRain(in mm)",
            "51_70AI(in mm)",
            "71_105DRain(in mm)",
            "71_105DAI(in mm)",
        ]
    )
    periode = ["D1_D30", "D31_D60", "D61_D90", "D91_D120"]
    temp_cols = [f"{m}_temp_{p}" for p in periode for m in ("Min", "Max")]
    wind_speed_cols = bersih([f"Inst Wind Speed_{p}(in Knots)" for p in periode])
    humidity_cols = bersih([f"Relative Humidity_{p}" for p in periode])
    pca_cat_cols = [
        c
        for c in ["Soil_Types", "Nursery"] + [f"Wind_Direction_{p}" for p in periode]
        if c in X.columns
    ]

    def make_pca_pipe(n_components):
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components, random_state=42)),
            ]
        )

    hectares_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler())]
    )
    pca_transformer_num = ColumnTransformer(
        transformers=[
            ("hectares", hectares_pipe, ["Hectares"]),
            ("pca_agronomi", make_pca_pipe(1), agronomi_cols),
            ("pca_air", make_pca_pipe(0.95), rain_ai_cols),
            ("pca_suhu", make_pca_pipe(0.95), temp_cols),
            ("pca_angin", make_pca_pipe(0.95), wind_speed_cols),
            ("pca_rh", make_pca_pipe(0.95), humidity_cols),
        ],
        remainder="drop",
    )
    X_train_num_pca = pca_transformer_num.fit_transform(X_train)
    X_test_num_pca = pca_transformer_num.transform(X_test)

    pca_num_names = []
    for name, pipe, _ in pca_transformer_num.transformers_:
        if name == "remainder":
            continue
        if name == "hectares":
            pca_num_names.append("Hectares_scaled")
        else:
            n_comp = pipe.named_steps["pca"].n_components_
            pca_num_names += [f"{name}_PC{i + 1}" for i in range(n_comp)]

    def gabung(num, X_part):
        return pd.concat(
            [pd.DataFrame(num, columns=pca_num_names, index=X_part.index), X_part[pca_cat_cols]],
            axis=1,
        )

    ohe_pca = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if pca_cat_cols:
        tr_ohe = ohe_pca.fit_transform(X_train[pca_cat_cols])
        te_ohe = ohe_pca.transform(X_test[pca_cat_cols])
    else:
        tr_ohe, te_ohe = np.empty((len(X_train), 0)), np.empty((len(X_test), 0))

    cat_encoder_tabm, tr_ord, te_ord, cat_cardinalities = None, None, None, []
    if pca_cat_cols:
        cat_encoder_tabm = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        tr_ord = cat_encoder_tabm.fit_transform(X_train[pca_cat_cols].astype(str)).astype(np.int64)
        te_ord = cat_encoder_tabm.transform(X_test[pca_cat_cols].astype(str)).astype(np.int64)
        te_ord = np.clip(te_ord, 0, None)
        cat_cardinalities = [len(c) for c in cat_encoder_tabm.categories_]

    agro = pca_transformer_num.named_transformers_["pca_agronomi"].named_steps["pca"]
    return {
        "pca_transformer_num": pca_transformer_num,
        "ohe_pca": ohe_pca,
        "cat_encoder_tabm": cat_encoder_tabm,
        "cat_cardinalities": cat_cardinalities,
        "pca_num_names": pca_num_names,
        "pca_cat_cols": pca_cat_cols,
        "X_all": X,
        "X_train_pca_df": gabung(X_train_num_pca, X_train),
        "X_test_pca_df": gabung(X_test_num_pca, X_test),
        "X_train_num_pca": X_train_num_pca.astype(np.float32),
        "X_test_num_pca": X_test_num_pca.astype(np.float32),
        "X_train_pca_ohe": np.hstack([X_train_num_pca, tr_ohe]).astype(np.float32),
        "X_test_pca_ohe": np.hstack([X_test_num_pca, te_ohe]).astype(np.float32),
        "X_train_cat_ord": tr_ord,
        "X_test_cat_ord": te_ord,
        "y_train": y_train,
        "y_test": y_test,
        "loadings_agro": pd.DataFrame(
            {"Fitur Asli": agronomi_cols, "Loading PC1": np.round(agro.components_[0], 4)}
        ),
        "agro_var_pct": round(float(agro.explained_variance_ratio_[0] * 100), 2),
    }


# =============================================================================
# BAGIAN 7. ARSITEKTUR DKL
# =============================================================================
class FeatureExtractor(nn.Module):
    def __init__(self, input_dim, latent_dim=4, hidden1=64, hidden2=32, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, latent_dim),
        )

    def forward(self, x):
        return self.net(x)


class DKLGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, feature_extractor, latent_dim=4):
        super().__init__(train_x, train_y, likelihood)
        self.feature_extractor = feature_extractor
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=latent_dim)
        )
        self.scale_to_bounds = gpytorch.utils.grid.ScaleToBounds(-1.0, 1.0)

    def forward(self, x):
        z = self.scale_to_bounds(self.feature_extractor(x))
        return gpytorch.distributions.MultivariateNormal(self.mean_module(z), self.covar_module(z))


# =============================================================================
# BAGIAN 8. TRAINING 4 MODEL (7 SKENARIO) & LOAD HASIL NOTEBOOK
# =============================================================================
def baca_hasil_notebook():
    try:
        data = json.loads(FILE_HASIL.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


HASIL = baca_hasil_notebook()

PARAM = {
    "LGBM": {
        "tuned": dict(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=5,
            min_child_samples=30,
            subsample=1.0,
            colsample_bytree=1.0,
            reg_alpha=0.1,
            reg_lambda=1.0,
        )
    },
    "DKL": {
        "baseline": dict(
            latent_dim=4, hidden1=64, hidden2=32, dropout=0.1,
            lr_feat=0.005, lr_gp=0.01, weight_decay=1e-4,
        ),
        "tuned": dict(
            latent_dim=4, hidden1=32, hidden2=32, dropout=0.1, lr_feat=0.005, lr_gp=0.005, weight_decay=0.0001,
        ),
    },
    "TabM": {
        "baseline": dict(lr=2e-3, weight_decay=3e-4, batch_size=64, k=16, n_blocks=2, d_block=128),
        "tuned": dict(
            lr=0.001, weight_decay=0.0001, batch_size=128, k=32, n_blocks=3, d_block=256,
        ),
    },
}
for _m, _p in HASIL.get("best_params", {}).items():
    PARAM[_m]["tuned"] = _p


@st.cache_resource
def train_lgbm_models(_pipe):
    cats = _pipe["pca_cat_cols"] or "auto"
    models = {
        "LGBM Baseline": LGBMRegressor(random_state=42, verbose=-1),
        "LGBM Tuned": LGBMRegressor(random_state=42, verbose=-1, **PARAM["LGBM"]["tuned"]),
    }
    hasil = {}
    for nama, m in models.items():
        m.fit(_pipe["X_train_pca_df"], _pipe["y_train"], categorical_feature=cats)
        hasil[nama] = (m, m.predict(_pipe["X_test_pca_df"]))
    return hasil


@st.cache_resource
def train_dkl_model(_pipe, variant="baseline"):
    y_scaler = StandardScaler()
    y_tr_s = y_scaler.fit_transform(_pipe["y_train"].values.reshape(-1, 1)).ravel()
    train_x = torch.tensor(_pipe["X_train_pca_ohe"], dtype=torch.float32).to(device)
    train_y = torch.tensor(y_tr_s, dtype=torch.float32).to(device)
    test_x = torch.tensor(_pipe["X_test_pca_ohe"], dtype=torch.float32).to(device)

    p = PARAM["DKL"][variant]
    latent_dim, lr_gp, epochs = p["latent_dim"], p["lr_gp"], 100

    torch.manual_seed(42)
    lik = gpytorch.likelihoods.GaussianLikelihood().to(device)
    fe = FeatureExtractor(
        train_x.shape[1], latent_dim, p["hidden1"], p["hidden2"], p["dropout"]
    ).to(device)
    mdl = DKLGPModel(train_x, train_y, lik, fe, latent_dim).to(device)
    mdl.train()
    lik.train()
    opt = torch.optim.Adam(
        [
            {
                "params": mdl.feature_extractor.parameters(),
                "lr": p["lr_feat"],
                "weight_decay": p["weight_decay"],
            },
            {"params": mdl.covar_module.parameters(), "lr": lr_gp},
            {"params": mdl.mean_module.parameters(), "lr": lr_gp},
            {"params": mdl.likelihood.parameters(), "lr": lr_gp},
        ]
    )
    mll_fn = gpytorch.mlls.ExactMarginalLogLikelihood(lik, mdl)
    for _ in range(epochs):
        opt.zero_grad()
        loss = -mll_fn(mdl(train_x), train_y)
        loss.backward()
        opt.step()

    mdl.eval()
    lik.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred_s = lik(mdl(test_x)).mean.cpu().numpy()
    return mdl, lik, y_scaler, y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()


@st.cache_resource
def train_tabm_model(_pipe, variant="baseline"):
    y_scaler = StandardScaler()
    y_tr_s = y_scaler.fit_transform(_pipe["y_train"].values.reshape(-1, 1)).ravel()
    X_tr_cat, X_te_cat = _pipe["X_train_cat_ord"], _pipe["X_test_cat_ord"]
    ada_cat = X_tr_cat is not None

    p, epochs = PARAM["TabM"][variant], 100

    torch.manual_seed(42)
    tensors = [torch.tensor(_pipe["X_train_num_pca"], dtype=torch.float32)]
    if ada_cat:
        tensors.append(torch.tensor(X_tr_cat, dtype=torch.long))
    tensors.append(torch.tensor(y_tr_s, dtype=torch.float32))
    loader = DataLoader(TensorDataset(*tensors), batch_size=p["batch_size"], shuffle=True)

    model = TabM.make(
        n_num_features=_pipe["X_train_num_pca"].shape[1],
        cat_cardinalities=_pipe["cat_cardinalities"] or None,
        d_out=1,
        k=p["k"],
        n_blocks=p["n_blocks"],
        d_block=p["d_block"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    for _ in range(epochs):
        model.train()
        for *bx, by in loader:
            optimizer.zero_grad()
            preds = model(*[b.to(device) for b in bx]).squeeze(-1)
            loss = F.mse_loss(preds, by.to(device).unsqueeze(-1).expand_as(preds))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    te = [torch.tensor(_pipe["X_test_num_pca"], dtype=torch.float32, device=device)]
    if ada_cat:
        te.append(torch.tensor(X_te_cat, dtype=torch.long, device=device))
    with torch.no_grad():
        pred_s = model(*te).squeeze(-1).mean(dim=1).cpu().numpy()
    return model, y_scaler, y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()


@st.cache_resource
def train_tabdpt_model(_pipe):
    mdl = TabDPTRegressor(device="cpu")
    mdl.fit(_pipe["X_train_pca_ohe"], _pipe["y_train"].to_numpy(dtype=np.float32))
    return mdl, np.asarray(mdl.predict(_pipe["X_test_pca_ohe"])).ravel()


def varian(model_name):
    return "baseline" if model_name.endswith("Baseline") else "tuned"


def prediksi_uji(model_name, pipe_res, lgbm_models):
    """Ambil prediksi data uji langsung dari hasil_notebook.json jika ada."""
    if HASIL.get("predictions") and model_name in HASIL["predictions"]:
        return np.asarray(HASIL["predictions"][model_name], dtype=float)
    if model_name in lgbm_models:
        return lgbm_models[model_name][1]
    if model_name.startswith("DKL"):
        return train_dkl_model(pipe_res, varian(model_name))[-1]
    if model_name.startswith("TabM"):
        return train_tabm_model(pipe_res, varian(model_name))[-1]
    return train_tabdpt_model(pipe_res)[-1]


def prepare_batch_input(in_df, pipe_res):
    in_df = in_df.reset_index(drop=True)
    cat_cols = pipe_res["pca_cat_cols"]
    num = pipe_res["pca_transformer_num"].transform(in_df)
    cat_df = in_df[cat_cols].copy()
    for c in cat_cols:
        cat_df[c] = pd.Categorical(cat_df[c], categories=pipe_res["X_all"][c].cat.categories)
    X_df = pd.concat([pd.DataFrame(num, columns=pipe_res["pca_num_names"]), cat_df], axis=1)

    X_ord, ohe = None, np.empty((len(in_df), 0))
    if cat_cols:
        ohe = pipe_res["ohe_pca"].transform(in_df[cat_cols])
        X_ord = pipe_res["cat_encoder_tabm"].transform(in_df[cat_cols].astype(str))
        X_ord = np.clip(X_ord.astype(np.int64), 0, None)
    return X_df, num.astype(np.float32), np.hstack([num, ohe]).astype(np.float32), X_ord


def make_batch_predictor(model_name, pipe_res, lgbm_models):
    if model_name in lgbm_models:
        mdl = lgbm_models[model_name][0]
        return lambda d: mdl.predict(prepare_batch_input(d, pipe_res)[0])

    if model_name.startswith("DKL"):
        mdl, _, y_scaler, _ = train_dkl_model(pipe_res, varian(model_name))

        def predict_dkl(d):
            x_t = torch.tensor(prepare_batch_input(d, pipe_res)[2]).to(device)
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                p = mdl(x_t).mean.cpu().numpy()
            return y_scaler.inverse_transform(p.reshape(-1, 1)).ravel()

        return predict_dkl

    if model_name.startswith("TabM"):
        mdl, y_scaler, _ = train_tabm_model(pipe_res, varian(model_name))

        def predict_tabm(d):
            _, x_num, _, x_cat = prepare_batch_input(d, pipe_res)
            args = [torch.tensor(x_num, device=device)]
            if x_cat is not None:
                args.append(torch.tensor(x_cat, dtype=torch.long, device=device))
            with torch.no_grad():
                p = mdl(*args).squeeze(-1).mean(dim=1).cpu().numpy()
            return y_scaler.inverse_transform(p.reshape(-1, 1)).ravel()

        return predict_tabm

    mdl, _ = train_tabdpt_model(pipe_res)
    return lambda d: np.asarray(mdl.predict(prepare_batch_input(d, pipe_res)[2])).ravel()


# =============================================================================
# BAGIAN 9. SHAP 2 TINGKAT (PCA -> FITUR ASLI)
# =============================================================================
N_LATAR = 10
SHAP_SETTING = {
    "LGBM": (30, "auto"),
    "DKL": (30, "auto"),
    "TabM": (30, "auto"),
    "TabDPT": (30, "auto"),
}
GRUP_LABEL = {
    "hectares": "Hectares",
    "pca_agronomi": "Agronomi (PCA)",
    "pca_air": "Hujan & irigasi (PCA)",
    "pca_suhu": "Suhu (PCA)",
    "pca_angin": "Kecepatan angin (PCA)",
    "pca_rh": "Kelembapan (PCA)",
}
GRUP_SKALA = ("Hectares", "Agronomi (PCA)")
COL_IMP, COL_HA = "Rata-rata |SHAP| (Kg)", "Setara per hektar (Kg/Ha)"


def get_feature_groups(pipe_res):
    groups = {}
    for name, _, cols in pipe_res["pca_transformer_num"].transformers_:
        if name in GRUP_LABEL:
            groups.update({c: GRUP_LABEL[name] for c in cols})
    groups.update({c: c.replace("_", " ") for c in pipe_res["pca_cat_cols"]})
    return groups


def siapkan_input_shap(model_name, pipe, lgbm_models):
    num_names, cat_cols = pipe["pca_num_names"], pipe["pca_cat_cols"]
    n_num = len(num_names)

    if model_name.startswith("DKL") or model_name == "TabDPT":
        ohe_names = pipe["ohe_pca"].get_feature_names_out(cat_cols).tolist() if cat_cols else []
        X_tr, X_te, names = pipe["X_train_pca_ohe"], pipe["X_test_pca_ohe"], num_names + ohe_names
        if model_name == "TabDPT":
            mdl, _ = train_tabdpt_model(pipe)

            def f(a):
                return mdl.predict(np.asarray(a, dtype=np.float32))

        else:
            mdl, _, y_scaler, _ = train_dkl_model(pipe, varian(model_name))

            def f(a):
                hasil = []
                with torch.no_grad(), gpytorch.settings.fast_pred_var():
                    for x in torch.tensor(np.asarray(a, dtype=np.float32)).split(2048):
                        hasil.append(mdl(x.to(device)).mean.cpu().numpy())
                return y_scaler.inverse_transform(np.concatenate(hasil).reshape(-1, 1))

    else:
        names = num_names + cat_cols
        if model_name.startswith("LGBM"):
            mdl = lgbm_models[model_name][0]
            dtr, dte = pipe["X_train_pca_df"], pipe["X_test_pca_df"]
            kode_tr = np.column_stack([dtr[c].cat.codes for c in cat_cols])
            kode_te = np.column_stack([dte[c].cat.codes for c in cat_cols])

            def f(a):
                d = pd.DataFrame(a[:, :n_num], columns=num_names)
                for j, c in enumerate(cat_cols):
                    d[c] = pd.Categorical.from_codes(
                        a[:, n_num + j].astype(int), dtype=dtr[c].dtype
                    )
                return mdl.predict(d)

        else:
            mdl, y_scaler, _ = train_tabm_model(pipe, varian(model_name))
            kode_tr, kode_te = pipe["X_train_cat_ord"], pipe["X_test_cat_ord"]

            def f(a):
                hasil = []
                with torch.no_grad():
                    for i in range(0, len(a), 8192):
                        b = a[i : i + 8192]
                        x_num = torch.tensor(b[:, :n_num], dtype=torch.float32, device=device)
                        x_cat = torch.tensor(b[:, n_num:], dtype=torch.long, device=device)
                        hasil.append(mdl(x_num, x_cat).squeeze(-1).mean(dim=1).cpu().numpy())
                return y_scaler.inverse_transform(np.concatenate(hasil).reshape(-1, 1))

        X_tr = np.hstack([pipe["X_train_num_pca"], kode_tr]).astype(np.float64)
        X_te = np.hstack([pipe["X_test_num_pca"], kode_te]).astype(np.float64)
    return X_tr, X_te, names, lambda a: np.asarray(f(np.asarray(a))).ravel()


def pecah_shap_pc(shap_pc, skor, batas=0.1):
    """Pecah SHAP satu PC ke fitur asli memakai loading.

    skor[i, j] = loading_j x nilai terstandar fitur j pada data i, sehingga jumlah
    skor satu baris = nilai PC baris itu. Bagian tiap fitur = skor_j / nilai PC.
    Jumlah semua bagian selalu sama dengan SHAP PC.

    Jika skor positif dan negatif hampir saling menghapus (nilai PC mendekati 0),
    pembagian itu tidak stabil. Baris tersebut memakai |skor_j| / jumlah |skor|.
    """
    nilai_pc, total = skor.sum(axis=1), np.abs(skor).sum(axis=1)
    stabil = np.abs(nilai_pc) > batas * total
    porsi = np.full(skor.shape, 1.0 / skor.shape[1])  # hanya terpakai jika semua skor = 0
    ada = ~stabil & (total > 0)
    porsi[stabil] = skor[stabil] / nilai_pc[stabil, None]
    porsi[ada] = np.abs(skor[ada]) / total[ada, None]
    return shap_pc[:, None] * porsi, stabil


def urai_ke_fitur_asli(sv, names, pipe, X_asli):
    """SHAP PCA -> fitur asli. X_asli: nilai fitur asli untuk baris yang sama dengan sv."""
    asli = {"Hectares": sv[:, names.index("Hectares_scaled")].copy()}
    for c in pipe["pca_cat_cols"]:
        idx = [i for i, n in enumerate(names) if n == c or n.startswith(c + "_")]
        asli[c] = sv[:, idx].sum(axis=1)
    for name, pp, cols in pipe["pca_transformer_num"].transformers_:
        if name not in GRUP_LABEL or name == "hectares":
            continue
        z = np.asarray(pp[:-1].transform(X_asli[cols]))  # imputasi + standardisasi, tanpa PCA
        bagian = np.zeros_like(z)
        for k, loading in enumerate(pp.named_steps["pca"].components_):
            shap_pc = sv[:, names.index(f"{name}_PC{k + 1}")]
            bagian += pecah_shap_pc(shap_pc, z * loading)[0]
        asli.update({c: bagian[:, j] for j, c in enumerate(cols)})
    return pd.DataFrame(asli)


@st.cache_resource(show_spinner=False)
def compute_shap_original(model_name, _pipe, _lgbm_models):
    X_te_asli = _pipe["X_all"].loc[_pipe["y_test"].index]
    n_uji, nsamples = SHAP_SETTING[model_name.split()[0]]

    # Prioritas 1: ambil dari shap_all (semua model dari notebook)
    simpan = HASIL.get("shap_all", {}).get(model_name)
    # Prioritas 2: fallback ke shap_tabdpt jika modelnya TabDPT
    if not simpan and model_name == "TabDPT":
        simpan = HASIL.get("shap_tabdpt")

    if simpan and simpan["feature_names"][: len(_pipe["pca_num_names"])] != _pipe["pca_num_names"]:
        simpan = None

    if simpan:
        sv, names = np.asarray(simpan["values"], dtype=float), simpan["feature_names"]
        base = float(simpan["base"])
    else:
        X_tr, X_te, names, f = siapkan_input_shap(model_name, _pipe, _lgbm_models)
        np.random.seed(42)
        explainer = shap.KernelExplainer(f, shap.kmeans(X_tr, N_LATAR))
        sv = np.asarray(explainer.shap_values(X_te[:n_uji], nsamples=nsamples, silent=True))
        base = float(np.ravel(explainer.expected_value)[0])
    return {
        "shap": urai_ke_fitur_asli(sv, names, _pipe, X_te_asli.iloc[: len(sv)]),
        "X": X_te_asli.iloc[: len(sv)].reset_index(drop=True),
        "base": base,
        "n_bg": N_LATAR,
    }


def describe_direction(x, s):
    if s.abs().max() < 1e-6:
        return "Tidak dipakai model"
    if isinstance(x.dtype, pd.CategoricalDtype):
        m = s.groupby(x.astype(str)).mean()
        if m.max() - m.min() < 0.5 * s.abs().mean():
            return "Arah berubah-ubah (tergantung fitur lain)"
        return (
            f"Tertinggi: {m.idxmax()} ({m.max():+,.0f} Kg), "
            f"terendah: {m.idxmin()} ({m.min():+,.0f} Kg)"
        )
    r = stats.spearmanr(x, s)[0]
    if np.isnan(r) or abs(r) < 0.3:
        return "Tidak searah (non-linear)"
    return "Nilai naik → prediksi naik" if r > 0 else "Nilai naik → prediksi turun"


def summarize_shap(res, groups, label_map):
    sv, X = res["shap"], res["X"]
    ha = X["Hectares"].to_numpy()
    feat = pd.DataFrame(
        [
            {
                "kolom": c,
                "Fitur": label_map.get(c, c),
                "Kelompok": groups.get(c, "Lainnya"),
                COL_IMP: sv[c].abs().mean(),
                COL_HA: (sv[c].abs() / ha).mean(),
                "Arah pengaruh": describe_direction(X[c], sv[c]),
            }
            for c in sv.columns
        ]
    ).sort_values(COL_IMP, ascending=False, ignore_index=True)
    by_group = sv.T.groupby(lambda c: groups.get(c, "Lainnya")).sum().T
    return feat, by_group.abs().mean().sort_values(ascending=False)


# =============================================================================
# BAGIAN 10. SIAPKAN DATA & HASIL BENCHMARK
# =============================================================================
df_raw, df_clean, target_col = load_and_clean_data()
pipe_res = build_shared_pca_pipeline(df_clean, target_col)
lgbm_models = train_lgbm_models(pipe_res)

final_comparison = pd.DataFrame(
    [
        {"Model": "TabDPT", "RMSE": 1051.83, "MAE": 729.73, "R2": 0.9878},
        {"Model": "LGBM Tuned", "RMSE": 1064.26, "MAE": 745.73, "R2": 0.9875},
        {"Model": "TabM Baseline", "RMSE": 1074.82, "MAE": 787.47, "R2": 0.9872},
        {"Model": "TabM Tuned", "RMSE": 1075.08, "MAE": 796.72, "R2": 0.9872},
        {"Model": "LGBM Baseline", "RMSE": 1082.6, "MAE": 761.13, "R2": 0.987},
        {"Model": "DKL Tuned", "RMSE": 1120.01, "MAE": 829.83, "R2": 0.9861},
        {"Model": "DKL Baseline", "RMSE": 1243.57, "MAE": 944.1, "R2": 0.9829},
    ]
)
if HASIL.get("final_comparison"):
    final_comparison = pd.DataFrame(HASIL["final_comparison"])


def parameter_model(nama):
    """Parameter terbaik hasil tuning sebagai dict; None jika model tidak di-tuning."""
    return PARAM[nama.split()[0]]["tuned"] if nama.endswith("Tuned") else None


def kolom_parameter(nama, sebagai_html):
    param = parameter_model(nama)
    if param is None:
        teks = "Tanpa tuning (model siap pakai)" if nama == "TabDPT" else "Tanpa tuning (parameter awal)"
        return f'<span class="redup">{teks}</span>' if sebagai_html else teks
    if sebagai_html:
        return "".join(
            f'<span class="par">{html.escape(str(k))} = <b>{html.escape(str(v))}</b></span> ' for k, v in param.items()
        )
    return ", ".join(f"{k}={v}" for k, v in param.items())


def tabel_evaluasi(sebagai_html=False):
    """Tabel evaluasi dengan urutan kolom: Model, Best Parameter, lalu metrik."""
    hasil = final_comparison.sort_values("RMSE", ignore_index=True)
    hasil.insert(1, "Best Parameter", [kolom_parameter(m, sebagai_html) for m in hasil["Model"]])
    return hasil


IDX_MODEL = ALL_MODEL_NAMES.index(C["model_awal"])


# =============================================================================
# BAGIAN 11. HALAMAN: INTRODUCTION & KAMUS
# =============================================================================
def halaman_intro():
    st.markdown(
        f'<div class="hero"><div><h1>{html.escape(TEKS["judul"])}</h1>'
        f'<p>{html.escape(TEKS["subjudul"])}</p></div>'
        f'<div class="gambar" role="img" aria-label="Ilustrasi petak sawah dari udara" '
        f"style=\"background-image:url('{svg_petak()}')\"></div></div>",
        unsafe_allow_html=True,
    )
    with st.container(key="ajakan") if _versi >= (1, 39) else st.container():
        a, b, _ = st.columns([1.1, 1.3, 2.2])
        with a.container(key="ajakan_utama") if _versi >= (1, 39) else a:
            st.page_link(HALAMAN["sim"], label=TEKS["ajakan"], icon=":material/calculate:")
        b.page_link(HALAMAN["model"], label=TEKS["ajakan_2"], icon=":material/leaderboard:")

    terbaik = final_comparison.sort_values("R2", ascending=False).iloc[0]
    deret_angka(
        [
            (f"{len(df_clean):,}", "Baris data bersih"),
            (df_clean.shape[1] - 1, "Variabel prediktor"),
            (len(INFO_MODEL), "Model dibandingkan"),
            (f"{terbaik['R2']:.4f}", f"R² model terbaik ({terbaik['Model']})"),
        ]
    )
    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        st.subheader("Latar belakang masalah")
        st.markdown(TEKS["latar_isi"])
    with kanan:
        st.subheader("Tujuan analisis")
        st.markdown(TEKS["tujuan_isi"])
        st.subheader("Alur analisis")
        st.markdown(TEKS["alur_isi"])
    st.subheader("Model yang dibandingkan")
    tabel(
        pd.DataFrame({"Model": list(INFO_MODEL), "Cara kerja": [html.escape(v) for v in INFO_MODEL.values()]}),
        mentah=["Cara kerja"],
    )


# Arti variabel: (pola nama kolom, penjelasan). Pola pertama yang cocok dipakai.
ARTI_VARIABEL = [
    (r"^hectares", "Luas lahan yang ditanami padi."),
    (r"^soil", "Jenis tanah pada lahan."),
    (r"^seedrate", "Jumlah benih yang dipakai."),
    (r"^lp_main", "Bahan untuk pengolahan lahan utama."),
    (r"^lp_nurs", "Bahan untuk pengolahan lahan persemaian."),
    (r"^nursery area", "Luas lahan persemaian. 1 cent sekitar 40,47 m²."),
    (r"^nursery$", "Cara persemaian bibit."),
    (r"^dap", "Pupuk DAP (diamonium fosfat) pada hari ke-20."),
    (r"^weed", "Herbisida thiobencarb untuk gulma pada hari ke-28."),
    (r"^urea", "Pupuk urea pada hari ke-40."),
    (r"^potas", "Pupuk kalium (potash) pada hari ke-50."),
    (r"^micro", "Pupuk unsur mikro pada hari ke-70."),
    (r"^pest", "Pestisida pada hari ke-60."),
    (r"rain", "Curah hujan pada periode {periode}."),
    (r"ai\(", "Air irigasi pada periode {periode}."),
    (r"^min temp", "Suhu minimum pada periode {periode}."),
    (r"^max temp", "Suhu maksimum pada periode {periode}."),
    (r"wind speed", "Kecepatan angin pada periode {periode}."),
    (r"wind direction", "Arah angin pada periode {periode}."),
    (r"humidity", "Kelembapan relatif udara pada periode {periode}."),
]


def arti_variabel(col):
    nama = col.lower()
    rentang = re.search(r"d(\d+)_d(\d+)", nama) or re.match(r"(\d+)_(\d+)d?", nama)
    if rentang:
        periode = f"hari ke-{rentang[1]} sampai ke-{rentang[2]}"
    else:
        awal = re.match(r"(\d+)d", nama)
        periode = f"{awal[1]} hari pertama" if awal else "tanam"
    arti = next((a for pola, a in ARTI_VARIABEL if re.search(pola, nama)), "Belum ada penjelasan.")
    return arti.replace("{periode}", periode)


def satuan_variabel(col):
    cocok = re.search(r"\(\s*(?:in\s+)?([^)]+?)\s*\)", col)
    return "hektar" if col == "Hectares" else (cocok[1] if cocok else None)


def halaman_kamus():
    kepala("Kamus Variabel", TEKS["ket_kamus"])
    kelompok = {"Target": [target_col]}
    kelompok.update(kelompokkan_input([c for c in df_clean.columns if c != target_col]))
    kelompok = {re.sub(r":material/\w+:\s*", "", g): isi for g, isi in kelompok.items()}
    with panel("cari"):
        a, b = st.columns([2, 1], gap="medium")
        kata = a.text_input("Cari variabel atau artinya", placeholder="Contoh: urea, hujan, suhu", key="k_cari")
        pilih = b.selectbox("Kelompok", ["Semua kelompok", *kelompok], key="k_grup")

    baris = []
    for grup, daftar in kelompok.items():
        for col in daftar:
            v, kategorik = df_clean[col], isinstance(df_clean[col].dtype, pd.CategoricalDtype)
            arti = "Total hasil panen padi." if col == target_col else arti_variabel(col)
            if pilih not in ("Semua kelompok", grup) or kata.strip().lower() not in f"{col} {arti}".lower():
                continue
            baris.append(
                {
                    "Variabel": col,
                    "Arti": html.escape(arti),
                    "Kelompok": grup,
                    "Satuan": satuan_variabel(col) or "–",
                    "Rentang pada data": f"{v.nunique()} kategori" if kategorik else f"{v.min():,.6g} sampai {v.max():,.6g}",
                    "Rata-rata": "–" if kategorik else f"{v.mean():,.1f}",
                }
            )
    if baris:
        st.caption(f"{len(baris)} variabel ditemukan.")
        tabel(pd.DataFrame(baris), mentah=["Arti"], tinggi=620)
    else:
        st.info("Tidak ada variabel yang cocok. Coba kata lain atau pilih Semua kelompok.")

    st.subheader("Isi variabel kategorik")
    kat = df_clean.select_dtypes(include="category").columns.tolist()
    a, b = st.columns([1, 2], gap="large")
    col = a.selectbox("Variabel kategorik", kat, key="k_kat")
    a.caption(arti_variabel(col))
    hitung = df_clean[col].value_counts()
    hitung = hitung[hitung > 0]
    with b:
        tabel(
            pd.DataFrame(
                {"Kategori": hitung.index.astype(str), "Jumlah": hitung.values, "% data": hitung.values / len(df_clean)}
            ),
            batang=["% data"],
            fmt={"Jumlah": ",", "% data": ".1%"},
        )


# =============================================================================
# BAGIAN 12. HALAMAN: DASHBOARD & DATA ANALYSIS
# =============================================================================
def halaman_dashboard():
    kepala("Dashboard", TEKS["ket_dash"])
    num_cols = df_clean.select_dtypes(include="number").columns.tolist()
    cat_cols = df_clean.select_dtypes(include="category").columns.tolist()
    tanah = "Soil Types" if "Soil Types" in cat_cols else cat_cols[0]
    with panel("filter"):
        k = st.columns(4, gap="medium")
        saring = k[0].selectbox(f"Filter {tanah}", ["Semua"] + df_clean[tanah].cat.categories.tolist(), key="f_saring")
        v_num = k[1].selectbox("Variabel numerik", num_cols, index=num_cols.index(target_col), key="f_num")
        v_cat = k[2].selectbox("Variabel kategorik", cat_cols, key="f_cat")
        v_x = k[3].selectbox("Pembanding (sumbu X)", num_cols, key="f_x")
    data = df_clean if saring == "Semua" else df_clean[df_clean[tanah] == saring]

    deret_angka(
        [
            (f"{len(data):,}", "Jumlah data"),
            (f"{data[target_col].mean():,.0f}", "Rata-rata panen (Kg)"),
            (f"{data['Hectares'].mean():,.2f}", "Rata-rata luas lahan (Ha)"),
            (f"{(data[target_col] / data['Hectares']).mean():,.0f}", "Rata-rata panen (Kg/Ha)"),
        ]
    )

    kiri, kanan = st.columns([3, 2], gap="large")
    fig = histogram(data, v_num, f"Distribusi {v_num}")
    rata = data[v_num].mean()
    fig.add_vline(
        x=rata, line_color=C["c_accent"], line_width=2,
        annotation_text=f"Rata-rata {rata:,.1f}", annotation_position="top right",
    )
    tampil(fig, kiri, key="dash_hist")
    hitung = data[v_cat].value_counts()
    hitung = hitung[hitung > 0]
    fig = grafik_batang(hitung.index.astype(str), hitung.values, f"Jumlah data per {v_cat}", satuan="Jumlah data")
    fig.update_layout(height=400)
    tampil(fig, kanan, key="dash_komposisi")

    kiri, kanan = st.columns([3, 2], gap="large")
    fig = go.Figure(
        go.Scattergl(
            x=data[v_x],
            y=data[v_num],
            mode="markers",
            marker=dict(size=C["g_point"], opacity=C["g_opacity"], color=C["c_primary"]),
            hovertemplate=f"{v_x}: %{{x:,}}<br>{v_num}: %{{y:,}}<extra></extra>",
        )
    )
    fig.update_layout(title=f"{v_num} terhadap {v_x}", xaxis_title=v_x, yaxis_title=v_num)
    tampil(fig, kiri, key="dash_sebar")
    kiri.caption(
        f"Korelasi Pearson: {data[v_x].corr(data[v_num]):.3f}." if v_x != v_num else "Pilih dua variabel yang berbeda."
    )
    median = data.groupby(v_cat, observed=True)[v_num].median().sort_values(ascending=False)
    fig = px.box(
        data,
        x=v_cat,
        y=v_num,
        color=v_cat,
        title=f"{v_num} per {v_cat}",
        category_orders={v_cat: median.index.tolist()},
        color_discrete_map={k: C["c_accent"] if k == median.index[0] else C["c_primary"] for k in median.index},
    )
    fig.update_layout(showlegend=False)
    tampil(fig, kanan, key="dash_box")
    kanan.caption(f"Warna jingga: median tertinggi ({median.index[0]}, {median.iloc[0]:,.1f}).")


def halaman_eda():
    kepala("Data Analysis", TEKS["ket_eda"])
    t_korelasi, t_uji, t_data = st.tabs(["Korelasi numerik", "Uji fitur kategorik", "Pratinjau data"])
    with t_korelasi:
        num = df_clean.select_dtypes(include="float64")
        corr = num.corr()[target_col].drop(target_col).sort_values(ascending=False)
        warna = [C["c_primary"] if v >= 0 else C["c_accent"] for v in corr.values[::-1]]
        fig = grafik_batang(
            corr.index, corr.values, f"Korelasi Pearson dengan {target_col}", ".2f", "Korelasi Pearson (r)", warna=warna
        )
        fig.update_layout(height=140 + 24 * len(corr))
        tampil(fig, key="eda_corr")
        st.caption("Biru: korelasi positif. Jingga: korelasi negatif.")
    with t_uji:
        st.caption("ANOVA, Kruskal-Wallis, dan eta-squared, diurutkan dari efek terbesar.")
        tabel(compute_cat_stats(df_clean, target_col), batang=["Eta-squared"])
    with t_data:
        st.caption(f"{C['n_rows']} baris pertama dari {len(df_clean):,} baris data bersih.")
        tabel(df_clean.head(C["n_rows"]), nomor=True, tinggi=640)


# =============================================================================
# BAGIAN 13. HALAMAN: EVALUASI MODEL
# =============================================================================
def halaman_model():
    kepala("Evaluasi Model", TEKS["ket_model"])
    metrik = [("RMSE", True, ",.0f"), ("MAE", True, ",.0f"), ("R2", False, ".4f")]
    kartu = []
    for m, naik, fmt in metrik:
        juara = final_comparison.sort_values(m, ascending=naik).iloc[0]
        ket = {"RMSE": "RMSE terendah", "MAE": "MAE terendah", "R2": "R² tertinggi"}[m]
        kartu.append((juara["Model"], f"{ket} ({juara[m]:{fmt}}{'' if m == 'R2' else ' Kg'})"))
    deret_angka(kartu)

    t_banding, t_param, t_diag, t_pca = st.tabs(
        ["Perbandingan", "Best parameter", "Diagnostik prediksi", "Loading PCA"]
    )
    with t_banding:
        for kol, (m, naik, fmt) in zip(st.columns(3, gap="medium"), metrik):
            d = final_comparison.sort_values(m, ascending=naik)
            judul = {"RMSE": "RMSE (Kg), makin kecil makin baik", "MAE": "MAE (Kg), makin kecil makin baik",
                     "R2": "R², makin besar makin baik"}[m]
            fig = grafik_batang(d["Model"], d[m], judul, fmt, "R²" if m == "R2" else f"{m} (Kg)", sorot=True)
            fig.update_layout(title_font_size=14)
            tampil(fig, kol, key=f"cmp_{m.lower()}")
    with t_param:
        tabel(
            tabel_evaluasi(sebagai_html=True),
            mentah=["Best Parameter"],
            fmt={"RMSE": ",.2f", "MAE": ",.2f", "R2": ".4f"},
            nama={"RMSE": "RMSE (Kg)", "MAE": "MAE (Kg)", "R2": "R²"},
            sorot_baris=0,
            tinggi=720,
        )
    with t_diag:
        diagnostik()
    with t_pca:
        st.caption(
            f"Komponen pertama kelompok Agronomi menjelaskan {pipe_res['agro_var_pct']}% keragaman input pertanian."
        )
        tabel(pipe_res["loadings_agro"], batang=["Loading PC1"], fmt={"Loading PC1": ".4f"})


def diagnostik():
    with panel("diag"):
        nama = st.selectbox("Model yang diperiksa", ALL_MODEL_NAMES, index=IDX_MODEL, key="diag_mdl")
        st.caption(TEKS["diag_ket"])
        if st.button(":material/query_stats: Tampilkan diagnostik", type="primary", key="btn_diag"):
            st.session_state["diag_tampil"] = nama
    if st.session_state.get("diag_tampil") != nama:
        return

    y_true = (
        np.asarray(HASIL["y_test"], dtype=float) if HASIL.get("y_test") else pipe_res["y_test"].values
    )
    with st.spinner(f"Menjalankan evaluasi {nama}..."):
        y_pred = prediksi_uji(nama, pipe_res, lgbm_models)
    sumber = "notebook" if nama in (HASIL.get("predictions") or {}) else "dihitung langsung"
    deret_angka(
        [
            (f"{np.sqrt(mean_squared_error(y_true, y_pred)):,.2f} Kg", f"RMSE ({sumber})"),
            (f"{mean_absolute_error(y_true, y_pred):,.2f} Kg", f"MAE ({sumber})"),
            (f"{r2_score(y_true, y_pred):.4f}", f"R² ({sumber})"),
        ]
    )
    kiri, kanan = st.columns(2, gap="large")
    fig = px.scatter(
        x=y_true,
        y=y_pred,
        opacity=C["g_opacity"],
        labels={"x": "Aktual (Kg)", "y": "Prediksi (Kg)"},
        title=f"Aktual vs prediksi, {nama}",
        color_discrete_sequence=[C["c_primary"]],
    )
    fig.update_traces(marker_size=C["g_point"])
    lo, hi = float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))
    fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color=C["c_accent"], dash="dash", width=2))
    tampil(fig, kiri, key="diag_scatter")
    kiri.caption("Garis putus-putus: prediksi tepat sama dengan nilai aktual.")
    fig = histogram(
        pd.DataFrame({"Residual (Kg)": y_true - y_pred}), "Residual (Kg)", f"Distribusi residual, {nama}",
        warna=C["c_second"],
    )
    tampil(fig, kanan, key="diag_resid")


# =============================================================================
# BAGIAN 14. HALAMAN: SHAP
# =============================================================================
def halaman_shap():
    kepala("Interpretasi SHAP", TEKS["ket_shap"])
    siap = st.session_state.setdefault("shap_ready", set())
    with panel("shap"):
        nama = st.selectbox("Model yang dijelaskan", ALL_MODEL_NAMES, index=IDX_MODEL, key="shap_mdl")
        sudah_ada_json = bool(HASIL.get("shap_all", {}).get(nama)) or (
            nama == "TabDPT" and bool(HASIL.get("shap_tabdpt"))
        )
        if nama not in lgbm_models and nama not in siap and not sudah_ada_json:
            st.caption(f"SHAP {nama} belum tersimpan, jadi model dilatih dulu dan butuh waktu lebih lama.")
            if not st.button(f":material/psychology: Hitung SHAP {nama}", type="primary", key="btn_shap"):
                return
            siap.add(nama)
            st.rerun()

    with st.spinner(f"Menghitung SHAP {nama}..."):
        res = compute_shap_original(nama, pipe_res, lgbm_models)

    label_map = {clean_col_name(c): c for c in df_clean.columns}
    groups = get_feature_groups(pipe_res)
    feat, grp = summarize_shap(res, groups, label_map)
    is_scale = feat["Kelompok"].isin(GRUP_SKALA)
    other = feat[~is_scale].reset_index(drop=True)
    grp_other = grp.drop(list(GRUP_SKALA))
    kg_skala = res["shap"][feat.loc[is_scale, "kolom"]].sum(axis=1).abs().mean()

    deret_angka(
        [
            (grp.index[0].split(" (")[0], f"Kelompok terpenting (±{grp.iloc[0]:,.0f} Kg)"),
            (grp.index[1].split(" (")[0], f"Kelompok berikutnya (±{grp.iloc[1]:,.0f} Kg)"),
            (other.loc[0, "Fitur"], f"Teratas di luar skala lahan (±{other.loc[0, COL_IMP]:,.0f} Kg)"),
        ]
    )

    t_inter, t_grup, t_fitur, t_telusur, t_tabel = st.tabs(
        ["Interpretasi", "Per kelompok", "Per prediktor", "Telusuri prediktor", "Tabel lengkap"]
    )
    with t_inter:
        tulis_interpretasi(nama, feat, other, kg_skala, grp_other, groups, is_scale)
    with t_grup:
        tampil(grafik_batang(grp.index, grp.values, f"Kepentingan per kelompok, {nama}"), key="shap_grp")
    with t_fitur:
        cakupan = st.radio(
            "Prediktor yang ditampilkan", ["Semua prediktor", "Di luar skala lahan"], horizontal=True, key="shap_cakupan"
        )
        data = feat if cakupan == "Semua prediktor" else other
        top = data[data[COL_IMP] > 1e-6].head(C["n_top"])
        a, b = st.columns(2, gap="large")
        fig = grafik_batang(top["Fitur"], top[COL_IMP], "Prediktor teratas")
        fig.update_layout(height=210 + 30 * len(top))
        tampil(fig, a, key="shap_bar")
        tampil(grafik_sebaran_shap(res, top, "Arah pengaruh (1 titik = 1 data uji)"), b, key="shap_bee")
    with t_telusur:
        opsi = feat.loc[feat[COL_IMP] > 1e-6, "Fitur"].tolist()
        awal = opsi.index(other.loc[0, "Fitur"]) if other.loc[0, "Fitur"] in opsi else 0
        pilih = st.selectbox("Prediktor", opsi, index=awal, key=f"shap_dep_{nama}")
        row = feat[feat["Fitur"] == pilih].iloc[0]
        x = res["X"][row["kolom"]]
        d = pd.DataFrame({"nilai": x.astype(str), "SHAP": res["shap"][row["kolom"]]})
        if isinstance(x.dtype, pd.CategoricalDtype):
            urut = sorted(d["nilai"].unique())
        else:
            urut = [str(v) for v in sorted(x.unique())]
        fig = px.box(
            d,
            x="nilai",
            y="SHAP",
            points="all",
            category_orders={"nilai": urut},
            labels={"nilai": pilih, "SHAP": "Nilai SHAP (Kg)"},
            title=f"Pengaruh {pilih} terhadap prediksi, {nama}",
            color_discrete_sequence=[C["c_primary"]],
        )
        fig.add_hline(y=0, line_color="#8FA3B3", line_width=1)
        fig.update_xaxes(type="category")
        tampil(fig, key="shap_dep_fig")
        st.caption(f"{row['Arah pengaruh']}. Di atas garis 0 menaikkan prediksi, di bawahnya menurunkan.")
    with t_tabel:
        tabel(feat.drop(columns="kolom"), batang=[COL_IMP, COL_HA], fmt={COL_IMP: ",.1f", COL_HA: ",.1f"}, tinggi=640)
    st.caption(
        f"Metode: Kernel SHAP pada {len(res['X'])} data uji, {res['n_bg']} data latar k-means dari "
        f"data latih; SHAP komponen PCA diurai ke fitur asli memakai loading × nilai terstandar. "
        f"Rata-rata prediksi (nilai dasar): {res['base']:,.0f} Kg."
    )


def tulis_interpretasi(nama, feat, other, kg_skala, grp_other, groups, is_scale):
    X_all = pipe_res["X_all"]
    scale_cols = [c for c, g in groups.items() if g in GRUP_SKALA and c != "Hectares"]
    scale_corr = X_all[scale_cols].corrwith(X_all["Hectares"]).abs().min()
    env_cols = [
        c for c, g in groups.items() if g not in GRUP_SKALA and c not in ("Soil_Types", "Nursery")
    ]
    n_env = len(X_all[env_cols].drop_duplicates())
    mae = final_comparison.set_index("Model").loc[nama, "MAE"]
    kg_lain, nama_lain = grp_other.iloc[0], grp_other.index[0]
    loading_agro = pipe_res["loadings_agro"]["Loading PC1"].abs()
    catatan_kembar = ""
    if loading_agro.max() - loading_agro.min() < 1e-3:
        catatan_kembar = (
            f"- **SHAP {len(loading_agro)} input pertanian sama besar** karena nilainya selalu sebanding "
            f"satu sama lain (loading semuanya {loading_agro.iloc[0]:.3f}). Data ini tidak bisa menunjukkan "
            f"input mana yang lebih penting.\n"
        )

    if kg_skala >= kg_lain:
        rasio = f"{kg_skala / kg_lain:,.1f} kali" if kg_lain > 0 else "jauh di atas"
        pembuka = (
            f"**Skala lahan adalah penentu utama prediksi {nama}.** Hectares + Agronomi menggeser "
            f"prediksi rata-rata ±{kg_skala:,.0f} Kg, {rasio} kelompok berikutnya ({nama_lain}, "
            f"±{kg_lain:,.0f} Kg). Wajar, karena targetnya total panen (Kg)."
        )
    else:
        pembuka = (
            f"**Kelompok terpenting pada {nama} adalah {nama_lain}** (±{kg_lain:,.0f} Kg), "
            f"di atas skala lahan (±{kg_skala:,.0f} Kg)."
        )
    daftar = "\n".join(
        f"{i + 1}. **{r['Fitur']}**: ±{r[COL_IMP]:,.0f} Kg per data "
        f"(setara ±{r[COL_HA]:,.0f} Kg/Ha). {r['Arah pengaruh']}."
        for i, r in other.head(5).iterrows()
    )
    panel("temuan").markdown(f"{pembuka}\n\n**Di luar skala lahan, lima prediktor terpenting:**\n\n{daftar}")

    if kg_lain < mae:
        efek = (
            f"Pengaruh terbesar di luar skala lahan (±{kg_lain:,.0f} Kg) lebih kecil daripada "
            f"error rata-rata model (MAE {mae:,.0f} Kg), jadi peringkatnya lemah dan bisa "
            f"berubah antarmodel."
        )
    else:
        efek = (
            f"Pengaruh terbesar di luar skala lahan (±{kg_lain:,.0f} Kg) setara atau melebihi "
            f"error rata-rata model (MAE {mae:,.0f} Kg). Bandingkan dengan model lain sebelum "
            f"menyimpulkan."
        )
    panel("batas").markdown(
        f"**Batas pembacaan**\n\n"
        f"- **Luas lahan dan input pertanian sulit dipisahkan.** Korelasi terendah input dengan "
        f"Hectares: {scale_corr:.3f}. Urutan di dalam kelompok ini (tertinggi: "
        f"{feat[is_scale].iloc[0]['Fitur']}) tidak membuktikan bahwa menambah pupuk per hektar "
        f"menaikkan panen.\n"
        f"{catatan_kembar}"
        f"- **Cuaca hanya punya {n_env} kombinasi unik** dari {len(X_all):,} baris, sehingga "
        f"peringkat antarfitur cuaca bersifat indikatif.\n"
        f"- **Ukuran efek.** {efek}\n"
        f"- SHAP menjelaskan **cara model memprediksi**, bukan hubungan sebab-akibat."
    )


# =============================================================================
# BAGIAN 15. HALAMAN: ML PREDICTION & EXPORT
# =============================================================================
KELOMPOK_INPUT = [  # (nama tab, pola nama kolom); kolom yang tidak cocok masuk "Lainnya"
    (":material/water_drop: Hujan & irigasi", r"in mm\)"),
    (":material/device_thermostat: Suhu", r"temp"),
    (":material/air: Angin", r"wind"),
    (":material/humidity_percentage: Kelembapan", r"humidity"),
    (":material/compost: Pupuk", r"^(dap|urea|potas|micro|weed|pest)"),
    (":material/landscape: Lahan & benih", r"^(hectares|soil|nursery|seedrate|lp_)"),
]
URUTAN_TAB = [5, 4, 0, 1, 2, 3]


def kelompokkan_input(kolom):
    hasil = {KELOMPOK_INPUT[i][0]: [] for i in URUTAN_TAB}
    for c in kolom:
        nama = next((n for n, pola in KELOMPOK_INPUT if re.search(pola, c.lower())), "Lainnya")
        hasil.setdefault(nama, []).append(c)
    return {n: isi for n, isi in hasil.items() if isi}


def batas_numerik(col):
    """Batas isian dari data bersih: (minimum, maksimum, langkah tombol +/-)."""
    nilai = np.sort(df_clean[col].dropna().unique())
    langkah = float(np.diff(nilai).min()) if len(nilai) > 1 else 1.0
    return float(nilai[0]), float(nilai[-1]), round(langkah, 4)


def jaga_batas(kunci, lo, hi):
    """Dipanggil saat isian berubah: nilai di luar batas diubah ke batas terdekat.

    min_value/max_value bawaan Streamlit tidak dipakai karena angka yang ditolak tetap
    tampil di kotak, sementara prediksi diam-diam memakai nilai sebelumnya.
    """
    nilai = st.session_state[kunci]
    st.session_state.pop(f"pesan_{kunci}", None)
    if not lo <= nilai <= hi:
        st.session_state[kunci] = min(max(nilai, lo), hi)
        st.session_state[f"pesan_{kunci}"] = f"{nilai:,.6g} di luar batas, diubah ke {st.session_state[kunci]:,.6g}"


def input_tak_sebanding(masukan):
    """Input pertanian yang takaran per hektarnya di luar takaran pada data."""
    hektar, hasil = masukan["Hectares"], []
    agronomi = pipe_res["loadings_agro"]["Fitur Asli"].tolist()
    for col in df_clean.columns:
        cl = clean_col_name(col)
        if cl not in agronomi:
            continue
        per_ha = df_clean[col] / df_clean["Hectares"]
        lo, hi = per_ha.min() * hektar, per_ha.max() * hektar
        if not lo - 0.011 <= masukan[cl] <= hi + 0.011:  # toleransi pembulatan 2 desimal
            seharusnya = f"{lo:,.6g}" if hi - lo < 0.011 else f"{lo:,.6g} sampai {hi:,.6g}"
            hasil.append(f"{col}: diisi {masukan[cl]:,.6g}, pada data {seharusnya}")
    return hasil


def tampil_hasil(catatan, y_hat):
    """Kartu hasil: total Kg, setara Kg/Ha, dan posisinya terhadap data yang ada."""
    panen, hektar = df_clean[target_col].dropna(), catatan["Hectares"]
    beda = (y_hat / panen.mean() - 1) * 100
    rinci = {
        "Dibanding rata-rata data": f"{abs(beda):,.0f}% lebih {'tinggi' if beda >= 0 else 'rendah'}",
        "Lebih tinggi dari": f"{(panen < y_hat).mean() * 100:,.0f}% data panen",
    }
    if hektar > 0:
        rinci = {"Setara per hektar": f"{y_hat / hektar:,.0f} Kg/Ha", **rinci}
    baris = "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in rinci.items())
    st.markdown(
        f'<div class="hasil"><div>Perkiraan panen, {html.escape(catatan["Model"])}</div>'
        f'<div class="angka">{y_hat:,.0f} <small>Kg</small></div><dl>{baris}</dl></div>',
        unsafe_allow_html=True,
    )
    fig = histogram(pd.DataFrame({target_col: panen}), target_col, "Posisi di antara data panen", warna=C["c_low"])
    fig.add_vline(
        x=y_hat, line_color=C["c_accent"], line_width=3, annotation_text="Prediksi",
        annotation_position="top left" if y_hat > panen.median() else "top right",
    )
    tampil(fig, key="sim_posisi", tinggi=270)


def halaman_simulasi():
    kepala("ML Prediction", TEKS["ket_sim"])
    masukan = {}
    kiri, kanan = st.columns([3, 2], gap="large")
    with kiri:
        st.subheader("Kondisi lahan")
        st.caption(TEKS["sim_ket"])
        kelompok = kelompokkan_input([c for c in df_clean.columns if c != target_col])
        for tab, daftar in zip(st.tabs([re.sub(r":material/\w+:\s*", "", g) for g in kelompok]), kelompok.values()):
            kolom = tab.columns(2, gap="medium")
            for i, col in enumerate(daftar):
                cl = clean_col_name(col)
                with kolom[i % 2]:
                    if isinstance(df_clean[col].dtype, pd.CategoricalDtype):
                        opsi = df_clean[col].cat.categories.tolist()
                        modus = df_clean[col].mode()[0]
                        masukan[cl] = st.selectbox(col, opsi, index=opsi.index(modus), key=f"inp_{cl}")
                    else:
                        lo, hi, langkah = batas_numerik(col)
                        kunci = f"inp_{cl}"
                        if kunci not in st.session_state:  # isian awal: median
                            st.session_state[kunci] = float(df_clean[col].median())
                            st.session_state.pop(f"pesan_{kunci}", None)
                        masukan[cl] = st.number_input(
                            col, step=langkah, key=kunci, on_change=jaga_batas, args=(kunci, lo, hi)
                        )
                        pesan = st.session_state.get(f"pesan_{kunci}")
                        st.caption(
                            f"Batas: {lo:,.6g} sampai {hi:,.6g}" + (f". **:orange[{pesan}]**" if pesan else "")
                        )
    with kanan:
        with panel("sim"):
            nama = st.selectbox("Model", ALL_MODEL_NAMES, index=IDX_MODEL, key="pred_mdl")
            jalankan = st.button(
                ":material/calculate: Prediksi hasil panen", type="primary", key="btn_sim", **LEBAR
            )
        catatan = {"Model": nama}
        catatan.update({c: masukan[clean_col_name(c)] for c in df_clean.columns if c != target_col})
        riwayat = st.session_state.setdefault("riwayat_sim", [])
        kunci_hasil = f"Prediksi {target_col}"
        if jalankan:
            with st.spinner(f"Menghitung prediksi dengan {nama}..."):
                f = make_batch_predictor(nama, pipe_res, lgbm_models)
                y_hat = float(f(pd.DataFrame([masukan]))[0])
            riwayat.append({**catatan, kunci_hasil: round(y_hat, 2)})
        if not riwayat:
            st.caption(TEKS["sim_kosong"])
            return
        terakhir = riwayat[-1]
        if any(terakhir[k] != v for k, v in catatan.items()):
            st.info("Isian sudah berubah. Angka di bawah masih dari prediksi terakhir.")
        tampil_hasil(terakhir, terakhir[kunci_hasil])
        lama = {clean_col_name(k): v for k, v in terakhir.items()}
        janggal = input_tak_sebanding(lama)
        if janggal:
            st.warning(
                f"**Kombinasi ini tidak ada di data untuk lahan {lama['Hectares']:g} hektar**, "
                "jadi prediksinya kurang bisa diandalkan:\n\n" + "\n".join(f"- {j}" for j in janggal)
            )
        st.caption(f"Tersimpan sebagai Simulasi {len(riwayat)}. Unduh semua hasil di menu Export.")


def tabel_riwayat():
    """Baris = variabel (x lalu y), kolom = Simulasi 1, Simulasi 2, dan seterusnya."""
    riwayat = st.session_state.get("riwayat_sim", [])
    hasil = pd.DataFrame({"Variabel": list(riwayat[0])})
    for i, catatan in enumerate(riwayat, start=1):
        hasil[f"Simulasi {i}"] = pd.Series([catatan[v] for v in hasil["Variabel"]], dtype=object)
    return hasil


def ke_excel(df, lembar):
    """Isi file .xlsx, atau None jika openpyxl belum terpasang."""
    try:
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        return None
    memori = io.BytesIO()
    with pd.ExcelWriter(memori, engine="openpyxl") as penulis:
        df.to_excel(penulis, sheet_name=lembar, index=False)
        ws = penulis.sheets[lembar]
        ws.freeze_panes = "B2"
        for sel in ws[1]:
            sel.font = Font(bold=True, color="FFFFFF")
            sel.fill = PatternFill("solid", fgColor=C["c_primary"].lstrip("#"))
        for sel in ws[ws.max_row]:
            sel.font = Font(bold=True)
        for i in range(1, ws.max_column + 1):
            ws.column_dimensions[get_column_letter(i)].width = 36 if i == 1 else 16
    return memori.getvalue()


def _hapus_simulasi(semua):
    riwayat = st.session_state.get("riwayat_sim", [])
    if semua:
        riwayat.clear()
    elif riwayat:
        riwayat.pop()


def halaman_export():
    kepala("Export", TEKS["ket_export"])
    st.subheader("Data dan hasil analisis")
    berkas = [
        ("Data bersih", f"{len(df_clean):,} baris setelah pembersihan.", df_clean, "data_bersih.csv"),
        ("Evaluasi model", "Best parameter, RMSE, MAE, dan R² untuk tujuh skenario.", tabel_evaluasi(), "evaluasi_model.csv"),
        ("Uji statistik", "ANOVA, Kruskal-Wallis, dan eta-squared.", compute_cat_stats(df_clean, target_col), "uji_statistik.csv"),
    ]
    for i, (nama, ket, data, file) in enumerate(berkas):
        with st.container(key=f"baris_{i}") if _versi >= (1, 39) else st.container():
            a, b = st.columns([4, 1])
            a.markdown(f"**{nama}**  \n{ket}")
            b.download_button(
                ":material/download: Unduh CSV", data.to_csv(index=False).encode("utf-8-sig"),
                file, "text/csv", key=f"btn_ekspor_{i}", **LEBAR,
            )

    st.subheader("Hasil simulasi")
    if not st.session_state.get("riwayat_sim"):
        with panel("kosong"):
            st.markdown(TEKS["sim_ekspor_kosong"])
            st.page_link(HALAMAN["sim"], label="Jalankan prediksi pertama", icon=":material/calculate:")
        return
    data = tabel_riwayat()
    st.markdown(f"**{data.shape[1] - 1} simulasi tersimpan.** {TEKS['sim_ekspor_ket']}")
    tombol = st.columns(4)
    excel = ke_excel(data, "Simulasi")
    if excel:
        tombol[0].download_button(
            ":material/table_view: Unduh Excel", excel, "hasil_simulasi.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="btn_sim_xlsx", **LEBAR,
        )
    tombol[1].download_button(
        ":material/download: Unduh CSV", data.to_csv(index=False).encode("utf-8-sig"),
        "hasil_simulasi.csv", "text/csv", key="btn_sim_csv", **LEBAR,
    )
    tombol[2].button(
        ":material/undo: Hapus terakhir", on_click=_hapus_simulasi, args=(False,), key="btn_sim_pop", **LEBAR
    )
    tombol[3].button(
        ":material/delete: Hapus semua", on_click=_hapus_simulasi, args=(True,), key="btn_sim_clear", **LEBAR
    )
    kolom_sim = [c for c in data.columns if c != "Variabel"]
    tampilan = data.copy()
    for c in kolom_sim:
        tampilan[c] = [
            f'<span class="nilai">{html.escape(v if isinstance(v, str) else format_sel(v))}</span>' for v in data[c]
        ]
    tabel(tampilan, mentah=kolom_sim, sorot_baris=len(data) - 1, tinggi=640)


# =============================================================================
# BAGIAN 16. MENU SAMPING
# =============================================================================
# kelompok -> [(kunci, nama menu, ikon, fungsi halaman)]. Menu pertama jadi halaman awal.
MENU = {
    "Mulai": [
        ("intro", "Introduction", "home", halaman_intro),
        ("kamus", "Kamus Variabel", "menu_book", halaman_kamus),
    ],
    "Data": [
        ("dash", "Dashboard", "dashboard", halaman_dashboard),
        ("eda", "Data Analysis", "analytics", halaman_eda),
    ],
    "Model": [
        ("model", "Evaluasi Model", "leaderboard", halaman_model),
        ("shap", "SHAP", "psychology", halaman_shap),
        ("sim", "ML Prediction", "calculate", halaman_simulasi),
    ],
    "Unduhan": [
        ("export", "Export", "download", halaman_export),
    ],
}
HALAMAN = {
    kunci: st.Page(fungsi, title=nama, icon=f":material/{ikon}:", url_path=kunci, default=kunci == "intro")
    for daftar in MENU.values()
    for kunci, nama, ikon, fungsi in daftar
}
halaman_aktif = st.navigation(
    {grup: [HALAMAN[baris[0]] for baris in daftar] for grup, daftar in MENU.items()}
)

LOGO = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 206 34" width="206" height="34">'
    '<rect y="1" width="32" height="32" rx="6" fill="#5FA9D8"/>'
    '<path d="M0 12 L32 6 M0 24 L32 18 M13 1 L18 33" stroke="#0F3350" stroke-width="3" fill="none"/>'
    '<path d="M16.5 20.5 L32 18 V27 A6 6 0 0 1 26 33 H18 Z" fill="#E9B44C"/>'
    f'<text x="43" y="23" font-family="Plus Jakarta Sans, Segoe UI, Roboto, Arial, sans-serif" font-size="17" '
    f'font-weight="700" fill="#FFFFFF">{html.escape(TEKS["merek"])}</text></svg>'
)
st.logo(LOGO, size="large") if _versi >= (1, 39) else st.logo(LOGO)

with st.sidebar:
    info = {
        "Baris awal": f"{df_raw.shape[0]:,}",
        "Baris bersih": f"{df_clean.shape[0]:,}",
        "Prediktor": df_clean.shape[1] - 1,
        "Sumber hasil": "Notebook" if HASIL else "Bawaan app",
    }
    st.markdown(
        '<div class="info-data">' + "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in info.items()) + "</div>",
        unsafe_allow_html=True,
    )

halaman_aktif.run()
