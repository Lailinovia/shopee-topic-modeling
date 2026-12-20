import re
import os
from html import escape
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ============================== KONFIGURASI ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = "hasil_klaster_dan_topik (2).csv"
TOP_N, RANDOM_STATE = 10, 42
RAW_TOTAL = 2500
RAW_MEAN_WORDS = 16.5688
RAW_RATING_COUNTS = {rating: 500 for rating in range(1, 6)}
FUNNEL_COUNTS = [2500, 1933, 1928, 1872]

# Nama topik disusun dari kata kunci tiap klaster (lihat tab "Kata Kunci" untuk verifikasi)
NAMA = {0: "Iklan Memaksa",
        1: "Iklan Mengganggu",
        2: "Keluhan Beragam",
        3: "Pengiriman Lambat",
        4: "Gagal Akses & Pembayaran"}
WARNA = {0: "#EE4D2D", 1: "#7f8c9b", 2: "#f4a261", 3: "#2a9d8f", 4: "#4575b4"}
ORANYE, ABU = "#EE4D2D", "#6b7280"

# Hasil evaluasi dari notebook (K = 2..10)
K_RANGE = list(range(2, 11))
EVAL_KMEANS = pd.DataFrame({
    "K": K_RANGE,
    "Inertia": [855.5982, 843.0708, 834.1858, 827.4551, 821.0899, 815.1554, 811.6123, 807.0100, 804.1723],
    "Silhouette": [0.0370, 0.0334, 0.0406, 0.0311, 0.0309, 0.0365, 0.0354, 0.0401, 0.0406],
    "Davies-Bouldin": [5.0554, 5.1642, 6.2355, 5.2590, 5.6073, 5.3547, 6.0100, 5.6515, 6.1098],
    "Koherensi NPMI": [0.1320, 0.0632, 0.0910, 0.0478, 0.0861, 0.1095, 0.1031, 0.0663, 0.0644],
}).set_index("K")
COH = pd.DataFrame({
    "LSA": [0.1283, 0.1175, 0.0298, -0.0451, -0.0167, -0.0110, -0.0463, -0.0351, -0.0543],
    "NMF": [0.1752, 0.0841, 0.1150, 0.0578, 0.0849, 0.0740, 0.0564, 0.0213, 0.0108],
    "LDA": [0.0551, 0.0900, 0.1146, 0.1256, 0.0905, 0.0890, 0.0844, 0.0803, 0.0874],
}, index=K_RANGE)

plt.rcParams.update({
    "figure.dpi": 110, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
})

# ============================== PREPROCESSING ==============================
SLANG = {
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "g": "tidak", "ngga": "tidak", "nggak": "tidak",
    "enggak": "tidak", "tdk": "tidak", "gabisa": "tidak bisa", "gajelas": "tidak jelas",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "krn": "karena", "karna": "karena",
    "jd": "jadi", "tp": "tapi", "tpi": "tapi", "dr": "dari", "sm": "sama", "lg": "lagi", "lgi": "lagi",
    "trus": "terus", "trs": "terus", "mulu": "terus", "bs": "bisa", "blm": "belum",
    "udh": "sudah", "udah": "sudah", "dah": "sudah", "sdh": "sudah",
    "lbh": "lebih", "msh": "masih", "org": "orang", "hrs": "harus", "jgn": "jangan",
    "bgt": "banget", "smua": "semua", "sllu": "selalu", "bkn": "bukan",
    "sy": "saya", "sya": "saya", "gw": "saya", "gue": "saya", "gua": "saya", "ku": "saya", "lu": "kamu",
    "aja": "saja", "doang": "saja", "kalo": "kalau", "klo": "kalau", "pake": "pakai",
    "cuman": "cuma", "cm": "cuma", "dikit": "sedikit", "sampe": "sampai", "bener": "benar",
    "gimana": "bagaimana", "kayak": "seperti", "kaya": "seperti", "ilang": "hilang", "liat": "lihat",
    "males": "malas", "pesen": "pesan", "dapet": "dapat", "ngasih": "kasih", "emang": "memang",
    "gitu": "begitu", "tau": "tahu", "makasih": "terimakasih",
    "hrg": "harga", "brg": "barang", "rb": "ribu", "co": "checkout", "chekout": "checkout",
    "spaylater": "paylater", "eror": "error",
    "shope": "shopee", "shoppe": "shopee", "shoope": "shopee", "shopi": "shopee",
    "apk": "aplikasi", "app": "aplikasi",
}
KEEP_DARI_SASTRAWI = {"tidak", "tak", "bisa", "belum", "bukan", "jangan", "lama", "masuk",
                      "tiba", "datang", "kembali", "balik", "keluar", "naik", "kena", "baik",
                      "enak", "kurang", "percuma", "cukup"}
STOP_DOMAIN = {"shopee", "aplikasi", "kak", "kakak", "min", "admin", "bintang", "nya", "ny",
               "tolong", "terima", "kasih", "terimakasih", "maaf", "mendadak", "banget", "sih",
               "deh", "dong", "lah", "nih", "tuh", "tu", "ni", "kok", "ko", "kan", "pun",
               "yaa", "yah", "eh", "si"}
KEEP_SHORT = {"hp", "cs", "ai", "tv", "ok"}
JANGAN_STEM = {"spinjam", "paylater", "shopeepay", "shopeefood", "shopeevip", "ongkir",
               "checkout", "error", "voucher", "video", "spx", "cod", "vip", "login", "update",
               "download", "game", "live", "chat", "seller", "bug", "stuck", "hp", "cs", "ai",
               "tv", "ok", "akun", "iklan"}
STOPWORDS = (set(StopWordRemoverFactory().get_stop_words()) - KEEP_DARI_SASTRAWI) | STOP_DOMAIN


def bersihkan_teks(teks):
    t = str(teks).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"[@#]\w+", " ", t)
    t = re.sub(r'\btiba(?:[\s\-]+tiba|2|²|["”])', " mendadak ", t)
    t = re.sub(r"\b([a-z]+)[2²]", r"\1 \1", t)
    t = re.sub(r'(?<!["“”])\b([a-z]+)["”](?=[\s,.!?]|$)', r"\1 \1", t)
    t = re.sub(r"[_\-/]", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


@st.cache_resource
def get_stemmer():
    return StemmerFactory().create_stemmer()


def preprocess(teks):
    stemmer = get_stemmer()
    t = " ".join(SLANG.get(w, w) for w in bersihkan_teks(teks).split())
    token = [w for w in t.split()
             if not (len(w) < 2 or (len(w) == 2 and w not in KEEP_SHORT)) and w not in STOPWORDS]
    stem = [w if w in JANGAN_STEM else stemmer.stem(w) for w in token]
    return " ".join(w for w in stem if len(w) >= 2 and w not in STOPWORDS)


# ============================== DATA & MODEL ==============================
@st.cache_resource
def muat():
    df = pd.read_csv(os.path.join(BASE_DIR, DATA_FILE))
    df = df[df["score"].isin([1, 2])].dropna(subset=["teks_stem", "klaster"]).reset_index(drop=True)
    df["klaster"] = df["klaster"].astype(int)
    df["teks_stem"] = df["teks_stem"].astype(str)
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.80, sublinear_tf=True)
    X = tfidf.fit_transform(df["teks_stem"])
    terms = np.array(tfidf.get_feature_names_out())
    ids = sorted(df["klaster"].unique())
    pusat = np.vstack([np.asarray(X[(df["klaster"] == c).values].mean(axis=0)).ravel() for c in ids])
    koord = TruncatedSVD(n_components=2, random_state=RANDOM_STATE).fit_transform(X)
    return df, tfidf, X, terms, ids, pusat, koord


@st.cache_data
def muat_eda():
    prep = pd.read_csv(os.path.join(BASE_DIR, "ulasan_shopee_preprocessed.csv"))
    prep["at"] = pd.to_datetime(prep["at"], errors="coerce")
    prep["jumlah_kata"] = prep["content"].fillna("").astype(str).str.split().str.len()
    prep["jumlah_token"] = pd.to_numeric(prep["jumlah_token"], errors="coerce").fillna(0).astype(int)
    return prep


def nama(c):
    return NAMA.get(c, f"Klaster {c}")


def tampil(fig, judul=None, keterangan=None):
    with st.container(border=True):
        if judul:
            st.markdown(
                f'<div class="chart-card-heading"><div><strong>{judul}</strong>'
                f'<small>{keterangan or ""}</small></div>'
                '<span>Colab Auto-Render</span></div>',
                unsafe_allow_html=True,
            )
        st.pyplot(fig, width="stretch")
    plt.close(fig)


def tampilkan_kartu_metrik(metrics):
    cards = []
    for label, value, caption, icon in metrics:
        cards.append(
            f'<article class="metric-card"><div class="metric-card-top">'
            f'<span class="metric-card-label">{escape(str(label))}</span>'
            f'<span class="metric-card-icon" aria-hidden="true"><svg viewBox="0 0 24 24">{icon}</svg></span>'
            f'</div><div class="metric-card-main"><strong class="metric-card-value">{escape(str(value))}</strong>'
            f'<span class="metric-card-caption">{escape(str(caption))}</span></div></article>'
        )
    st.markdown('<div class="metrics-grid">' + ''.join(cards) + '</div>', unsafe_allow_html=True)


# ============================== TAMPILAN ==============================
st.set_page_config(page_title="Topic Modeling Shopee", page_icon="🛍️", layout="wide")

st.html("""
<script>
(() => {
  const doc = window.parent.document;
  const repairFields = () => {
    doc.querySelectorAll('input[autocomplete=""], textarea[autocomplete=""], select[autocomplete=""]').forEach((field) => {
      field.setAttribute('autocomplete', 'off');
    });

    doc.querySelectorAll('label').forEach((label) => {
      if (label.control) return;
      let parent = label.parentElement;
      for (let depth = 0; parent && depth < 8; depth += 1, parent = parent.parentElement) {
        const field = parent.querySelector('input:not([type="hidden"]), textarea, select');
        if (!field) continue;
        if (!field.id) field.id = `accessible-field-${Math.random().toString(36).slice(2)}`;
        label.htmlFor = field.id;
        break;
      }
    });
  };

  repairFields();
  new MutationObserver(repairFields).observe(doc.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ['autocomplete']
  });
})();
</script>
""", unsafe_allow_javascript=True)

st.markdown(f"""
<style>
.block-container {{padding-top: 2rem;}}
.hero {{background: linear-gradient(120deg, {ORANYE}, #ff8a5c); padding: 1.6rem 2rem;
        border-radius: 16px; color: white; margin-bottom: 1.2rem;}}
.hero h1 {{color: white; margin: 0; font-size: 2rem;}}
.hero p {{margin: .3rem 0 0 0; opacity: .92;}}
div[data-testid="stMetric"] {{background: #fff7f4; border: 1px solid #ffd9cc;
        padding: .8rem 1rem; border-radius: 12px;}}
</style>
<div class="hero">
  <h1>Topic Modeling Ulasan Negatif Shopee</h1>
  <p>Klasterisasi K-Means + TF-IDF pada ulasan rating 1-2 di Google Play Store</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
:root { --brand:#c32608; --brand-bright:#ed4d2d; --ink:#35221e; --muted:#755f59;
        --line:#efc0b5; --wash:#fff0ed; --page:#fff8f6; }
.stApp, [data-testid="stAppViewContainer"] {background:var(--page);color:var(--ink);}
[data-testid="stHeader"] {background:transparent;}
.metrics-grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin:16px 0 18px;}
.metric-card {box-sizing:border-box;height:142px;min-width:0;display:flex;flex-direction:column;padding:20px;
  border:1px solid var(--line);border-radius:16px;background:#fff;box-shadow:0 2px 3px rgba(90,35,20,.04);}
.metric-card-top {height:36px;flex:0 0 36px;display:flex;align-items:flex-start;justify-content:space-between;gap:8px;}
.metric-card-label {padding-top:13px;color:#604842;font-size:11px;font-weight:600;line-height:1.3;}
.metric-card-icon {width:36px;height:36px;flex:0 0 36px;display:grid;place-items:center;box-sizing:border-box;
  border:1px solid var(--line);border-radius:12px;background:#fff0ed;color:var(--brand-bright);}
.metric-card-icon svg {width:16px;height:16px;fill:currentColor;stroke:currentColor;stroke-width:1.8;}
.metric-card-main {flex:1;min-height:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;transform:translateY(7px);text-align:center;}
.metric-card-value {max-width:100%;color:var(--ink);font-size:22px;font-weight:700;line-height:1.25;overflow-wrap:anywhere;}
.metric-card-caption {max-width:100%;color:var(--muted);font-size:10px;font-weight:400;line-height:1.35;text-align:center;overflow-wrap:anywhere;}
@media(max-width:900px) {.metrics-grid {grid-template-columns:repeat(2,minmax(0,1fr));}}
@media(max-width:520px) {.metrics-grid {grid-template-columns:1fr;gap:10px;}.metric-card {height:132px;}}

.block-container {max-width:1200px;padding:24px 24px 48px;}
body,body p,body h1,body h2,body h3,body h4,body h5,body h6,body label,body input,body textarea,
body button,body [data-testid="stMetricValue"],body [data-testid="stMetricLabel"] {font-family:'Poppins',sans-serif;}
[data-testid="stAppViewContainer"] *:not(svg):not(path):not([data-testid*="Icon"]):not([class*="material-symbols"]) {
  font-family:'Poppins',sans-serif !important;
}
.hero {position:relative;box-sizing:border-box;min-height:88px;padding:16px 210px 16px 88px;
  border-radius:20px;background:linear-gradient(110deg,#b92305,#df3818);color:#fff;
  margin-bottom:22px;box-shadow:0 5px 10px rgba(100,35,20,.12);}
.hero h1 {color:#fff;margin:0;font-size:20px;font-weight:700;line-height:1.3;}
.hero h1:before {content:"";position:absolute;left:26px;top:50%;transform:translateY(-50%);
  width:48px;height:48px;display:block;border-radius:15px;background-color:#fff;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 48 48'%3E%3Cpath fill='%23ed4d2d' d='M15 17v-3a9 9 0 0 1 18 0v3h4a3 3 0 0 1 3 3v19a3 3 0 0 1-3 3H11a3 3 0 0 1-3-3V20a3 3 0 0 1 3-3zm4 0h10v-3a5 5 0 0 0-10 0z'/%3E%3Ctext x='24' y='34' text-anchor='middle' font-family='Arial,sans-serif' font-size='18' font-weight='700' fill='white'%3ES%3C/text%3E%3C/svg%3E");background-position:center;background-repeat:no-repeat;background-size:34px 34px;animation:shopeeLogoFloat 2.8s ease-in-out infinite;}
@keyframes shopeeLogoFloat {0%,100% {transform:translateY(-50%) translateY(0);}50% {transform:translateY(-50%) translateY(-4px);}}
.hero p {color:#fff;margin:3px 0 0;opacity:.94;font-size:12px;line-height:1.4;}
.hero:after {content:"✓  Model siap digunakan";position:absolute;right:24px;top:50%;transform:translateY(-50%);
  padding:8px 13px;background:#fff;color:var(--brand);border-radius:999px;font-size:11px;font-weight:600;white-space:nowrap;}.app-navbar {box-sizing:border-box;display:flex;align-items:center;gap:16px;width:100%;min-height:62px;
  margin:4px 0 22px;padding:8px 18px 8px 16px;border:1px solid var(--line);border-radius:20px;background:var(--wash);}
.app-brand {display:flex;align-items:center;gap:10px;flex:0 0 235px;min-width:0;color:var(--ink);}
.app-logo {position:relative;display:block;width:40px;height:40px;flex:0 0 40px;overflow:hidden;border-radius:50%;background:var(--brand);color:white;}
.app-logo:before {content:"";position:absolute;inset:0;background:url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCA0OCA0OCI+PHBhdGggZD0iTTQgNDhjMS04IDctMTIgMTUtMTRoMTBjOCAyIDE0IDYgMTUgMTQiIGZpbGw9IiMyOTI1MjIiLz48cGF0aCBkPSJtMTUgMzQgOSA1IDktNS0zIDE0SDE4eiIgZmlsbD0iI2Y0NzcyZSIvPjxwYXRoIGQ9Ik0xMiAxOEMxMiA4IDE3IDMgMjQgM3MxMyA1IDEzIDE1djVIMTJ6IiBmaWxsPSIjZjQ3NzJlIiBzdHJva2U9IiMzNTIyMWUiIHN0cm9rZS13aWR0aD0iMS41Ii8+PHBhdGggZD0iTTEwIDE4YzctNCAyMS00IDI5IDBsLTIgNUgxMnoiIGZpbGw9IiMyOTI1MjIiIHN0cm9rZT0iIzM1MjIxZSIgc3Ryb2tlLXdpZHRoPSIxLjQiLz48cGF0aCBkPSJNMTQgMjJjMC02IDQtOSAxMC05czEwIDMgMTAgOXY3YzAgNi00IDEwLTEwIDEwcy0xMC00LTEwLTEweiIgZmlsbD0iI2ZmZDJhZCIgc3Ryb2tlPSIjMzUyMjFlIiBzdHJva2Utd2lkdGg9IjEuNCIvPjxwYXRoIGQ9Ik0xOCAyNXEyIDIgNCAwbTQgMHEyIDIgNCAwIiBmaWxsPSJub25lIiBzdHJva2U9IiMzNTIyMWUiIHN0cm9rZS13aWR0aD0iMS43IiBzdHJva2UtbGluZWNhcD0icm91bmQiLz48cGF0aCBkPSJNMTkgMzFxNSAzIDEwIDAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzM1MjIxZSIgc3Ryb2tlLXdpZHRoPSIxLjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPjxwYXRoIGQ9Ik0xOSAzMnE1IDcgMTAgMHoiIGZpbGw9IiM1NDI1MWUiLz48cGF0aCBkPSJNMjEgMzRxMyAyIDYgMCIgZmlsbD0iI2Y0Nzc2OCIvPjxwYXRoIGQ9Im0yNyAzNSA1LTIgMTIgNXY5SDI5eiIgZmlsbD0iI2I5Nzc0MCIgc3Ryb2tlPSIjMzUyMjFlIiBzdHJva2Utd2lkdGg9IjEuMyIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIvPjxwYXRoIGQ9Im0yOSAzNyA4IDN2NyIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjOGM1MjJlIiBzdHJva2Utd2lkdGg9IjEiLz48L3N2Zz4=") center/36px 36px no-repeat;animation:courierBob 2.2s ease-in-out infinite;}
@keyframes courierBob {0%,100% {transform:translateY(0);}50% {transform:translateY(-1px);}}
.app-brand-copy {display:flex;flex-direction:column;line-height:1.25;}
.app-brand-copy strong {font-size:14px;font-weight:600;}
.app-brand-copy small {font-size:10px;font-weight:500;color:#684d46;}
.app-nav-links {display:flex;align-items:center;gap:4px;margin-left:0;min-width:0;}
.app-nav-button {display:flex;align-items:center;justify-content:center;gap:7px;min-height:38px;padding:0 11px;
  white-space:nowrap;border:1px solid transparent;border-radius:12px;background:transparent;color:#493b37;
  font:600 13px/1.2 'Poppins',sans-serif;cursor:pointer;transition:background .18s ease,color .18s ease,transform .18s ease,box-shadow .18s ease;}
.app-nav-button svg {width:15px;height:15px;flex:0 0 15px;fill:none;stroke:currentColor;stroke-width:2;
  stroke-linecap:round;stroke-linejoin:round;transition:transform .2s ease;}
.app-nav-button svg .solid {fill:currentColor;stroke:none;}
.app-nav-button:hover {color:var(--brand);transform:translateY(-1px);}
.app-nav-button:hover svg {transform:scale(1.12);}
.app-nav-button.active {border-color:var(--line);background:#fff;color:var(--brand);
  box-shadow:0 2px 4px rgba(110,40,20,.08);}
.app-nav-button.active svg {animation:navIconFloat 2.4s ease-in-out infinite;}
@keyframes navIconFloat {0%,100% {transform:translateY(0);}50% {transform:translateY(-2px);}}
[data-testid="stTabs"] [role="tablist"] {display:none!important;}
h1,h2,h3 {color:var(--ink);letter-spacing:-.02em;}
h2 {font-size:20px !important;font-weight:650 !important;}
[data-testid="stCaptionContainer"] {color:var(--muted);}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,
[data-testid="stSelectbox"] [data-baseweb="select"]>div {border-color:var(--line);border-radius:12px;background:#fff;}
[data-testid="stTextInput"] input:focus,[data-testid="stTextArea"] textarea:focus {
  border-color:var(--brand-bright);box-shadow:0 0 0 1px var(--brand-bright);}
div[data-testid="stButton"] button[kind="primary"] {background:var(--brand);border:1px solid var(--brand);
  color:#fff;border-radius:12px;padding:10px 18px;font-weight:600;}
div[data-testid="stButton"] button[kind="primary"]:hover {background:#a91e04;border-color:#a91e04;}
div[data-testid="stButton"] {display:flex;justify-content:flex-end;margin-top:12px;padding-top:8px;
  border-top:1px solid var(--line);}
[data-testid="stDataFrame"] {border:1px solid var(--line);border-radius:14px;overflow:hidden;background:#fff;}
[data-testid="stVerticalBlockBorderWrapper"] {border:1px solid var(--line);border-radius:16px;background:#fff;padding:14px;}
.chart-card-heading {display:flex;align-items:center;justify-content:space-between;gap:12px;margin:0 0 12px;padding:2px 2px 0;color:var(--ink);}
.chart-card-heading strong {display:block;font-size:14px;font-weight:600;line-height:1.4;}
.chart-card-heading small {display:block;margin-top:3px;color:var(--muted);font-size:10px;line-height:1.45;}
.chart-card-heading span {flex:0 0 auto;padding:4px 9px;border-radius:999px;background:#ffd9d1;color:#7b291b;font-size:9px;font-weight:600;}
[data-testid="stExpander"] {margin-top:12px;border:1px solid var(--line);border-radius:14px;background:#fff;overflow:hidden;}
[data-testid="stExpander"] summary {display:flex!important;align-items:center!important;gap:12px;height:64px;min-height:64px;
  box-sizing:border-box;padding:0 24px!important;color:var(--ink);font-family:'Poppins',sans-serif!important;
  font-size:14px!important;font-weight:600!important;}
[data-testid="stExpander"] summary [data-testid="stMarkdownContainer"] {display:flex;align-items:center;padding:0!important;}
[data-testid="stExpander"] summary .material-symbols-rounded {display:inline-flex;align-items:center;justify-content:center;
  font-size:18px!important;line-height:1;}
[data-testid="stExpanderDetails"] [data-testid="stMarkdownContainer"] {padding:0 18px 10px;}
.prediction-heading {display:flex;align-items:center;justify-content:space-between;margin:0 0 12px;
  padding-bottom:12px;border-bottom:1px solid var(--line);color:var(--ink);font-size:18px;font-weight:600;line-height:1.4;}
.prediction-heading span {color:#16834a;font-size:18px;}
[data-testid="stVerticalBlockBorderWrapper"]:has(.prediction-heading) {padding:22px 22px 30px!important;min-width:0;}
[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stTextArea"]) {padding:22px;}
.prediction-result {margin:4px 0 16px;padding:18px 20px;border:1px solid #a8e6bf;border-radius:14px;
  background:#dcfce7;color:#14532d;line-height:1.55;}
.prediction-result span {display:block;margin-bottom:7px;font-size:12px;font-weight:600;}
.prediction-result strong {font-size:20px;line-height:1.4;}
.prediction-cleaned {margin:16px 0 18px;padding:18px 20px;border:1px solid var(--line);border-radius:14px;
  background:#fff0ed;color:#5b4540;font-size:13px;line-height:1.6;overflow-wrap:anywhere;}
.prediction-cleaned code {display:block;margin-top:7px;padding:0;background:transparent;color:var(--ink);
  font-family:'Poppins',sans-serif;font-size:13px;white-space:pre-wrap;overflow-wrap:anywhere;}
.prediction-empty {min-height:156px;max-width:440px;margin:0 auto 18px;display:grid;place-items:center;
  border:1px dashed var(--line);border-radius:14px;background:#fff4f1;color:var(--muted);
  text-align:center;padding:24px;font-size:15px;line-height:1.6;}
@media(max-width:760px) {
  .block-container {padding:16px 16px 32px;}
  .app-navbar {align-items:flex-start;flex-direction:column;gap:10px;padding:12px;}
  .app-brand {flex-basis:auto;}
  .app-nav-links {width:100%;overflow-x:auto;margin-left:0;}
  .app-nav-button {padding:0 8px;font-size:11px;}
  [data-testid="stTabs"] [role="tablist"] {overflow-x:auto;}
}
</style>
""", unsafe_allow_html=True)

df, tfidf, X, terms, ids, pusat, koord = muat()
prep_ringkasan = muat_eda()
K = len(ids)
total = len(df)
ukuran = df["klaster"].value_counts().reindex(ids)
top_idx = {c: pusat[i].argsort()[::-1][:TOP_N] for i, c in enumerate(ids)}

terbesar = ukuran.idxmax()
spesifik = ukuran.drop(index=[c for c in ids if nama(c) == "Keluhan Beragam"], errors="ignore")
terbanyak_spesifik = spesifik.idxmax() if len(spesifik) else terbesar

caption_topik = int(ukuran[terbanyak_spesifik])
persen_topik = caption_topik / total * 100
ikon_ulasan = '<path d="M5 5h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2h-5l-4 3v-3H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2z"/><path d="m12 8 .9 1.8 2 .3-1.45 1.4.34 2-1.79-.95-1.79.95.34-2-1.45-1.4 2-.3z" fill="white" stroke="white"/>'
ikon_klaster = '<circle cx="12" cy="12" r="2.2"/><circle cx="5" cy="8" r="1.5"/><circle cx="19" cy="8" r="1.5"/><circle cx="7" cy="18" r="1.5"/><circle cx="17" cy="18" r="1.5"/><path d="m7 9 3 2m7-2-3 2m-6 7 3-3m6 3-3-3M12 5v4"/>'
ikon_topik = '<path d="M4 10v4h3l5 4V6l-5 4z"/><path d="M15 9q4 3 0 6m2-9q7 6 0 12" fill="none" stroke="currentColor" stroke-linecap="round"/>'
ikon_rata = '<path d="M5 8h14v2H5zm0 6h9v2H5z"/>'
tampilkan_kartu_metrik([
    ("Ulasan negatif", f"{total:,}", "Rating 1-2 Google Play Store", ikon_ulasan),
    ("Jumlah klaster", str(K), "Klaster K-Means + TF-IDF", ikon_klaster),
    ("Topik spesifik terbanyak", nama(terbanyak_spesifik),
     f"{caption_topik} ulasan ({persen_topik:.1f}%)", ikon_topik),
    ("Rata-rata kata/ulasan", f"{RAW_MEAN_WORDS:.1f}",
     "Rata-rata data scraping notebook", ikon_rata),
])

st.html("""
<nav class="app-navbar" id="shopee-navbar" aria-label="Navigasi Topic Modeling">
  <div class="app-brand">
    <span class="app-logo" aria-hidden="true"></span>
    <span class="app-brand-copy"><strong>Shopee Analytics</strong><small>Topic Modeling</small></span>
  </div>
  <div class="app-nav-links" role="tablist" aria-label="Halaman analisis">
    <button class="app-nav-button" type="button" role="tab" aria-selected="false" data-tab="0">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path class="solid" d="M4 19V10h4v9H4zm6 0V5h4v14h-4zm6 0v-7h4v7h-4z"/></svg>Ringkasan
    </button>
    <button class="app-nav-button" type="button" role="tab" aria-selected="false" data-tab="1">
      <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="8" cy="10" r="3"/><path d="M11 10h10v3h-3v3h-3v-3h-4"/></svg>Kata Kunci
    </button>
    <button class="app-nav-button" type="button" role="tab" aria-selected="false" data-tab="2">
      <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="7" r="2.5"/><circle cx="12" cy="18" r="2.5"/><path d="m8 7 7.5 0M7.5 8l3.5 7.5m5.5-6.5-3.5 7"/></svg>Sebaran &amp; Evaluasi
    </button>
    <button class="app-nav-button" type="button" role="tab" aria-selected="false" data-tab="3">
      <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10" cy="10" r="6"/><path d="m14.5 14.5 5 5M4 20h7m-7-4h4"/></svg>Jelajahi Ulasan
    </button>
    <button class="app-nav-button" type="button" role="tab" aria-selected="false" data-tab="4">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 18h6m-5 3h4m-2-19a7 7 0 0 0-4 12.75c.7.45 1 1.1 1 2.25h6c0-1.15.3-1.8 1-2.25A7 7 0 0 0 12 2z"/><path d="M12 6v3m-2-1 2 1 2-1"/></svg>Coba Prediksi
    </button>
    <button class="app-nav-button" type="button" role="tab" aria-selected="false" data-tab="5">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 19h16M7 16V9m5 7V5m5 11v-4"/></svg>EDA
    </button>
  </div>
</nav>
<script>
(() => {
  const doc = window.document;
  const nav = doc.getElementById('shopee-navbar');
  if (!nav) return;
  const links = Array.from(nav.querySelectorAll('[data-tab]'));
  const syncTabs = () => {
    const nativeTabs = Array.from(doc.querySelectorAll('[data-testid="stTabs"] [role="tablist"] [role="tab"]'));
    if (nativeTabs.length !== links.length) return;
    links.forEach((link, index) => {
      const nativeTab = nativeTabs[index];
      if (!link.dataset.bound) {
        link.addEventListener('click', () => nativeTabs[index].click());
        link.dataset.bound = 'true';
      }
      const active = nativeTab.getAttribute('aria-selected') === 'true';
      link.classList.toggle('active', active);
      if (link.getAttribute('aria-selected') !== String(active)) {
        link.setAttribute('aria-selected', String(active));
      }
    });
  };
  syncTabs();
  new MutationObserver(syncTabs).observe(doc.body, {
    childList: true, subtree: true, attributes: true, attributeFilter: ['aria-selected']
  });
})();
</script>
""", unsafe_allow_javascript=True)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Ringkasan", "Kata Kunci", "Sebaran & Evaluasi", "Jelajahi Ulasan", "Coba Prediksi", "EDA"])

# ---------------------------------------------------------------- TAB 1
with tab1:
    kiri, kanan = st.columns([1.15, 1])

    with kiri:
        urut = ukuran.sort_values()
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        ax.barh([nama(c) for c in urut.index], urut.values,
                color=[WARNA.get(c, ABU) for c in urut.index], height=0.65)
        for i, v in enumerate(urut.values):
            ax.text(v + total * 0.01, i, f"{v} ({v / total * 100:.1f}%)", va="center", fontsize=9)
        ax.set_xlim(0, urut.max() * 1.28)
        ax.set_xlabel("Jumlah ulasan")
        
        ax.grid(axis="y", visible=False)
        plt.tight_layout()
        tampil(fig, "Distribusi topik permasalahan", "Jumlah ulasan per klaster K-Means")

    with kanan:
        fig, ax = plt.subplots(figsize=(5, 3.8))
        urut2 = ukuran.sort_index()
        wedges, _, autot = ax.pie(
            urut2.values, colors=[WARNA.get(c, ABU) for c in urut2.index],
            autopct=lambda p: f"{p:.0f}%" if p >= 5 else "",
            startangle=90, pctdistance=0.78,
            wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2))
        for t in autot:
            t.set_color("white"); t.set_fontweight("bold"); t.set_fontsize(9)
        ax.text(0, 0, f"{total}\nulasan", ha="center", va="center", fontsize=12, fontweight="bold")
        ax.legend(wedges, [nama(c) for c in urut2.index], loc="center left",
                  bbox_to_anchor=(0.95, 0.5), frameon=False, fontsize=8)
        
        plt.tight_layout()
        tampil(fig, "Proporsi tiap topik", f"Persentase dari total {total} ulasan")

    kiri2, kanan2 = st.columns(2)
    with kiri2:
        silang = pd.crosstab(df["klaster"], df["score"], normalize="index") * 100
        silang = silang.reindex(ids)
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        bawah = np.zeros(len(silang))
        for r, warna in [(1, "#d73027"), (2, "#fc8d59")]:
            if r in silang.columns:
                ax.bar([nama(c) for c in silang.index], silang[r], bottom=bawah,
                       color=warna, label=f"Rating {r}", width=0.65)
                for i, v in enumerate(silang[r]):
                    ax.text(i, bawah[i] + v / 2, f"{v:.0f}%", ha="center", va="center",
                            color="white", fontsize=9, fontweight="bold")
                bawah += silang[r].values
        ax.set_ylabel("% ulasan")
        
        ax.tick_params(axis="x", rotation=20)
        ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
        ax.grid(axis="x", visible=False)
        plt.tight_layout()
        tampil(fig, "Komposisi rating per topik", "Perbandingan rating 1 dan rating 2 pada setiap klaster")

    with kanan2:
        panjang = df.assign(kata=df["content"].astype(str).str.split().str.len())
        rata = panjang.groupby("klaster")["kata"].mean().reindex(ids)
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        ax.bar([nama(c) for c in rata.index], rata.values,
               color=[WARNA.get(c, ABU) for c in rata.index], width=0.65)
        for i, v in enumerate(rata.values):
            ax.text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)
        ax.set_ylabel("Rata-rata jumlah kata")
        
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="x", visible=False)
        plt.tight_layout()
        tampil(fig, "Panjang ulasan per topik", "Rata-rata jumlah kata pada tiap klaster")

    with st.expander("Catatan interpretasi"):
        st.markdown(
            f"- Klaster **{nama(terbesar)}** memuat {ukuran[terbesar] / total * 100:.1f}% ulasan. "
            "Isinya campuran banyak keluhan pendek, jadi bukan satu topik yang spesifik.\n"
            "- Topik iklan, pengiriman, dan akses/pembayaran lebih spesifik sehingga lebih mudah ditindaklanjuti.\n"
            "- Data bersumber dari sampel berstrata (500 ulasan per rating) pada periode 21 Nov - 10 Des 2026, "
            "jadi proporsi tidak mewakili seluruh pengguna Shopee.")

# ---------------------------------------------------------------- TAB 2
with tab2:
    st.subheader("Kata kunci tiap klaster")
    st.caption("Bobot = rata-rata TF-IDF kata pada klaster tersebut.")
    kolom = st.columns(3)
    for i, c in enumerate(ids):
        idx = top_idx[c]
        with kolom[i % 3]:
            fig, ax = plt.subplots(figsize=(4.8, 3.8))
            ax.barh(terms[idx][::-1], pusat[i][idx][::-1], color=WARNA.get(c, ABU), height=0.7)
            ax.set_xlabel("Rata-rata TF-IDF")
            ax.grid(axis="y", visible=False)
            plt.tight_layout()
            tampil(fig, nama(c), f"n={ukuran[c]} | Bobot rata-rata TF-IDF")

    st.subheader("Perbandingan kata antar klaster")
    kata_pop = sorted({terms[j] for c in ids for j in top_idx[c][:5]})
    kj = [list(terms).index(w) for w in kata_pop]
    mat = pusat[:, kj]
    mat_norm = mat / mat.max(axis=0, keepdims=True)
    fig, ax = plt.subplots(figsize=(max(8, len(kata_pop) * 0.55), 3.6))
    im = ax.imshow(mat_norm, cmap="Oranges", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(kata_pop)))
    ax.set_xticklabels(kata_pop, rotation=55, ha="right")
    ax.set_yticks(range(K))
    ax.set_yticklabels([nama(c) for c in ids])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, label="Intensitas relatif", fraction=0.025, pad=0.02)
    plt.tight_layout()
    tampil(fig, "Perbandingan kata antar klaster", "Intensitas relatif kata kunci utama pada setiap klaster")

# ---------------------------------------------------------------- TAB 3
with tab3:
    st.subheader("Sebaran ulasan (proyeksi SVD 2D)")
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for c in ids:
        m = (df["klaster"] == c).values
        ax.scatter(koord[m, 0], koord[m, 1], s=18, alpha=0.65, color=WARNA.get(c, ABU),
                   label=f"{nama(c)} ({m.sum()})", edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Komponen 1")
    ax.set_ylabel("Komponen 2")
    ax.legend(markerscale=1.5, frameon=False, fontsize=9)
    plt.tight_layout()
    tampil(fig, "Sebaran ulasan per klaster", "Proyeksi TruncatedSVD ke dua komponen utama")
    st.caption("Proyeksi 2D hanya ilustrasi. Tumpang tindih visual wajar pada data teks pendek.")

    st.subheader("Evaluasi jumlah klaster K-Means")
    pilihan = [("Inertia", "Elbow (inertia)", "makin kecil makin rapat"),
               ("Silhouette", "Silhouette (cosine)", "makin tinggi makin baik"),
               ("Davies-Bouldin", "Davies-Bouldin", "makin rendah makin baik"),
               ("Koherensi NPMI", "Koherensi topik (NPMI)", "makin tinggi makin baik")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2))
    for ax, (kol, judul, ket) in zip(axes.ravel(), pilihan):
        ax.plot(EVAL_KMEANS.index, EVAL_KMEANS[kol], marker="o", color=ORANYE, linewidth=2)
        ax.scatter([5], [EVAL_KMEANS.loc[5, kol]], s=140, facecolor="none",
                   edgecolor="#222", linewidth=1.8, zorder=5)
        ax.set_title(judul)
        ax.set_xlabel("Jumlah klaster (K)")
        ax.set_ylabel(ket, fontsize=8)
        ax.set_xticks(EVAL_KMEANS.index)
    plt.tight_layout()
    tampil(fig, "Evaluasi jumlah klaster K-Means", "Perbandingan inertia, silhouette, Davies-Bouldin, dan koherensi NPMI")
    st.caption("Lingkaran hitam menandai K = 5 yang dipakai. Silhouette tertinggi 0,0406 pada K = 3 dan K = 10; K = 5 dipilih untuk interpretasi topik.")

    st.subheader("Perbandingan koherensi LSA, NMF, dan LDA")
    fig, ax = plt.subplots(figsize=(9, 4))
    for kol, mk, wr in [("LSA", "o", "#4575b4"), ("NMF", "s", ORANYE), ("LDA", "^", "#2a9d8f")]:
        ax.plot(COH.index, COH[kol], marker=mk, label=kol, color=wr, linewidth=2)
    ax.axhline(0, color="#999", linewidth=0.8)
    ax.set_xlabel("Jumlah topik")
    ax.set_ylabel("Koherensi NPMI")
    ax.set_xticks(COH.index)
    ax.legend(frameon=False)
    plt.tight_layout()
    tampil(fig, "Perbandingan koherensi LSA, NMF, dan LDA", "Koherensi topik untuk beberapa nilai K")
    st.caption("NMF mencapai koherensi tertinggi pada K = 2 (0,1752), LSA pada K = 2 (0,1283), dan LDA pada K = 5 (0,1256).")

    with st.expander("Catatan kualitas klaster"):
        st.markdown(
            "Silhouette tertinggi 0,0406, artinya batas antar klaster tidak tegas. "
            "Ini lazim pada teks ulasan yang pendek dan beragam. Hasil sebaiknya dibaca sebagai "
            "pengelompokan tema keluhan, bukan pemisahan yang ketat.")

# ---------------------------------------------------------------- TAB 4
with tab4:
    st.subheader("Jelajahi ulasan")
    with st.container(border=True):
        c1, c2 = st.columns([1, 2])
        pilih = c1.selectbox("Topik", ["Semua"] + [f"{c} - {nama(c)}" for c in ids])
        cari = c2.text_input("Cari kata dalam ulasan", placeholder="contoh: iklan, paylater, kurir")

    hasil = df.copy()
    if pilih != "Semua":
        hasil = hasil[hasil["klaster"] == int(pilih.split(" - ")[0])]
    if cari.strip():
        hasil = hasil[hasil["content"].astype(str).str.contains(cari.strip(), case=False, na=False)]

    tampilan = hasil.assign(topik=hasil["klaster"].map(nama))[["score", "topik", "content"]]
    tampilan.columns = ["Rating", "Topik", "Ulasan"]
    with st.container(border=True):
        st.caption(f"{len(tampilan)} ulasan ditemukan")
        st.dataframe(tampilan, hide_index=True, height=420, width="stretch")

# ---------------------------------------------------------------- TAB 5
with tab5:
    st.subheader("Prediksi topik ulasan baru")
    st.caption("Ulasan dibersihkan seperti pada preprocessing, lalu dicocokkan ke pusat klaster terdekat (cosine similarity).")
    kolom_input, kolom_hasil = st.columns([1.15, 0.85], gap="large")
    with kolom_input:
        with st.container(border=True):
            contoh = st.selectbox("Contoh cepat", [
                "(tulis sendiri)",
                "iklannya mengganggu banget, muncul terus waktu buka aplikasi",
                "pengiriman lama banget, paket belum sampai berhari-hari",
                "harga di pencarian beda dengan harga saat checkout",
                "tidak bisa login dan tidak bisa bayar pakai cod"])
            teks = st.text_area("Tulis ulasan negatif:", value="" if contoh.startswith("(") else contoh, height=100)
            tombol_prediksi = st.button("✦  Prediksi topik", type="primary")

    hasil_prediksi = None
    teks_bersih = ""
    skor_kemiripan = None
    if tombol_prediksi and teks.strip():
        teks_bersih = preprocess(teks)
        vec = tfidf.transform([teks_bersih])
        if vec.nnz == 0:
            st.warning("Kata-kata di ulasan ini tidak dikenali model. Coba kalimat yang lebih lengkap.")
        else:
            skor_kemiripan = cosine_similarity(vec, pusat)[0]
            hasil_prediksi = ids[int(skor_kemiripan.argmax())]

    with kolom_hasil:
        with st.container(border=True):
            st.markdown("<div class='prediction-heading'>Hasil Prediksi Model <span>✓</span></div>",
                        unsafe_allow_html=True)
            if hasil_prediksi is None:
                st.markdown("<div class='prediction-empty'>Hasil prediksi akan tampil di sini setelah ulasan diproses.</div>",
                            unsafe_allow_html=True)
            else:
                st.markdown(
                    f"<div class='prediction-result'><span>Topik terdekat</span><strong>{nama(hasil_prediksi)}</strong></div>",
                    unsafe_allow_html=True)
                st.markdown(
                    f"<div class='prediction-cleaned'><b>Teks setelah preprocessing:</b><br><code>{escape(teks_bersih)}</code></div>",
                    unsafe_allow_html=True)

                urut = np.argsort(skor_kemiripan)
                fig, ax = plt.subplots(figsize=(7, 3.2))
                ax.barh([nama(ids[i]) for i in urut], skor_kemiripan[urut],
                        color=[WARNA.get(ids[i], ABU) if ids[i] == hasil_prediksi else "#d1d5db" for i in urut], height=0.6)
                for j, i in enumerate(urut):
                    ax.text(skor_kemiripan[i] + 0.005, j, f"{skor_kemiripan[i]:.3f}", va="center", fontsize=9)
                ax.set_xlim(0, max(skor_kemiripan.max() * 1.25, 0.1))
                ax.set_xlabel("Kemiripan dengan pusat klaster")
                ax.set_title("Skor kemiripan per topik")
                ax.grid(axis="y", visible=False)
                plt.tight_layout()
                tampil(fig)

# ---------------------------------------------------------------- TAB 6 (EDA)
with tab6:
    prep = prep_ringkasan
    WR = {1: "#d73027", 2: "#fc8d59", 3: "#fee08b", 4: "#91cf60", 5: "#1a9850"}

    st.subheader("Exploratory Data Analysis")
    rentang_eda = (prep["at"].max() - prep["at"].min()).days + 1
    tampilkan_kartu_metrik([
        ("Ulasan hasil scraping", f"{RAW_TOTAL:,}", "Sampel notebook terbaru", ikon_ulasan),
        ("Rentang waktu", f"{rentang_eda} hari", "Periode pada data preprocessing", ikon_klaster),
        ("Rata-rata kata", f"{RAW_MEAN_WORDS:.1f}", "Rata-rata data scraping notebook", ikon_topik),
        ("Setelah preprocessing", f"{len(prep):,}", "Data siap untuk pemodelan", ikon_rata),
    ])

    a, b = st.columns(2)
    with a:
        dist = pd.Series(RAW_RATING_COUNTS)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        bars = ax.bar(dist.index.astype(str), dist.values, color=[WR[int(i)] for i in dist.index])
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8,
                    int(bar.get_height()), ha="center")
        ax.set_xlabel("Rating"); ax.set_ylabel("Jumlah ulasan")
        ax.set_ylim(0, dist.max() * 1.15)
        plt.tight_layout(); tampil(fig, "Distribusi rating (sampel berstrata)", "Jumlah ulasan untuk setiap rating")
        st.caption("Tiap rating sama banyak karena sampel berstrata, bukan distribusi alami Play Store.")
    with b:
        harian = prep.dropna(subset=["at"]).groupby(prep.dropna(subset=["at"])["at"].dt.date).size()
        harian.index = pd.to_datetime(harian.index)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.bar(harian.index, harian.values, color="#4575b4", width=0.8)
        ax.set_ylabel("Jumlah ulasan")
        fig.autofmt_xdate()
        plt.tight_layout(); tampil(fig, "Jumlah ulasan preprocessing per hari", "Tanggal ulasan pada dataset preprocessing terbaru")

    c, d = st.columns(2)
    with c:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.hist(prep["jumlah_kata"].clip(upper=100), bins=40, color="#4575b4")
        ax.set_xlabel("Jumlah kata (dipotong di 100)"); ax.set_ylabel("Jumlah ulasan")
        plt.tight_layout(); tampil(fig, "Distribusi jumlah kata setelah preprocessing", "Panjang teks pada dataset preprocessing; nilai di atas 100 ditampilkan sebagai 100")
    with d:
        kotak = [prep.loc[prep["score"] == r, "jumlah_kata"] for r in [1, 2, 3, 4, 5]]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        bp = ax.boxplot(kotak, patch_artist=True, showfliers=False)
        ax.set_xticklabels(["1", "2", "3", "4", "5"])
        for patch, r in zip(bp["boxes"], [1, 2, 3, 4, 5]):
            patch.set_facecolor(WR[r])
        ax.set_xlabel("Rating"); ax.set_ylabel("Jumlah kata")
        plt.tight_layout(); tampil(fig, "Panjang ulasan preprocessing per rating", "Sebaran jumlah kata pada data preprocessing")

    f, g = st.columns(2)
    with f:
        kosong = (prep.isnull().sum() / max(len(prep), 1) * 100).round(2)
        kosong = kosong[kosong > 0].sort_values()
        if len(kosong):
            fig, ax = plt.subplots(figsize=(6, 2.6))
            ax.barh(kosong.index, kosong.values, color="#e08214")
            for i, v in enumerate(kosong.values):
                ax.text(v + 0.5, i, f"{v:.1f}%", va="center")
            ax.set_xlabel("Persentase baris kosong (%)")
            plt.tight_layout(); tampil(fig, "Nilai kosong per kolom", "Persentase baris yang kosong")
        else:
            st.info("Tidak ada nilai kosong.")
    with g:
        teks = prep["content"].fillna("").astype(str).str.lower().str.strip()
        ringkas = pd.DataFrame({
            "Temuan": ["Duplikat reviewId", "Duplikat isi ulasan", "Token < 2", "Teks stem kosong"],
            "Jumlah": [int(prep["reviewId"].duplicated().sum()), int(teks.duplicated().sum()),
                       int((prep["jumlah_token"] < 2).sum()), int(prep["teks_stem"].isna().sum())]})
        ringkas["Persen"] = (ringkas["Jumlah"] / max(len(prep), 1) * 100).round(2)
        st.markdown("**Kualitas data setelah preprocessing**")
        st.dataframe(ringkas, hide_index=True)

    st.subheader("Hasil preprocessing")
    h, i_ = st.columns(2)
    with h:
        funnel = pd.DataFrame({
            "tahap": ["Data awal (hasil scraping)", "Setelah hapus ulasan < 3 kata",
                      "Setelah hapus duplikat", "Setelah filter akhir (>= 2 token)"],
            "jumlah": FUNNEL_COUNTS})
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.barh(funnel["tahap"][::-1], funnel["jumlah"][::-1], color="#4575b4")
        for j, v in enumerate(funnel["jumlah"][::-1]):
            ax.text(v + max(RAW_TOTAL * 0.006, 1), j, str(v), va="center")
        ax.set_xlim(0, RAW_TOTAL * 1.12)
        plt.tight_layout(); tampil(fig, "Jumlah ulasan pada tiap tahap", "Perubahan jumlah data dari scraping ke hasil preprocessing")
    with i_:
        sebelum = pd.Series(RAW_RATING_COUNTS)
        sesudah = prep["score"].value_counts().sort_index()
        x = np.arange(len(sebelum)); w = 0.38
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.bar(x - w / 2, sebelum.values, w, label="Sebelum", color="#bdbdbd")
        ax.bar(x + w / 2, sesudah.reindex(sebelum.index, fill_value=0).values, w,
               label="Sesudah", color="#4575b4")
        ax.set_xticks(x); ax.set_xticklabels(sebelum.index)
        ax.set_xlabel("Rating")
        ax.legend(frameon=False)
        plt.tight_layout(); tampil(fig, "Per rating: sebelum vs sesudah", "Jumlah ulasan pada setiap rating")

    st.markdown("**Statistik token setelah preprocessing**")
    statistik_token = prep.groupby("score")["jumlah_token"].agg(["mean", "median", "min", "max"]).round(1)
    statistik_token.columns = ["Rata-rata", "Median", "Minimum", "Maksimum"]
    st.dataframe(statistik_token, width="stretch")

    from collections import Counter
    def top_kata(seri, n=12):
        return Counter(w for t in seri.dropna().astype(str) for w in t.split()).most_common(n)
    neg = top_kata(prep.loc[prep["score"] <= 2, "teks_stem"])
    pos = top_kata(prep.loc[prep["score"] >= 4, "teks_stem"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, hasil, judul, warna in [(axes[0], neg, "Ulasan negatif (rating 1-2)", "#d73027"),
                                    (axes[1], pos, "Ulasan positif (rating 4-5)", "#1a9850")]:
        if hasil:
            kata, frek = zip(*hasil)
            ax.barh(kata, frek, color=warna); ax.invert_yaxis()
        ax.set_title(judul); ax.set_xlabel("Frekuensi")
    plt.tight_layout(); tampil(fig, "Kata yang sering muncul", "Frekuensi kata pada ulasan negatif dan positif")

