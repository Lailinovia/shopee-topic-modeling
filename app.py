import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

plt.rcParams.update({
    "figure.dpi": 110,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.titleweight": "bold",
})
WARNA = ["#4575b4", "#d73027"]
SINGKAT = {0: "Kendala Umum", 1: "Iklan Mengganggu"}

DATA_FILE = "hasil_klaster_dan_topik (2).csv"
K_NMF, TOP_N, RANDOM_STATE = 2, 10, 42

NAMA_TOPIK = {0: "Kendala Umum (akun, pembayaran, pengiriman, pesanan)",
              1: "Iklan Mengganggu / Memaksa"}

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


@st.cache_resource
def latih_model():
    df = pd.read_csv(DATA_FILE)
    df = df[df["score"].isin([1, 2])].dropna(subset=["teks_stem"]).reset_index(drop=True)
    df["teks_stem"] = df["teks_stem"].astype(str)
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.80, sublinear_tf=True)
    X = tfidf.fit_transform(df["teks_stem"])
    nmf = NMF(n_components=K_NMF, init="nndsvda", random_state=RANDOM_STATE, max_iter=500)
    W = nmf.fit_transform(X)
    df["topik"] = np.where(X.getnnz(axis=1) > 0, W.argmax(axis=1), -1)
    return df, tfidf, nmf


st.set_page_config(page_title="Topic Modeling Shopee", layout="wide")
st.title("Topic Modeling Ulasan Negatif Shopee")
st.caption("Metode: TF-IDF + NMF (K=2), berdasarkan 906 ulasan rating 1-2")

df, tfidf, nmf = latih_model()
terms = np.array(tfidf.get_feature_names_out())

tab1, tab2 = st.tabs(["Ringkasan Topik", "Coba Prediksi"])

with tab1:
    d = df[df["topik"] >= 0]
    dist = d["topik"].value_counts().sort_index()
    total = int(dist.sum())

    m1, m2, m3 = st.columns(3)
    m1.metric("Total ulasan negatif", total)
    m2.metric(SINGKAT[0], f"{int(dist.get(0, 0))} ({dist.get(0, 0) / total * 100:.1f}%)")
    m3.metric(SINGKAT[1], f"{int(dist.get(1, 0))} ({dist.get(1, 0) / total * 100:.1f}%)")

    kiri, kanan = st.columns(2)

    with kiri:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        label = [SINGKAT[i] for i in dist.index]
        ax.barh(label[::-1], dist.values[::-1], color=[WARNA[i] for i in dist.index][::-1])
        for i, v in enumerate(dist.values[::-1]):
            ax.text(v + 8, i, f"{v} ({v / total * 100:.1f}%)", va="center")
        ax.set_xlim(0, dist.max() * 1.3)
        ax.set_xlabel("Jumlah ulasan")
        ax.set_title("Distribusi topik permasalahan")
        plt.tight_layout()
        st.pyplot(fig)

    with kanan:
        silang = pd.crosstab(d["topik"], d["score"], normalize="index") * 100
        silang.index = [SINGKAT[i] for i in silang.index]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        silang.plot(kind="bar", stacked=True, ax=ax,
                    color=["#d73027", "#fc8d59"][:silang.shape[1]])
        ax.set_title("Komposisi rating per topik (%)")
        ax.set_ylabel("%")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="Rating")
        plt.tight_layout()
        st.pyplot(fig)

    st.subheader("Kata kunci tiap topik")
    kol = st.columns(K_NMF)
    for t in range(K_NMF):
        idx = nmf.components_[t].argsort()[::-1][:TOP_N]
        with kol[t]:
            fig, ax = plt.subplots(figsize=(5, 3.8))
            ax.barh(terms[idx][::-1], nmf.components_[t][idx][::-1], color=WARNA[t])
            ax.set_title(f"Topik {t}: {SINGKAT[t]} (n={int(dist.get(t, 0))})")
            ax.set_xlabel("Bobot NMF")
            plt.tight_layout()
            st.pyplot(fig)

    st.subheader("Contoh ulasan")
    for t in range(K_NMF):
        st.markdown(f"**Topik {t}: {NAMA_TOPIK[t]}**")
        st.dataframe(d[d["topik"] == t][["score", "content"]].head(5),
                     use_container_width=True)

with tab2:
    teks = st.text_area("Tulis ulasan negatif:", placeholder="contoh: iklannya mengganggu banget")
    if st.button("Prediksi topik") and teks.strip():
        bersih = preprocess(teks)
        vec = tfidf.transform([bersih])
        if vec.nnz == 0:
            st.warning("Kata-kata di ulasan ini tidak dikenali model. Coba kalimat yang lebih lengkap.")
        else:
            skor = nmf.transform(vec)[0]
            st.success(f"Topik: {NAMA_TOPIK[int(skor.argmax())]}")
            st.caption(f"Teks setelah preprocessing: {bersih}")
