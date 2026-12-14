import re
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
DATA_FILE = "hasil_klaster_dan_topik (2).csv"
TOP_N, RANDOM_STATE = 10, 42

# Nama topik disusun dari kata kunci tiap klaster (lihat tab "Kata Kunci" untuk verifikasi)
NAMA = {0: "Harga Checkout Tidak Sesuai",
        1: "Keluhan Beragam",
        2: "Iklan Mengganggu",
        3: "Gagal Akses & Pembayaran",
        4: "Pengiriman Lambat"}
WARNA = {0: "#EE4D2D", 1: "#7f8c9b", 2: "#f4a261", 3: "#2a9d8f", 4: "#4575b4"}
ORANYE, ABU = "#EE4D2D", "#6b7280"

# Hasil evaluasi dari notebook (K = 2..10)
K_RANGE = list(range(2, 11))
EVAL_KMEANS = pd.DataFrame({
    "K": K_RANGE,
    "Inertia": [854.3264, 841.8208, 832.7527, 825.9627, 818.8173, 814.9102, 809.3196, 804.7817, 799.7489],
    "Silhouette": [0.0374, 0.0343, 0.0407, 0.0438, 0.0372, 0.0382, 0.0384, 0.0406, 0.0388],
    "Davies-Bouldin": [5.0482, 5.2898, 6.0348, 5.3888, 5.5019, 5.6449, 5.9159, 5.2810, 5.3455],
    "Koherensi NPMI": [0.1305, 0.0805, 0.0804, 0.0694, 0.0755, 0.0600, 0.0754, 0.0647, -0.0096],
}).set_index("K")
COH = pd.DataFrame({
    "LSA": [0.1248, 0.1469, 0.0356, 0.0013, 0.0009, -0.0050, -0.0156, 0.0018, -0.0698],
    "NMF": [0.1738, 0.0958, 0.1146, 0.0589, 0.0678, 0.0763, 0.0597, 0.0242, 0.0352],
    "LDA": [0.1066, 0.0772, 0.1022, 0.0838, 0.0709, 0.0849, 0.0969, 0.0646, 0.0805],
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
    df = pd.read_csv(DATA_FILE)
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


def nama(c):
    return NAMA.get(c, f"Klaster {c}")


def tampil(fig):
    st.pyplot(fig)
    plt.close(fig)


# ============================== TAMPILAN ==============================
st.set_page_config(page_title="Topic Modeling Shopee", page_icon="🛍️", layout="wide")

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
  <h1>🛍️ Topic Modeling Ulasan Negatif Shopee</h1>
  <p>Klasterisasi K-Means + TF-IDF pada ulasan rating 1-2 di Google Play Store</p>
</div>
""", unsafe_allow_html=True)

df, tfidf, X, terms, ids, pusat, koord = muat()
K = len(ids)
total = len(df)
ukuran = df["klaster"].value_counts().reindex(ids)
top_idx = {c: pusat[i].argsort()[::-1][:TOP_N] for i, c in enumerate(ids)}

terbesar = ukuran.idxmax()
spesifik = ukuran.drop(index=[c for c in ids if nama(c) == "Keluhan Beragam"], errors="ignore")
terbanyak_spesifik = spesifik.idxmax() if len(spesifik) else terbesar

m1, m2, m3, m4 = st.columns(4)
m1.metric("Ulasan negatif", f"{total:,}")
m2.metric("Jumlah klaster", K)
m3.metric("Topik spesifik terbanyak", nama(terbanyak_spesifik))
m4.metric("Rata-rata kata/ulasan", f"{df['teks_stem'].str.split().str.len().mean():.1f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Ringkasan", "🔑 Kata Kunci", "🗺️ Sebaran & Evaluasi", "🔎 Jelajahi Ulasan", "✍️ Coba Prediksi"])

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
        ax.set_title("Distribusi topik permasalahan")
        ax.grid(axis="y", visible=False)
        plt.tight_layout()
        tampil(fig)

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
        ax.set_title("Proporsi tiap topik")
        plt.tight_layout()
        tampil(fig)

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
        ax.set_title("Komposisi rating per topik")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
        ax.grid(axis="x", visible=False)
        plt.tight_layout()
        tampil(fig)

    with kanan2:
        panjang = df.assign(kata=df["content"].astype(str).str.split().str.len())
        rata = panjang.groupby("klaster")["kata"].mean().reindex(ids)
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        ax.bar([nama(c) for c in rata.index], rata.values,
               color=[WARNA.get(c, ABU) for c in rata.index], width=0.65)
        for i, v in enumerate(rata.values):
            ax.text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)
        ax.set_ylabel("Rata-rata jumlah kata")
        ax.set_title("Panjang ulasan per topik")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="x", visible=False)
        plt.tight_layout()
        tampil(fig)

    with st.expander("ℹ️ Catatan interpretasi"):
        st.markdown(
            f"- Klaster **{nama(terbesar)}** memuat {ukuran[terbesar] / total * 100:.1f}% ulasan. "
            "Isinya campuran banyak keluhan pendek, jadi bukan satu topik yang spesifik.\n"
            "- Topik spesifik (iklan, pengiriman, harga, akses/pembayaran) lebih kecil tetapi lebih mudah ditindaklanjuti.\n"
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
            ax.set_title(f"{nama(c)} (n={ukuran[c]})", fontsize=10)
            ax.set_xlabel("Rata-rata TF-IDF")
            ax.grid(axis="y", visible=False)
            plt.tight_layout()
            tampil(fig)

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
    ax.set_title("Heatmap kata kunci utama per klaster")
    plt.tight_layout()
    tampil(fig)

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
    ax.set_title("Sebaran ulasan per klaster")
    ax.legend(markerscale=1.5, frameon=False, fontsize=9)
    plt.tight_layout()
    tampil(fig)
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
    tampil(fig)
    st.caption("Lingkaran hitam menandai K = 5 yang dipakai. Silhouette tertinggi ada di K = 5.")

    st.subheader("Perbandingan koherensi LSA, NMF, dan LDA")
    fig, ax = plt.subplots(figsize=(9, 4))
    for kol, mk, wr in [("LSA", "o", "#4575b4"), ("NMF", "s", ORANYE), ("LDA", "^", "#2a9d8f")]:
        ax.plot(COH.index, COH[kol], marker=mk, label=kol, color=wr, linewidth=2)
    ax.axhline(0, color="#999", linewidth=0.8)
    ax.set_xlabel("Jumlah topik")
    ax.set_ylabel("Koherensi NPMI")
    ax.set_xticks(COH.index)
    ax.set_title("Perbandingan koherensi topik")
    ax.legend(frameon=False)
    plt.tight_layout()
    tampil(fig)
    st.caption("NMF mencapai koherensi tertinggi pada K = 2 (0,1738), diikuti LSA pada K = 3 dan LDA pada K = 2.")

    with st.expander("ℹ️ Catatan kualitas klaster"):
        st.markdown(
            "Silhouette tertinggi hanya sekitar 0,044, artinya batas antar klaster tidak tegas. "
            "Ini lazim pada teks ulasan yang pendek dan beragam. Hasil sebaiknya dibaca sebagai "
            "pengelompokan tema keluhan, bukan pemisahan yang ketat.")

# ---------------------------------------------------------------- TAB 4
with tab4:
    st.subheader("Jelajahi ulasan")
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
    st.caption(f"{len(tampilan)} ulasan ditemukan")
    st.dataframe(tampilan, hide_index=True, height=420)

# ---------------------------------------------------------------- TAB 5
with tab5:
    st.subheader("Prediksi topik ulasan baru")
    st.caption("Ulasan dibersihkan seperti pada preprocessing, lalu dicocokkan ke pusat klaster terdekat (cosine similarity).")
    contoh = st.selectbox("Contoh cepat", [
        "(tulis sendiri)",
        "iklannya mengganggu banget, muncul terus waktu buka aplikasi",
        "pengiriman lama banget, paket belum sampai berhari-hari",
        "harga di pencarian beda dengan harga saat checkout",
        "tidak bisa login dan tidak bisa bayar pakai cod"])
    teks = st.text_area("Tulis ulasan negatif:", value="" if contoh.startswith("(") else contoh, height=110)

    if st.button("Prediksi topik", type="primary") and teks.strip():
        bersih = preprocess(teks)
        vec = tfidf.transform([bersih])
        if vec.nnz == 0:
            st.warning("Kata-kata di ulasan ini tidak dikenali model. Coba kalimat yang lebih lengkap.")
        else:
            sim = cosine_similarity(vec, pusat)[0]
            terbaik = ids[int(sim.argmax())]
            st.success(f"Topik terdekat: **{nama(terbaik)}**")
            st.caption(f"Teks setelah preprocessing: {bersih}")

            urut = np.argsort(sim)
            fig, ax = plt.subplots(figsize=(7, 3.2))
            ax.barh([nama(ids[i]) for i in urut], sim[urut],
                    color=[WARNA.get(ids[i], ABU) if ids[i] == terbaik else "#d1d5db" for i in urut], height=0.6)
            for j, i in enumerate(urut):
                ax.text(sim[i] + 0.005, j, f"{sim[i]:.3f}", va="center", fontsize=9)
            ax.set_xlim(0, max(sim.max() * 1.25, 0.1))
            ax.set_xlabel("Kemiripan dengan pusat klaster")
            ax.set_title("Skor kemiripan per topik")
            ax.grid(axis="y", visible=False)
            plt.tight_layout()
            tampil(fig)
