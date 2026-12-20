# Shopee Topic Modeling

Aplikasi Streamlit untuk mengeksplorasi dan mengelompokkan ulasan negatif Shopee menggunakan K-Means dan TF-IDF. Notebook penelitian yang disimpan di folder ini mengikuti hasil Colab terbaru.

## Sumber data

- `FP-DM-B-10-DATASET.csv` tetap menjadi arsip data mentah project.
- `ulasan_shopee_preprocessed.csv` berisi keluaran preprocessing terbaru: 1.872 ulasan dengan 9 kolom, termasuk `teks_stem` dan `jumlah_token`.
- `hasil_klaster_dan_topik (2).csv` berisi 907 ulasan rating 1–2 dengan hasil K-Means, NMF, LDA, probabilitas topik LDA, dan label interpretasi K-Means.

## Tahapan dan hasil

Notebook menggunakan 2.500 ulasan (500 per rating), dari periode 21 November sampai 10 Desember 2026. Funnel preprocessing: 2.500 data awal, 1.933 setelah menghapus ulasan di bawah 3 kata, 1.928 setelah deduplikasi, dan 1.872 setelah syarat minimal 2 token.

Pemodelan utama menggunakan `teks_stem` untuk TF-IDF (`ngram_range=(1, 2)`, `min_df=3`, `max_df=0.80`, `sublinear_tf=True`) dan K-Means (`k-means++`, `n_init=20`, `random_state=42`). Ulasan rating 1–2 dimodelkan dengan K=5. Hasilnya: silhouette 0,0311, Davies–Bouldin 5,2590, dan koherensi NPMI 0,0478.

| Klaster | Label interpretasi | Jumlah | Persentase |
|---:|---|---:|---:|
| 0 | Iklan Memaksa | 135 | 14,9% |
| 1 | Iklan Mengganggu | 40 | 4,4% |
| 2 | Keluhan Beragam | 505 | 55,7% |
| 3 | Pengiriman Lambat | 105 | 11,6% |
| 4 | Gagal Akses & Pembayaran | 122 | 13,5% |

Label mengikuti kata kunci dan contoh ulasan aktual setiap klaster. Silhouette tertinggi pada rentang K=2–10 adalah 0,0406 (K=3 dan K=10); K=5 dipertahankan untuk interpretasi yang digunakan di dashboard. Di antara LSA, NMF, dan LDA, koherensi NPMI maksimum masing-masing adalah 0,1283 (LSA, K=2), 0,1752 (NMF, K=2), dan 0,1256 (LDA, K=5).

## Menjalankan aplikasi

```powershell
python -m streamlit run app.py --server.port 8501
```

Gunakan interpreter Python yang sudah memasang paket di `requirements.txt` jika perintah `python` tidak dikenali.
