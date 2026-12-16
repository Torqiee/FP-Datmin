# Emotweeonal: Analysis of EmoTweet Classification by Different Construction

Final project mata kuliah **Data Mining** (Kelompok 8). Proyek ini membangun model klasifikasi emosi untuk tweet berbahasa Indonesia menggunakan dataset **EmoTweetID**.

**Status:** EDA, preprocessing, lima skenario uji coba (S1–S5), dan analisis error selesai. Ringkasan hasil ada di [`results/summary.md`](results/summary.md); yang tersisa slide dan laporan akhir.

## Anggota Kelompok

| No | Nama | NRP |
|----|------|-----|
| 1 | Maria Putu Evelyne Corena Puryatma | 5054251011 |
| 2 | Rafa Rizki Aira Swala | 5054251017 |
| 3 | Dinnetza Araafya Yudetti | 5054251018 |
| 4 | A. Toriq Azhar | 5054251047 |
| 5 | Kadek Nathania Gavrila Astika | 5054251050 |

## Latar Belakang & Tujuan

Media sosial seperti Twitter/X memuat banyak ekspresi emosi dalam teks yang informal: ada slang, singkatan, campur kode Indonesia–Inggris, hashtag, dan emoji. Proyek ini bertujuan untuk:

Emosi dipetakan ke enam emosi dasar Ekman. Masalah ini penting karena bahasa Indonesia tergolong *low-resource* (dataset emosi publik berkualitas masih langka), sementara jumlah tweet terlalu besar untuk dianalisis manual. Potensi penerapan: chatbot/layanan pelanggan yang peka emosi, serta analisis opini terhadap brand, produk, atau kampanye.

1. Melakukan **Exploratory Data Analysis (EDA)** untuk memahami karakteristik tweet dan distribusi emosinya.
2. Menyusun **pipeline preprocessing** teks yang sesuai untuk tweet berbahasa Indonesia.
3. Membangun dan membandingkan **model klasifikasi emosi** multi-kelas.
4. Mengevaluasi performa model dan menganalisis kesalahan klasifikasinya.

## Dataset

**EmoTweetID** — Nugroho (2026), *EmoTweetID: A dataset of Indonesian tweets for emotion classification and word embedding construction*.
Sumber: [Mendeley Data](https://data.mendeley.com/datasets/jzgnjsff9f/5)

Tweet diambil dari X (Twitter) dengan `snscrape` (filter bahasa Indonesia, periode 2020–2021) memakai keyword emosi Ekman dan turunannya. Dari lebih dari 4,5 juta tweet mentah, data dibersihkan menjadi korpus besar tanpa label dan set kecil berlabel. Anotasi manual dilakukan oleh 3 mahasiswa psikologi (*majority voting*, Fleiss' Kappa 0,7323); anotasi otomatis memakai NRC Emotion Lexicon.

Lokasi: `Dataset/Indonesian-Emotion-Tweet-Dataset/`

| File | Jumlah baris | Kolom | Keterangan |
|------|-------------:|-------|------------|
| `EmoTweetID-Human.csv` | 2.243 | `tweet`, `label` | Tweet berlabel hasil anotasi manusia (**dipakai secara default**) |
| `EmoTweetID-Lexicon.csv` | 2.243 | `tweet`, `label` | Tweet yang sama, berlabel hasil anotasi berbasis leksikon (pembanding kualitas label; dilatih dan diuji terpisah) |
| `EmoTweetID-Human-Lexicon-TranslatedEN.csv` | 2.243 | `tweet_en` | Terjemahan bahasa Inggris dari tweet berlabel (tidak dipakai di pipeline utama; opsional) |
| `EmoTweetID-Corpus.csv` | 3.126.987 | `tweet` | Korpus tweet tanpa label (melatih *word embedding* setelah preprocessing yang sama) |
| `EmoTweetID-Corpus-TranslatedEN.csv` | 3.126.987 | `tweet` | Terjemahan bahasa Inggris dari korpus (di luar cakupan proyek) |

### Kelas Emosi

Enam kelas emosi dasar:

| Emosi | Anotasi manusia | Anotasi leksikon |
|-------|----------------:|-----------------:|
| anger | 475 | 422 |
| joy | 429 | 547 |
| fear | 395 | 360 |
| disgust | 355 | 305 |
| sadness | 303 | 314 |
| surprise | 286 | 295 |

Pada anotasi manusia, rasio kelas terbesar terhadap terkecil sekitar 1,66. Distribusinya tidak terlalu timpang, tetapi tetap perlu diperhatikan saat memilih metrik evaluasi.

## Studi Literatur (Paper EmoTweetID)

**Setup paper:** split acak 80% latih / 20% uji (stratified, satu kali), batch 16, Adam, learning rate 2e-3, maksimal 20 epoch dengan *early stopping* (patience 5). Metrik: accuracy dan weighted F1-score. Preprocessing yang dijelaskan (huruf kecil, hapus angka dan tanda baca, tokenisasi) hanya untuk korpus.

**Kekuatan**
- Dataset berskala besar: 3,1 juta tweet tanpa label dan 2.243 tweet berlabel.
- Dasar teori jelas (enam emosi dasar Ekman).
- Anotasi cukup andal (tiga anotator, Fleiss' Kappa 0,7323).
- Dua metode anotasi (manual dan leksikon) sehingga dapat dibandingkan.
- *Reproducible* dan *open access*: dataset, embedding Word2Vec/fastText, dan script tersedia.

**Kelemahan (yang coba kami tangani)**
- Evaluasi hanya satu kali split 80:20, tanpa *cross-validation*.
- Hanya Accuracy dan Weighted F1; tanpa confusion matrix atau evaluasi per kelas.
- Belum dibandingkan dengan pendekatan yang lebih kuat seperti IndoBERT.
- Pengumpulan tweet berdasarkan kata kunci emosi berisiko membuat model hanya menghafal kata tertentu.
- Distribusi kelas tidak seimbang dan belum ditangani khusus.
- Normalisasi slang, stemming, dan penanganan bahasa campuran tidak dijelaskan.

## Metodologi

### A. Exploratory Data Analysis
1. Memuat dataset dan memeriksa tipe data, *missing value*, serta duplikasi
2. Distribusi kelas emosi dan *imbalance ratio*
3. Karakteristik teks: panjang karakter/kata, keberadaan URL, mention, hashtag, dan emoji
4. Kata dominan, baik secara keseluruhan maupun per kelas emosi
5. Sampel tweet per kelas untuk pemeriksaan kualitatif (noise, slang, label ambigu)

### B. Preprocessing
Pipeline yang sudah dijalankan pada `EmoTweetID-Human.csv`:
1. **Deduplikasi**: membuang duplikat dan 14 tweet berlabel konflik (2.243 → 2.200 tweet)
2. **Cleaning & case folding**: huruf kecil, hapus simbol/angka, rapikan kata ulang dan huruf berulang (`hati2` → `hati hati`, `gapapaaaa` → `gapapa`)
3. **Tokenisasi & normalisasi slang**: 5.484 token informal/singkatan dinormalisasi ke bentuk baku (`bgt` → `banget`)
4. **Stopword removal**: 170 stopword bahasa Indonesia dihapus (negasi dan penguat dipertahankan, mis. "tidak senang" ≠ "senang")
5. **Stemming (Sastrawi)**: ke kata dasar (`menangis` → `tangis`), dengan koreksi untuk salah stem

Hasil: vocabulary menyusut dari 8.362 menjadi 6.453 kata.

### C. Representasi Fitur
- TF-IDF (unigram/bigram)
- *Word embedding* fastText/Word2Vec yang dilatih pada `EmoTweetID-Corpus.csv` (untuk BiLSTM)

### D. Pemodelan
- Baseline: Multinomial Naive Bayes, Logistic Regression, Linear SVM
- Deep learning: BiLSTM + fastText dan IndoBERT

### E. Evaluasi
- *Stratified* split 80/20 dan *stratified 5-fold cross-validation*
- Metrik: Accuracy, Precision, Recall, **Macro F1-score**
- *Confusion matrix* dan analisis kesalahan
- Perbandingan hasil antara label manusia dan label leksikon

### F. Skenario Uji Coba

| # | Skenario | Uji | Analisis | PIC |
|---|----------|-----|----------|-----|
| 1 | Validasi data | Single split 80/20 (seperti paper) vs Stratified 5-Fold CV | Apakah skor stabil (simpangan baku kecil) dan tidak bergantung pada satu pembagian data | Toriq |
| 2 | Perbandingan model ML | Multinomial NB vs Logistic Regression vs Linear SVM (semua dengan Grid Search) | Model dengan Macro F1 tertinggi dan waktu training paling efisien | Aira |
| 3 | Representasi fitur | TF-IDF (unigram & bigram) vs Embedding (BiLSTM + fastText) vs IndoBERT | Apakah deep learning benar-benar memberi lonjakan akurasi, atau overfitting pada dataset kecil (2.243 tweet) | Elyne |
| 4 | Kualitas data (duplikat) | Data mentah (masih ada 29 duplikat) vs data bersih (duplikat dihapus sebelum split) | Pengaruh *data leakage*; jika skor turun setelah duplikat dihapus, model sebelumnya hanya menghafal | Arfy |
| 5 | Ketahanan (ablasi) | Label human vs label leksikon; menyembunyikan 24 kata kunci emosi saat pengujian | Ketergantungan model pada kata kunci pengumpulan data dan kualitas label | Gabby |

## Temuan Awal & Kendala

- Tiap kelas didominasi kata emosinya sendiri (kesal, senang, ngeri, jijik, kecewa, heran), yang sama dengan kata kunci saat pengumpulan data.
- Preprocessing memadatkan teks: variasi kata yang sama digabung (`ga`/`gak`/`nggak` → `tidak`).
- Label tidak konsisten: ada tweet bernada marah yang berlabel *joy*.
- Bahasa campur (Melayu, Inggris, Sunda) tidak tertangani kamus slang dan stemmer.

## Progres

- [x] EDA
- [x] Preprocessing
- [x] Representasi fitur dan pemodelan (TF-IDF + NB/LR/LinearSVC, fastText dari korpus, BiLSTM, IndoBERT, IndoBERTweet)
- [x] Lima skenario uji coba dan evaluasi (S1–S5, temuan per skenario di [`results/findings/`](results/findings/))
- [x] Analisis error model terbaik ([`results/findings/EA.md`](results/findings/EA.md))
- [x] Ringkasan hasil gabungan ([`results/summary.md`](results/summary.md))
- [ ] Slide dan laporan akhir

## Referensi

- Nugroho (2026). *EmoTweetID: A dataset of Indonesian tweets for emotion classification and word embedding construction*. Mendeley Data. https://data.mendeley.com/datasets/jzgnjsff9f/5

---

## Deployment (branch `deployment`)

Model yang dipakai di deployment: **TF-IDF (unigram, min_df=1, sublinear) + LinearSVC(C=0,1)**, dilatih ulang pada 2.200 tweet berlabel manusia.

Kenapa bukan IndoBERT: Macro F1 IndoBERT 0,856842 +/- 0,021068 vs LinearSVC 0,851145 +/- 0,016786 (selisih 0,005697 < std). Uji berpasangan pada 2.200 prediksi OOF yang sama: delta +0,005709, bootstrap 95% CI [-0,005394, +0,016757], McNemar p = 0,372, IndoBERT unggul hanya di 2 dari 5 fold. **Setara**, tetapi LinearSVC 70-80x lebih murah (0,1 s vs 366-399 s untuk 5 fold), tanpa GPU, dan artefaknya 0,31 MB.

Catatan: angka 0,847425 +/- 0,016871 di `results/best_classical.json` adalah estimasi nested-CV (tuning di dalam fold latih). Angka 0,851145 adalah konfigurasi tetap yang dipakai artefak. Keduanya sah untuk pertanyaan berbeda - jangan dicampur dalam satu tabel.

### Isi

```
models/emotion_linear_svc.joblib   pipeline utuh: preprocessing -> TF-IDF -> LinearSVC
models/model_metadata.json         versi, metrik, provenance, batasan, hash artefak
models/label_mapping.json          anger->marah, disgust->jijik, fear->takut, joy->senang, sadness->sedih, surprise->heran
src/preprocess.py                  preprocessing bersama (Sastrawi)
src/model.py                       TextPreprocessor + build_pipeline()
src/inference.py                   EmotionPredictor (prediksi, confidence, penjelasan kata)
src/api.py                         FastAPI
app/streamlit_app.py               UI demo
tests/                             35 test lolos + 5 skip (preprocess, inference, API, golden)
Dockerfile, requirements-deploy.txt, requirements-app.txt
```

### Jalankan lokal

```bash
pip install -r requirements-deploy.txt
uvicorn src.api:app --host 127.0.0.1 --port 8000        # API
pip install -r requirements-app.txt
streamlit run app/streamlit_app.py                       # UI (set API_URL bila perlu)
pytest -q                                                # 35 passed, 5 skipped
```

Endpoint: `POST /predict`, `POST /predict/batch` (maks 100), `GET /health`, `GET /model-info`, `GET /metrics`.

### Docker

```bash
docker build -t emotweeonal-api:1.0.0 .
docker run -p 8000:8000 -e ALLOWED_ORIGINS=http://localhost:8501 emotweeonal-api:1.0.0
```

`models/` masuk `.gitignore`, jadi `emotion_linear_svc.joblib` harus ada di folder saat build (build lokal atau unduh dari release). Image memakai **python:3.11-slim**, bukan 3.12, karena artefak dibuat di Python 3.11.9 + scikit-learn 1.9.0.

### Kinerja terukur (lokal, 1 worker)

| Metrik | Nilai |
|---|---|
| Cold start (sampai `/health` siap) | 3,5 s |
| HTTP round-trip p50 / p95 | 207 ms / 263 ms |
| Prediksi internal (model) | 1,5 ms |
| Ukuran artefak | 0,31 MB |

Overhead ~200 ms berasal dari HTTP client + uvicorn di Windows, bukan dari model.

### Verifikasi yang sudah dilakukan

- `preprocess_text(tweet)` mereproduksi `text_clean` notebook: **2200/2200**
- Pipeline produksi di-fit ulang pada fold 0: **0/440** prediksi berbeda dari `results/preds/S4-clean.csv`
- 35 test lolos + 5 skip (UI butuh API hidup di localhost:8000), termasuk regresi 20 kasus beku di `tests/golden.json`
- Confidence dikalibrasi dari prediksi OOF: ambang 0,25 menandai 24,7% data dengan akurasi 0,7201 vs 0,8902

### Batasan yang wajib ditampilkan

> Prediksi ini berasal dari model klasifikasi teks untuk tujuan analisis akademik. Hasil tidak merepresentasikan keadaan psikologis seseorang secara pasti.

- Menghapus 24 keyword pengumpulan data dari teks uji: Macro F1 **0,8511 -> 0,2799** (-67%).
- Tweet yang hanya memuat keyword kelas lain: akurasi **0,197**.
- Negasi kompleks gagal: "tidak senang sama sekali" -> **joy** (confidence 0,56).
- Di luar domain: "wow ga nyangka" -> **anger**, ditandai `low_confidence`.
- Belum divalidasi pada data tweet baru dan pergeseran temporal (roadmap S5).
- Log request hanya menyimpan hash, panjang teks, emosi, dan confidence - bukan teks mentah.

### Reproduksibilitas artefak

```bash
python -m src.train --check
```

Melatih ulang pipeline dari dataset bersih di dalam proses baru, lalu membandingkan sha256 dengan metadata. Hasil yang tercatat: **IDENTIK** (`6eddd990f5fbd37d...`), dan gerbang F1 fold 0 = 0,851773. Artinya artefak bisa dibangun ulang kapan pun tanpa bergantung pada notebook.

### Monitoring (Fase 7)

```bash
python scripts/monitor.py logs/requests.jsonl
```

Yang dicatat per request: timestamp, hash teks (16 char), panjang teks, emosi, confidence, latensi, status error. **Teks mentah tidak pernah disimpan.**

Contoh keluaran nyata (44 request, termasuk 4 error yang disengaja):

```
request=44 sukses=40 error=4 (9.09%) {'invalid_input': 1, 'validation_error': 3}
latensi ms: p50=1.18 p95=9.6 max=12.96
confidence: rata2=0.4416 p50=0.53 low=25.0%
anger 15 37.50% prior 21.14% drift +16.36   <- PERINGATAN drift > 15 poin
```

Ambang peringatan drift 15 poin terhadap prior kelas data latih (anger 21,1% · joy 19,0% · fear 17,6% · disgust 15,9% · sadness 13,5% · surprise 12,8%). `GET /metrics` menyediakan ringkasan in-memory (jumlah request, error, p50/p95 latensi, distribusi emosi).

### Deploy

| Target | Berkas | Catatan |
|---|---|---|
| Lokal 2 layanan | `docker-compose.yml` | API :8000 + Streamlit :8501, volume `./logs` untuk monitoring |
| Hugging Face Docker Space | `deploy/Dockerfile.hf` + `deploy/hf_space_README.md` | Space Docker **wajib** port 7860, bukan 8000 |
| Render / Railway | `render.yaml` | `healthCheckPath: /health`, `ALLOWED_ORIGINS` diisi manual (jangan `*`) |

Sebelum publik: set `ALLOWED_ORIGINS` ke domain UI yang sebenarnya, aktifkan HTTPS (otomatis di ketiga platform), dan pastikan `models/emotion_linear_svc.joblib` tersedia di konteks build (tidak ada di git).

### Backend kedua: IndoBERT (toggle)

API sudah mendukung dua backend lewat field `model`:

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"text":"gue kesel sama dosen","model":"linear_svc"}'
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"text":"gue kesel sama dosen","model":"indobert"}'
```

Tanpa checkpoint, permintaan `indobert` dijawab **503 `model_unavailable`** (bukan 500), dan
`/model-info` menampilkan `available_models`.

Checkpoint tidak tersimpan dari S3/S5, jadi harus dilatih ulang (CPU lokal: 40 menit/4 epoch -
tidak praktis). Jalankan `notebooks/train_indobert_colab.py` di Colab GPU (±3 menit), unduh
`indobert_checkpoint.zip` (±500 MB), ekstrak ke `models/indobert/`, lalu restart API.

Konsekuensi bila backend ini diaktifkan: image Docker naik ke ±1,8 GB (torch + transformers),
cold start ±20 detik, inferensi 87 ms/teks (vs 1,5 ms). Angka pembanding tetap dari S3/S5
(0,8554 / 0,8568) dan kesimpulannya tetap **setara** dengan TF-IDF + LinearSVC.
