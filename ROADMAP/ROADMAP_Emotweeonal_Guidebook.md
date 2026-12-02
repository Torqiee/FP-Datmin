# Emotweeonal: Roadmap & Guidebook Bersama (untuk Agen dan Tim)

> **Proyek:** Emotweeonal: Analysis of EmoTweet Classification by Different Construction
> **Kelompok 8, Final Project Data Mining** · Versi 1.0 · 2 Desember 2026
> **Sumber acuan:** dokumen ini, `README.md`, `notebook.ipynb` (bagian A EDA dan B Preprocessing), `Paper.pdf`, dan deck proposal `FP DM SEM 3_Emotweeonal_Group 8`.
> Jika ada yang bertentangan: dokumen ini menang untuk **keputusan eksperimen**, README menang untuk **deskripsi proyek**.

---

## 0. Cara memakai dokumen ini (wajib dibaca agen)

1. Baca dokumen ini sampai habis sebelum menulis kode.
2. Kerjakan hanya skenario yang ditugaskan kepadamu (§7), tetapi **patuhi Protokol Bersama (§5) tanpa kecuali**. Protokol inilah yang membuat hasil lima skenario bisa dibandingkan.
3. **Jangan mengubah** fungsi preprocessing, daftar ID data, atau file fold bersama. Jika menemukan bug, tulis di bagian "Catatan untuk tim" pada file findings-mu (§6) dan beri tahu pemiliknya (Toriq).
4. Semua angka yang dilaporkan harus keluar dari kode yang benar-benar dijalankan. Jangan mengisi angka dari perkiraan atau dari paper.
5. Simpan output di path dan format yang ditentukan (§6) supaya semua hasil bisa digabung otomatis.
6. Narasi notebook, findings, dan caption grafik ditulis dalam **Bahasa Indonesia**. Nama variabel dan fungsi boleh bahasa Inggris.
7. Jika ada keputusan yang tidak tercakup di sini, pilih opsi yang paling sederhana dan tidak membocorkan data uji, lalu catat keputusan itu di findings.

---

## 1. Ringkasan proyek

| Aspek | Isi |
|---|---|
| Tugas | Klasifikasi multi-kelas **6 emosi Ekman** (anger, disgust, fear, joy, sadness, surprise) pada tweet berbahasa Indonesia |
| Dataset | **EmoTweetID** (Nugroho dkk., 2026, *Data in Brief* 68, 113119) |
| Data utama | `EmoTweetID-Human.csv` (label manusia), setelah deduplikasi **2.200 tweet** |
| Posisi riset | Kami **tidak** membuat dataset atau arsitektur baru. Kontribusi kami: (1) preprocessing tweet Indonesia yang dirinci dan menjaga makna emosi, (2) protokol evaluasi yang lebih ketat dari paper, (3) lima skenario uji yang menguji kelemahan paper |
| Status per 2 Des 2026 | EDA selesai, preprocessing selesai (commit `1067986e`, Toriq). Representasi fitur, pemodelan, dan 5 skenario **belum** dikerjakan |

**Satu kalimat inovasi (pakai ini di slide):**
> Kami memakai dataset dan pipeline dasar yang sama dengan paper EmoTweetID, lalu memperbaiki cara mengevaluasinya: data dibersihkan dari duplikat, preprocessing dirinci, model klasik di-tuning, evaluasi memakai stratified 5-fold dengan Macro F1, serta diuji apakah model benar-benar memahami emosi atau hanya menghafal kata kunci pengumpulan data.

---

## 2. Tim dan PIC

| Panggilan | Nama lengkap | NRP | Tanggung jawab |
|---|---|---|---|
| **Elyne** | Maria Putu Evelyne Corena Puryatma | 5054251011 | S3 Representasi fitur, pelatihan fastText dari korpus, analisis error akhir, koordinasi dan penggabungan hasil |
| **Aira** | Rafa Rizki Aira Swala | 5054251017 | S2 Perbandingan model ML klasik, penentu `best_classical.json` |
| **Arfy** | Dinnetza Araafya Yudetti | 5054251018 | S4 Kualitas data (duplikat dan kebocoran) |
| **Toriq** | A. Toriq Azhar | 5054251047 | S0 Fondasi data bersama (pemilik preprocessing dan fold), S1 Validasi |
| **Gabby** | Kadek Nathania Gavrila Astika | 5054251050 | S5 Ketahanan: kualitas label dan ablasi kata kunci |

---

## 3. Paper acuan (ringkas)

**Nugroho, K.S., Bachtiar, F.A., Mahmudy, W.F., Henry, M.M., Isnan, M., Pangestu, G., Pardamean, B. (2026).** EmoTweetID: A dataset of Indonesian tweets for emotion classification and word embedding construction. *Data in Brief*, 68, 113119. https://doi.org/10.1016/j.dib.2026.113119 · Data: https://doi.org/10.17632/jzgnjsff9f.5

### 3.1 Apa yang dilakukan paper
- **Data:** scraping X (Twitter) dengan `snscrape`, `lang='id'`. Tahap 1 (2020) memakai 6 keyword emosi dasar, tahap 2 (Januari 2021) memakai 18 keyword turunan. Hasil: korpus 3.126.987 tweet tanpa label dan 2.243 tweet berlabel.
- **Label:** manusia (3 mahasiswa psikologi, majority voting, Fleiss' Kappa 0,7323) dan leksikon (NRC EmoLex Indonesia).
- **Embedding:** Word2Vec dan fastText 300 dimensi, skip-gram, window 5, 10 epoch, dilatih dari korpus.
- **Baseline:** Decision Tree dan SVC RBF (TF-IDF uni+bigram, 39.389 fitur, seleksi chi-square top 1.000); BiLSTM dan BiGRU (embedding 300, 128 unit, dense 64 ReLU, dropout 0,5, Adam 2e-3, batch 16, maksimal 20 epoch, early stopping patience 5).
- **Evaluasi:** satu kali split stratified 80/20, metrik accuracy dan weighted F1.

### 3.2 Hasil paper (label manusia)

| Model | Representasi | Accuracy | Weighted F1 |
|---|---|---|---|
| BiLSTM | fastText | 0,8291 | **0,8285** |
| BiGRU | Word2Vec | 0,8202 | 0,8195 |
| BiLSTM | Word2Vec | 0,8172 | 0,8147 |
| BiGRU | fastText | 0,8158 | 0,8145 |
| BiGRU | Urutan token | 0,7979 | 0,7966 |
| BiLSTM | Urutan token | 0,7875 | 0,7835 |
| Decision Tree | TF-IDF | 0,7840 | 0,7838 |
| SVC RBF | TF-IDF | 0,7639 | 0,7651 |

Pada label leksikon, semua model turun ke weighted F1 0,61 sampai 0,69.

> **Catatan perbandingan:** angka paper berasal dari 2.243 tweet (masih ada duplikat), satu split, dan weighted F1. Angka kita berasal dari 2.200 tweet, 5-fold, dan Macro F1. **Jangan menyebut model kita "lebih baik dari paper" hanya dari selisih angka**; tulis "sebagai acuan" dan sebutkan perbedaan setup-nya.

### 3.3 Kelemahan paper dan jawaban kami (inti inovasi)

| # | Kelemahan paper | Jawaban kami | Di mana |
|---|---|---|---|
| 1 | Satu kali split 80/20, tanpa cross-validation | Stratified 5-fold resmi + uji seberapa labil hasil satu split | Protokol §5, **S1** |
| 2 | Hanya accuracy dan weighted F1 | **Macro F1** sebagai metrik utama, metrik per kelas, confusion matrix | Protokol §5, **EA** |
| 3 | Baseline klasik lemah dan tidak di-tuning; tanpa IndoBERT | NB, LR, Linear SVM dengan nested grid search; IndoBERT | **S2**, **S3** |
| 4 | Pembanding tanpa embedding hanya memakai 100 kata | Kosakata penuh, perbandingan representasi yang adil | **S3** |
| 5 | Duplikat dan label bertentangan masih ada di file berlabel | Deduplikasi (2.243 → 2.200) dan ukur efek kebocorannya | Preprocessing, **S4** |
| 6 | Data dikumpulkan dengan keyword emosi, model bisa hanya menghafal kata | Ablasi: sembunyikan 24 keyword, evaluasi per subset | **S5-b** |
| 7 | Label leksikon kasar, hanya dibandingkan sekilas | Latih silang: latih dengan label leksikon, uji dengan label manusia | **S5-a** |
| 8 | Ketidakseimbangan kelas tidak ditangani | `class_weight` masuk grid, Macro F1 sebagai metrik | **S2** |
| 9 | Preprocessing data berlabel tidak dirinci dan tidak selaras dengan korpus | Pipeline 5 tahap, dua versi teks, negasi dijaga, koreksi salah stem; korpus diproses dengan fungsi yang sama | Preprocessing, **S3** |
| 10 | Tidak jelas data validasi untuk early stopping | Validasi diambil dari fold latih, fold uji tidak pernah disentuh | Protokol §5 |

---

## 4. Data

### 4.1 File dan perannya

| File | Baris | Kolom | Peran di proyek |
|---|---:|---|---|
| `EmoTweetID-Human.csv` | 2.243 | `tweet`, `label` | **Data utama** untuk training dan evaluasi (setelah dedup jadi 2.200) |
| `EmoTweetID-Lexicon.csv` | 2.243 | `tweet`, `label` | Pembanding kualitas label (S5-a). Tweet **identik dan urutannya sama** dengan Human |
| `EmoTweetID-Corpus.csv` | 3.126.987 | `tweet` | **Hanya** untuk melatih fastText (S3). Tidak dipakai untuk training atau evaluasi klasifikasi karena tanpa label |
| `EmoTweetID-Human-Lexicon-TranslatedEN.csv` | 2.243 | `tweet_en` | Tidak dipakai |
| `EmoTweetID-Corpus-TranslatedEN.csv` | 3.126.987 | `tweet` | Tidak dipakai |

### 4.2 Fakta data yang sudah diverifikasi (pakai sebagai acuan sanity check)

| Fakta | Nilai |
|---|---|
| Baris Human mentah | 2.243 (29 baris duplikat teks persis) |
| Tweet berulang dengan label bertentangan | 14 tweet unik, 29 baris, **semua dibuang** |
| Duplikat dengan label sama yang dibuang | 14 baris |
| **Baris setelah dedup** | **2.200** (kunci dedup: `tweet.strip().lower()`) |
| Distribusi label manusia (2.200) | anger 465, joy 418, fear 387, disgust 350, sadness 298, surprise 282 (rasio terbesar/terkecil 1,65) |
| Distribusi label leksikon pada 2.200 ID yang sama | joy 532, anger 414, fear 353, sadness 311, disgust 296, surprise 294 |
| Kecocokan label manusia vs leksikon (2.200) | **67,4%** |
| Token per tweet mentah → setelah preprocessing | rata-rata 17,24 → 11,61; tidak ada tweet yang kosong |
| Ukuran kosakata | 8.362 (setelah cleaning) → 8.228 (slang) → 6.453 (setelah stopword dan stemming) |
| Tweet yang memuat minimal satu dari 24 keyword | ±90% (hitungan kasar substring) |
| Tweet yang memuat keyword kelasnya sendiri | ±79% |
| Tweet yang memuat keyword **kelas lain** | ±17% |
| Tweet tanpa keyword sama sekali | ±10% (sekitar 210 tweet) |
| Baris korpus yang teksnya persis sama dengan tweet berlabel | **72 baris** (wajib dibuang sebelum melatih fastText) |

URL, mention, hashtag, dan emoji sudah dihapus atau dikonversi oleh penulis dataset (0% di EDA). Teks masih memuat slang, singkatan, serta campuran bahasa Melayu, Inggris, dan Sunda.

### 4.3 Keputusan data yang dikunci

| Kode | Keputusan |
|---|---|
| **D1** | Data utama = label manusia, **2.200 ID** hasil dedup di notebook bagian B. `id` = indeks baris asli CSV (0 sampai 2242). |
| **D2** | Label leksikon dipakai pada **2.200 ID yang sama** (diambil berdasarkan `id`). **Jangan** menjalankan ulang dedup dengan `LABEL_SOURCE='lexicon'`, karena akan menghasilkan himpunan tweet yang berbeda dan perbandingan jadi tidak adil. |
| **D3** | Dua versi teks dari fungsi yang sama: `text_light` untuk embedding, BiLSTM, IndoBERT; `text_clean` untuk TF-IDF dan model klasik (§5.2). |
| **D4** | Korpus hanya untuk fastText, diproses dengan `preprocess_text(remove_stop=False, stem=False)`, lalu 72 baris yang sama dengan tweet berlabel dan baris kosong dibuang. |
| **D5** | Tidak ada pseudo-labeling korpus dan tidak ada penggabungan label manusia dengan leksikon di pipeline utama. |
| **D6** | Data mentah 2.243 baris hanya dipakai di S4 sebagai pembanding. |

### 4.4 Lokasi file (ada masalah path yang harus diselesaikan dulu)

- Notebook dan README memakai `Dataset/Indonesian-Emotion-Tweet-Dataset/` (pakai tanda hubung).
- Di laptop Elyne, folder bernama `Dataset/Indonesian Emotion Tweet Dataset/` (pakai spasi), sehingga notebook gagal memuat data.
- **Keputusan:** standar nama folder = `Dataset/Indonesian-Emotion-Tweet-Dataset/`. Setiap anggota mengganti nama folder lokalnya.
- Folder `Dataset/` masuk `.gitignore`. File hasil preprocessing (`Dataset/processed/`) **tidak ikut git**, dan saat ini belum ada di laptop Elyne. Setiap anggota menjalankan ulang notebook bagian B (hasilnya deterministik) atau mengambil file dari folder Google Drive kelompok.

---

## 5. Protokol eksperimen bersama (WAJIB untuk semua skenario)

### 5.1 Alur besar

```
Human.csv (2.243) ──dedup──► 2.200 tweet ──preprocess──► text_light / text_clean
                                                   │
Lexicon.csv ──ambil 2.200 ID yang sama──────────────┤
                                                   ▼
                                     folds.csv (stratified 5-fold, seed 42)
                                                   │
          ┌────────────────────────┬───────────────┴───────────┬──────────────────────┐
          ▼                        ▼                           ▼                      ▼
   TF-IDF (text_clean)     fastText avg (text_light)   BiLSTM+fastText (light)   IndoBERT (light)
   NB / LR / Linear SVM          LR (opsional)                                     
          └────────────────────────┴───────────────┬───────────┴──────────────────────┘
                                                   ▼
              Metrik per fold → results.csv · prediksi out-of-fold → preds/
                                                   ▼
          Confusion matrix · analisis error · S1–S5 · slide dan laporan

Corpus.csv (3,1 jt) ──preprocess light──► buang 72 overlap + kosong ──► fastText 300d ──► (BiLSTM, avg)
```

### 5.2 Preprocessing (sudah ada, jangan diubah)

Fungsi ada di notebook bagian B: `clean_text`, `tokenize`, `normalize_slang` + `SLANG_DICT`, `remove_stopwords` + `STOPWORDS` (170 kata, negasi dan penguat dipertahankan), `stem_tokens` + `STEM_EXCEPTIONS`, dan `preprocess_text(text, remove_stop=True, stem=True)`.

| Kolom | Cara membuat | Dipakai untuk |
|---|---|---|
| `text_light` | `preprocess_text(t, remove_stop=False, stem=False)` | fastText, BiLSTM, IndoBERT |
| `text_clean` | `preprocess_text(t)` | TF-IDF + NB/LR/SVM |

Urutan langkahnya: deduplikasi → cleaning dan case folding (hapus URL dan mention, `#` dibuang, `hati2`→`hati hati`, huruf berulang dipadatkan, tawa → `haha`, hapus angka dan tanda baca) → tokenisasi → normalisasi slang → hapus stopword → stemming Sastrawi dengan koreksi (`menangis`→`tangis`).

Preprocessing berbasis aturan dan tidak "belajar" dari label, jadi aman dijalankan sekali pada seluruh data sebelum split. Yang **harus** di-fit di dalam fold latih adalah semua hal yang belajar dari data: TF-IDF, tokenizer kosakata BiLSTM, hyperparameter, dan bobot model.

### 5.3 Fold resmi

- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` pada 2.200 tweet, distratifikasi dengan label manusia.
- Disimpan sekali di `results/folds.csv` (`id`, `fold`) dan **dipakai semua skenario**, termasuk eksperimen label leksikon.
- S4 memakai `results/folds_raw.csv` (cara sama, pada 2.243 baris mentah).

### 5.4 Aturan anti-kebocoran

1. Fold uji **tidak pernah** dipakai untuk tuning, early stopping, memilih epoch, fit TF-IDF, atau membangun kosakata.
2. Tuning model klasik: `GridSearchCV` dengan `StratifiedKFold(3, shuffle=True, random_state=42)` **di dalam** fold latih (nested CV).
3. Deep learning: ambil 10% fold latih (stratified, seed 42) sebagai validasi untuk early stopping dan memilih checkpoint.
4. Korpus untuk fastText sudah dibersihkan dari 72 tweet yang juga ada di set berlabel.

### 5.5 Metrik

- **Metrik utama: Macro F1**, dilaporkan sebagai **rata-rata ± simpangan baku dari 5 fold**.
- Wajib dicatat juga: accuracy, macro precision, macro recall, weighted F1 (untuk acuan paper), dan waktu training.
- Prediksi out-of-fold disimpan untuk membuat confusion matrix gabungan 5 fold dan F1 per kelas.
- Aturan interpretasi: jika selisih dua model **lebih kecil dari simpangan baku**, tulis "setara" atau "tidak terbedakan", bukan "lebih baik".

### 5.6 Model referensi dan model terbaik

- **M_ref** (dipakai sebelum S2 selesai): `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=1)` + `LinearSVC(C=1.0, random_state=42)` pada `text_clean`.
- **M_best**: konfigurasi terbaik dari S2, ditulis Aira ke `results/best_classical.json`. Setelah file ini ada, S4 dan S5 dijalankan ulang dengan M_best (hanya beberapa menit).

### 5.7 Seed dan lingkungan

- Semua seed = **42** (numpy, sklearn, TensorFlow/PyTorch, transformers), kecuali S1 yang sengaja memakai seed 0 sampai 9.
- Paket: pandas, numpy, scikit-learn, Sastrawi, matplotlib, seaborn, gensim (fastText), TensorFlow/Keras atau PyTorch (BiLSTM), transformers + torch (IndoBERT). Catat versi yang dipakai di `requirements.txt`.
- IndoBERT dan BiLSTM dijalankan di **Google Colab dengan GPU**. Model klasik cukup di laptop.

### 5.8 Batas kewajaran (sanity check)

| Gejala | Kemungkinan penyebab |
|---|---|
| Macro F1 model klasik > 0,95 | Ada kebocoran: TF-IDF di-fit pada seluruh data, fold uji ikut tuning, atau ID tertukar |
| Macro F1 < 0,50 | Label tidak sejajar dengan teks (salah join `id`), atau kolom teks salah |
| Jumlah baris bukan 2.200 (atau 2.243 di S4) | Salah file atau dedup diulang dengan cara lain |
| Kosakata BiLSTM sekitar 100 kata | Mengikuti `num_words=100` paper; harus kosakata penuh |

Sebagai gambaran, weighted F1 baseline TF-IDF di paper ada di kisaran 0,76 sampai 0,78.

---

## 6. Struktur repo dan format output

### 6.1 Struktur yang disarankan

```
FP-Datmin/
├── README.md
├── Paper.pdf
├── notebook.ipynb                 # A. EDA + B. Preprocessing (sudah ada, milik Toriq)
├── src/
│   ├── preprocess.py              # fungsi bagian B dipindahkan apa adanya (S0)
│   └── evaluate.py                # fungsi metrik + penulis results.csv (S0)
├── notebooks/
│   ├── S0_folds.ipynb             # Toriq
│   ├── S1_validasi.ipynb          # Toriq
│   ├── S2_model_ml.ipynb          # Aira
│   ├── S3a_fasttext_corpus.ipynb  # Elyne
│   ├── S3b_representasi.ipynb     # Elyne (Colab)
│   ├── S4_duplikat.ipynb          # Arfy
│   ├── S5_ablasi.ipynb            # Gabby
│   └── EA_analisis_error.ipynb    # Elyne
├── results/                       # kecil, boleh masuk git
│   ├── folds.csv · folds_raw.csv
│   ├── results.csv                # satu baris per (eksperimen, fold)
│   ├── best_classical.json
│   ├── preds/<experiment_id>.csv
│   ├── figures/
│   └── findings/S1.md … S5.md, EA.md
├── Dataset/                       # gitignored
│   ├── Indonesian-Emotion-Tweet-Dataset/
│   └── processed/
└── models/                        # gitignored (fastText, checkpoint)
```

Tambahkan `models/` ke `.gitignore`.

### 6.2 `results/results.csv` (satu baris per eksperimen per fold)

| Kolom | Contoh | Keterangan |
|---|---|---|
| `scenario` | `S2` | S1 sampai S5 |
| `experiment_id` | `S2-LR` | unik, dipakai juga untuk nama file prediksi |
| `model` | `LogisticRegression` | |
| `representation` | `tfidf_1-2` / `fasttext_avg` / `bilstm_fasttext` / `indobert` | |
| `text_version` | `text_clean` / `text_light` | |
| `label_train` | `human` / `lexicon` | |
| `label_test` | `human` / `lexicon` | |
| `data_version` | `clean_2200` / `raw_2243` | |
| `condition` | `none` / `mask_test` / `mask_train_test` / `single_split_seed3` | penanda variasi skenario |
| `fold` | `0`…`4` | atau `-1` untuk single split |
| `accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, `f1_weighted` | | |
| `train_time_s` | | waktu fit (termasuk grid search jika ada) |
| `n_train`, `n_test` | | |
| `params` | JSON string | hyperparameter terpilih di fold itu |
| `owner`, `notes` | | |

### 6.3 File lain

- `results/preds/<experiment_id>.csv`: `id`, `fold`, `y_true`, `y_pred` (opsional: probabilitas per kelas).
- `results/best_classical.json`: `{"model": ..., "tfidf_params": {...}, "clf_params": {...}, "f1_macro_mean": ..., "f1_macro_std": ...}`.
- `results/findings/Sx.md`: jawaban satu kalimat untuk pertanyaan skenario, 3 sampai 5 temuan beserta angkanya, keterbatasan, dan "Catatan untuk tim".
- `results/figures/`: PNG dengan nama `Sx_<isi>.png`, label sumbu dan judul dalam Bahasa Indonesia.

---

## 7. Detail skenario

### S0 · Fondasi data bersama (Toriq) · BLOKER untuk semua

**Tujuan:** semua anggota memakai data, teks, dan fold yang identik.

1. Seragamkan path data ke `Dataset/Indonesian-Emotion-Tweet-Dataset/` (§4.4).
2. Pindahkan fungsi preprocessing bagian B ke `src/preprocess.py` **tanpa mengubah perilaku**. Tambahkan pengecekan: hasil `preprocess_text` harus sama persis dengan kolom `text_clean` pada CSV yang sudah ada.
3. Buat file di `Dataset/processed/`:
   - `EmoTweetID-Human-preprocessed.csv`: 2.200 baris, `id, tweet, text_light, text_clean, label` (sudah ada di laptop Toriq).
   - `EmoTweetID-Human-raw-preprocessed.csv`: 2.243 baris, kolom sama, tanpa dedup (untuk S4).
   - `EmoTweetID-Lexicon-aligned.csv`: 2.200 baris, `id, label_lexicon`, diambil dari `Lexicon.csv` berdasarkan `id`.
4. Buat `results/folds.csv` dan `results/folds_raw.csv` (§5.3, snippet di §11).
5. Buat `src/evaluate.py` berisi fungsi `score()` dan `log_result()` (§11).
6. Unggah folder `Dataset/processed/` ke Google Drive kelompok dan commit `src/` serta `results/folds*.csv`.

**Selesai jika:** semua anggota bisa memuat 2.200 baris dengan `id` yang sama dan distribusi label sesuai §4.2.

### S1 · Validasi data: single split vs stratified 5-fold (Toriq)

**Pertanyaan:** Seberapa labil skor jika hanya memakai satu split 80/20 seperti paper, dan apakah 5-fold memberi skor yang stabil?

**Model:** M_ref (tetap, supaya yang berubah hanya cara membagi data).

| ID | Kondisi |
|---|---|
| `S1-single` | Stratified 80/20 dengan 10 seed berbeda (0 sampai 9), `condition=single_split_seedN`, `fold=-1` |
| `S1-cv5` | Fold resmi 5-fold (seed 42) |
| `S1-rcv` (opsional) | Repeated stratified 5-fold, 3 kali ulang |

**Output:** tabel rata-rata, simpangan baku, minimum, maksimum Macro F1 untuk tiap cara; grafik strip/box plot `S1_stabilitas.png`.

**Analisis yang harus dijawab:**
- Berapa rentang Macro F1 antar 10 split tunggal? Bandingkan dengan selisih empat model teratas paper (weighted F1 0,8145 sampai 0,8285, selisih 0,014).
- Apakah satu split cukup untuk memeringkat model? Kesimpulan ini menjadi alasan semua skenario lain memakai 5-fold.

### S2 · Perbandingan model ML klasik (Aira)

**Pertanyaan:** Model klasik mana yang Macro F1-nya tertinggi dan paling efisien waktu training-nya setelah di-tuning dengan adil?

**Input:** `text_clean`, label manusia, fold resmi. Nested CV (§5.4).

| Model | Grid |
|---|---|
| TF-IDF (dipakai semua model) | `ngram_range` ∈ {(1,1), (1,2)}, `min_df` ∈ {1, 2}, `sublinear_tf` ∈ {True, False} |
| `MultinomialNB` | `alpha` ∈ {0.1, 0.3, 0.5, 1.0} |
| `LogisticRegression` (`max_iter=2000`) | `C` ∈ {0.1, 1, 10}, `class_weight` ∈ {None, 'balanced'} |
| `LinearSVC` | `C` ∈ {0.01, 0.1, 1, 10}, `class_weight` ∈ {None, 'balanced'} |

**Output:**
- Baris `results.csv` untuk `S2-NB`, `S2-LR`, `S2-SVM` per fold, termasuk `train_time_s` dan `params`.
- Prediksi out-of-fold ketiga model.
- Tabel Macro F1 rata-rata ± std, accuracy, weighted F1, waktu training.
- F1 per kelas dan confusion matrix model terbaik.
- `best_classical.json`: model dengan Macro F1 rata-rata tertinggi; parameter final dipilih dengan `GridSearchCV` pada 2.200 data memakai fold resmi sebagai `cv`.
- Opsional: 15 fitur dengan koefisien terbesar per kelas (LR) untuk memperlihatkan dominasi keyword, sebagai jembatan ke S5.

**Analisis:** model terbaik dan selisihnya dibanding std; apakah `class_weight='balanced'` terpilih; apakah kelas kecil (surprise, sadness) tertinggal; perbandingan waktu training.

### S3 · Representasi fitur: TF-IDF vs embedding vs IndoBERT (Elyne)

**Pertanyaan:** Apakah model berbasis embedding atau transformer memberi peningkatan yang nyata dibanding TF-IDF + model klasik terbaik, atau justru overfitting pada data kecil (2.200 tweet)?

**Bagian 1 · fastText dari korpus (mulai paling awal karena lama):**
1. Muat `Corpus.csv` per potongan (`chunksize`), terapkan `preprocess_text(t, remove_stop=False, stem=False)`.
2. Buang baris kosong dan 72 baris yang sama dengan tweet berlabel (cocokkan `tweet.strip().lower()`).
3. Simpan satu tweet per baris ke `Dataset/processed/corpus_light.txt`.
4. Latih `gensim.models.FastText(vector_size=300, window=5, sg=1, negative=5, min_count=5, epochs=5, bucket=500_000, workers=<jumlah core>, seed=42)`. Paper memakai 10 epoch; 5 epoch dipilih untuk menghemat waktu, catat di findings. `bucket` diperkecil supaya RAM cukup.
5. Simpan ke `models/fasttext_corpus_light.model`. Catat ukuran kosakata, waktu training, dan 10 tetangga terdekat untuk `senang`, `takut`, `kesal` sebagai sanity check.
6. Cadangan jika gagal: unduh `TweetID-fastText.zip` (882 MB) dari Mendeley. Embedding ini dilatih tanpa normalisasi slang kita, jadi akan lebih banyak kata yang tidak cocok; catat jika dipakai.

**Bagian 2 · eksperimen (fold resmi, label manusia):**

| ID | Representasi dan model | Teks | Catatan |
|---|---|---|---|
| `S3-tfidf` | M_best dari S2 | `text_clean` | Pakai ulang hasil S2, tidak perlu dijalankan ulang |
| `S3-ftavg` (opsional) | Rata-rata vektor fastText + LogisticRegression | `text_light` | Memisahkan efek representasi dari efek arsitektur |
| `S3-bilstm` | BiLSTM + fastText | `text_light` | Arsitektur paper: embedding 300 (beku), BiLSTM 64 per arah, Dense 64 ReLU, Dropout 0,5, softmax 6; Adam 2e-3, batch 16, maksimal 20 epoch, EarlyStopping(`val_loss`, patience 5, restore best). Tokenizer di-fit pada fold latih, **kosakata penuh**. `maxlen` = 64 atau persentil 95 panjang token fold latih |
| `S3-indobert` | `indobenchmark/indobert-base-p1` fine-tuning | `text_light` | `max_length=128`, lr 2e-5, batch 16, 4 epoch (maksimal 5), warmup 10%, weight decay 0,01, checkpoint terbaik dipilih dari Macro F1 validasi |
| `S3-indobertweet` (opsional) | `indolem/indobertweet-base-uncased` | `text_light` | Pre-trained khusus tweet Indonesia, setting sama dengan IndoBERT |

**Output:** tabel Macro F1 ± std, weighted F1, waktu training, dan jenis hardware; **Macro F1 latih vs uji per model** untuk melihat overfitting; kurva loss latih/validasi BiLSTM dan IndoBERT (`S3_kurva.png`); prediksi out-of-fold semua model.

**Analisis:** apakah peningkatan DL lebih besar dari std; biaya waktu vs peningkatan; besar celah latih-uji; posisi hasil terhadap BiLSTM+fastText paper (weighted F1 0,8285) dengan catatan perbedaan setup.

### S4 · Kualitas data: duplikat dan kebocoran (Arfy)

**Pertanyaan:** Seberapa besar duplikat dan label bertentangan menggelembungkan skor?

**Model:** M_best (M_ref sebelum S2 selesai). Teks `text_clean`.

| ID | Data | Fold |
|---|---|---|
| `S4-raw` | 2.243 baris mentah | `folds_raw.csv` |
| `S4-clean` | 2.200 baris bersih | `folds.csv` (sama dengan S2) |

**Diagnosis wajib pada `S4-raw`:** untuk setiap fold, hitung tweet uji yang teksnya (`strip().lower()`) juga ada di fold latih. Pisahkan menjadi (a) duplikat berlabel sama dan (b) duplikat berlabel bertentangan. Bandingkan accuracy pada tweet uji yang "bocor" dan yang "tidak bocor".

**Output:** tabel Macro F1 raw vs clean; tabel jumlah tweet bocor per fold; accuracy per subset; findings.

**Analisis dan ekspektasi yang jujur:** hanya 43 baris (±2%) yang terdampak, jadi selisih skor keseluruhan kemungkinan kecil. Temuan utamanya justru mekanismenya: tweet bocor berlabel sama hampir pasti ditebak benar, sedangkan yang berlabel bertentangan pasti salah di salah satu salinan. Ganti interpretasi di slide proposal ("jika skor turun berarti model cuma menghafal") menjadi: **penurunan skor = besar penggelembungan akibat kebocoran**, bukan bukti bahwa seluruh model hanya menghafal.

### S5 · Uji ketahanan: kualitas label dan ablasi keyword (Gabby)

**Pertanyaan:** (a) Seberapa jauh label leksikon bisa menggantikan label manusia? (b) Seberapa besar model bergantung pada 24 keyword yang dipakai saat mengumpulkan data?

**Model:** M_best. Jika S3 sudah selesai, ulangi S5-b dengan model IndoBERT terbaik untuk melihat apakah model kontekstual lebih tahan.

**S5-a · Label (2.200 ID dan fold resmi yang sama):**

| ID | Latih dengan | Uji dengan |
|---|---|---|
| `S5-hh` | manusia | manusia (pakai ulang S2) |
| `S5-ll` | leksikon | leksikon |
| `S5-lh` | leksikon | **manusia** (eksperimen terpenting: apakah label murah bisa dipakai?) |
| `S5-hl` (opsional) | manusia | leksikon |

Tambahkan crosstab label manusia vs leksikon (kecocokan 67,4%) sebagai heatmap `S5_crosstab_label.png`.

**S5-b · Ablasi keyword:**
- Daftar 24 keyword (Tabel 4 paper) dan fungsi masking ada di §11. Keyword dicocokkan pada **bentuk stem**, sehingga `kemarahan`, `ketakutan`, `terkejut` ikut tertangkap. Untuk `text_light`, setiap token di-stem dulu sebelum dicocokkan.

| ID | Latih | Uji |
|---|---|---|
| `S5-mask-test` | teks normal | keyword dihapus |
| `S5-mask-both` | keyword dihapus | keyword dihapus |
| `S5-subset` | pakai prediksi out-of-fold M_best dari S2 | evaluasi per subset: memuat keyword kelasnya sendiri, memuat keyword kelas lain, tanpa keyword |

Catat berapa tweet uji yang menjadi kosong setelah masking (tetap dipakai sebagai string kosong).

**Output:** tabel S5-a dan S5-b, grafik `S5_ablasi_keyword.png` (Macro F1 normal vs mask-test vs mask-both), tabel Macro F1 per subset, findings.

**Analisis:** besar penurunan saat keyword disembunyikan (makin besar, makin bergantung pada keyword); apakah model masih bisa belajar tanpa keyword (`mask-both`); performa pada ±10% tweet tanpa keyword dan ±17% tweet dengan keyword kelas lain. Contoh nyata untuk slide: tweet `wah belom liat muka gue lagi murka hahahaha` berlabel **joy** walaupun memuat keyword anger.

> Teks analisis S5 di deck proposal masih salinan dari S2 ("mencari model dengan Macro F1 tertinggi dan paling efisien"). Ganti dengan: "Mengukur ketergantungan model pada kata kunci pengumpulan data dan dampak kualitas label terhadap performa."

### EA · Analisis error model terbaik (Elyne, setelah S2 dan S3)

1. Pilih model dengan Macro F1 rata-rata tertinggi dari semua skenario.
2. Confusion matrix gabungan 5 fold, dinormalisasi per baris (`EA_confusion.png`).
3. Tiga pasangan emosi yang paling sering tertukar.
4. Ambil 30 tweet salah klasifikasi (acak, seed 42) dan kategorikan: label ambigu atau keliru, lebih dari satu emosi, candaan atau sarkasme, memuat keyword kelas lain, bahasa campur (Melayu, Sunda, Inggris), terlalu pendek.
5. Tabel jumlah per kategori dan 5 contoh representatif untuk slide.

---

## 8. Urutan kerja dan dependensi

| Fase | Pekerjaan | PIC | Bergantung pada | Target tanggal |
|---|---|---|---|---|
| 0 | S0 fondasi data, fold, `src/` | Toriq | tidak ada | *(isi tim)* |
| 1 | S1 validasi | Toriq | S0 | |
| 1 | S2 model ML + `best_classical.json` | Aira | S0 | |
| 1 | S3 bagian 1: preprocessing korpus + fastText | Elyne | S0 (`src/preprocess.py`) | |
| 1 | S4 dengan M_ref | Arfy | S0 | |
| 1 | S5-a dengan M_ref | Gabby | S0 | |
| 2 | S4 dan S5-a diulang dengan M_best | Arfy, Gabby | S2 | |
| 2 | S3 bagian 2: BiLSTM, IndoBERT | Elyne | S2, fastText | |
| 2 | S5-b ablasi keyword | Gabby | S2 (S3 untuk versi IndoBERT) | |
| 3 | EA analisis error | Elyne | S2, S3 | |
| 3 | Gabung hasil → `results/summary.md`, update README (Progres) | Elyne | semua | |
| 3 | Slide dan laporan akhir | semua | semua | |

Fase 1 berjalan paralel. Setiap PIC menulis `results/findings/Sx.md` sebelum fase 3.

---

## 9. Pemetaan output ke slide laporan (11 poin ketentuan)

| No | Slide | Sumber |
|---|---|---|
| 1 | Judul, anggota, NRP, pembagian tugas | §2 |
| 2 | Latar belakang dan domain masalah | README, deck proposal |
| 3 | State of the art | Review paper EmoTweetID (Google Doc) + paper lain IEEE/ScienceDirect ≤ 5 tahun; tabel §3.3 |
| 4 | Dataset dan sumber data | §4.1, §4.2, alasan pemilihan dataset |
| 5 | EDA | Notebook bagian A |
| 6 | Preprocessing | Notebook bagian B, grafik kosakata per tahap |
| 7 | Metodologi dan rancangan model | Diagram §5.1, protokol §5, lima skenario §7 |
| 8 | Implementasi dan hasil sementara | `results.csv` (minimal S1 dan S2), grafik S1 |
| 9 | Evaluasi dan analisis awal | Metrik §5.5, confusion matrix, kendala |
| 10 | Rencana pengembangan | Tabel §8 |
| 11 | Referensi | Paper EmoTweetID, Mendeley, IndoBERT/IndoBERTweet, Sastrawi, paper SOTA lain |

---

## 10. Larangan dan kesalahan umum

- Fit `TfidfVectorizer`, tokenizer, atau scaler pada seluruh 2.200 data sebelum split.
- Memakai fold uji untuk early stopping, memilih epoch, atau grid search.
- Membuat fold baru sendiri alih-alih memakai `results/folds.csv`.
- Menjalankan ulang dedup dengan label leksikon.
- Memakai `num_words=100` seperti paper.
- Melatih atau mengevaluasi klasifikasi dengan korpus, atau membuat pseudo-label untuk pipeline utama.
- Menyebut model "lebih baik" padahal selisihnya lebih kecil dari std.
- Membandingkan angka kita dengan paper tanpa menyebut perbedaan setup.
- Mengubah `SLANG_DICT`, `STOPWORDS`, atau `STEM_EXCEPTIONS` tanpa persetujuan tim. Jika berubah, **semua** skenario harus dijalankan ulang.
- Commit folder `Dataset/`, `models/`, atau file berukuran besar ke git.
- Stemming seluruh korpus 3,1 juta tweet (sangat lambat dan tidak diperlukan).

---

## 11. Lampiran: snippet acuan

### 11.1 Membuat fold resmi (S0)

```python
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

df = pd.read_csv('Dataset/processed/EmoTweetID-Human-preprocessed.csv')   # 2.200 baris, kolom id
assert len(df) == 2200

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
df['fold'] = -1
for k, (_, test_idx) in enumerate(skf.split(df, df['label'])):
    df.loc[df.index[test_idx], 'fold'] = k

Path('results').mkdir(exist_ok=True)
df[['id', 'fold']].to_csv('results/folds.csv', index=False)
# folds_raw.csv: cara sama pada EmoTweetID-Human-raw-preprocessed.csv (2.243 baris)
```

### 11.2 Metrik dan pencatatan hasil (`src/evaluate.py`)

```python
import json, csv
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score

LABELS = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']

def score(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average='macro', zero_division=0)
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': p, 'recall_macro': r, 'f1_macro': f,
        'f1_weighted': f1_score(y_true, y_pred, labels=LABELS, average='weighted', zero_division=0),
    }

COLUMNS = ['scenario', 'experiment_id', 'model', 'representation', 'text_version', 'label_train',
           'label_test', 'data_version', 'condition', 'fold', 'accuracy', 'precision_macro',
           'recall_macro', 'f1_macro', 'f1_weighted', 'train_time_s', 'n_train', 'n_test',
           'params', 'owner', 'notes']

def log_result(row, path='results/results.csv'):
    row = {**row, 'params': json.dumps(row.get('params', {}))}
    path = Path(path); new = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction='ignore')
        if new:
            writer.writeheader()
        writer.writerow(row)
```

### 11.3 Nested CV model klasik (S2)

```python
import time
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold

df = pd.read_csv('Dataset/processed/EmoTweetID-Human-preprocessed.csv').merge(
    pd.read_csv('results/folds.csv'), on='id')

pipe = Pipeline([('tfidf', TfidfVectorizer()), ('clf', LinearSVC(random_state=42))])
grid = {'tfidf__ngram_range': [(1, 1), (1, 2)], 'tfidf__min_df': [1, 2],
        'tfidf__sublinear_tf': [True, False],
        'clf__C': [0.01, 0.1, 1, 10], 'clf__class_weight': [None, 'balanced']}
inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

for k in range(5):
    train, test = df[df.fold != k], df[df.fold == k]
    gs = GridSearchCV(pipe, grid, scoring='f1_macro', cv=inner, n_jobs=-1)
    start = time.time(); gs.fit(train.text_clean, train.label); elapsed = time.time() - start
    pred = gs.predict(test.text_clean)
    # log_result({... , **score(test.label, pred), 'fold': k, 'train_time_s': elapsed,
    #             'params': gs.best_params_}) dan simpan (id, fold, y_true, y_pred) ke preds/
```

### 11.4 Daftar 24 keyword dan masking (S5-b)

```python
from src.preprocess import preprocess_text, stemmer, STEM_EXCEPTIONS

KEYWORDS = {   # Tabel 4 paper: 1 keyword dasar + 3 turunan per emosi
    'anger':    ['marah', 'kesal', 'murka', 'benci'],
    'disgust':  ['jijik', 'muak', 'risih', 'penat'],
    'fear':     ['takut', 'ngeri', 'cemas', 'gugup'],
    'joy':      ['senang', 'bangga', 'bahagia', 'puas'],
    'sadness':  ['sedih', 'kecewa', 'duka', 'sengsara'],
    'surprise': ['terkejut', 'heran', 'terpesona', 'tertipu'],
}
KW_STEM_BY_CLASS = {c: {preprocess_text(w, remove_stop=False, stem=True) for w in ws}
                    for c, ws in KEYWORDS.items()}
KW_STEM = set().union(*KW_STEM_BY_CLASS.values())
print(len(KW_STEM), sorted(KW_STEM))   # verifikasi: 24 stem (mis. terkejut -> kejut)

_stem_cache = {}
def _stem(tok):
    if tok not in _stem_cache:
        _stem_cache[tok] = STEM_EXCEPTIONS.get(tok, stemmer.stem(tok))
    return _stem_cache[tok]

def mask_clean(text):          # untuk text_clean (token sudah berupa stem)
    return ' '.join(t for t in str(text).split() if t not in KW_STEM)

def mask_light(text):          # untuk text_light (token di-stem dulu sebelum dicocokkan)
    return ' '.join(t for t in str(text).split() if _stem(t) not in KW_STEM)

def keyword_classes(text_clean):   # untuk analisis subset
    toks = set(str(text_clean).split())
    return {c for c, stems in KW_STEM_BY_CLASS.items() if toks & stems}
```

### 11.5 Template `results/findings/Sx.md`

```markdown
# Sx · <nama skenario> (<PIC>)
**Jawaban singkat:** <satu kalimat menjawab pertanyaan skenario, dengan angka>
## Hasil
| experiment_id | Macro F1 (mean ± std) | Accuracy | Weighted F1 | Waktu |
## Temuan
- <3–5 poin, masing-masing dengan angka>
## Keterbatasan
## Catatan untuk tim
```

---

## 12. Referensi

- Nugroho, K.S. dkk. (2026). EmoTweetID: A dataset of Indonesian tweets for emotion classification and word embedding construction. *Data in Brief*, 68, 113119. https://doi.org/10.1016/j.dib.2026.113119
- Nugroho, K.S. dkk. (2025). EmoTweetID: Indonesian Emotion Tweet Dataset, v5. Mendeley Data. https://doi.org/10.17632/jzgnjsff9f.5
- Kode penulis paper: https://github.com/ksnugroho/EmoTweetID
- Koto, F., Lau, J.H., Baldwin, T. (2021). IndoBERTweet: A Pretrained Language Model for Indonesian Twitter with Effective Domain-Specific Vocabulary Initialization. EMNLP 2021. https://huggingface.co/indolem/indobertweet-base-uncased
- Wilie, B. dkk. (2020). IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding. (model `indobenchmark/indobert-base-p1`)
- Ekman, P. (1999). Basic emotions. Dalam *Handbook of Cognition and Emotion*, hlm. 45–60. Wiley.
