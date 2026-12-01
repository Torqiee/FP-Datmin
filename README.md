# Emotweeonal: Analysis of EmoTweet Classification by Different Construction

# Final Project Data Mining — Klasifikasi Emosi Tweet Berbahasa Indonesia

Final project mata kuliah **Data Mining**. Proyek ini membangun model klasifikasi emosi untuk tweet berbahasa Indonesia menggunakan dataset **EmoTweetID**.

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

1. Melakukan **Exploratory Data Analysis (EDA)** untuk memahami karakteristik tweet dan distribusi emosinya.
2. Menyusun **pipeline preprocessing** teks yang sesuai untuk tweet berbahasa Indonesia.
3. Membangun dan membandingkan **model klasifikasi emosi** multi-kelas.
4. Mengevaluasi performa model dan menganalisis kesalahan klasifikasinya.

## Dataset

**EmoTweetID** — Nugroho (2026), *EmoTweetID: A dataset of Indonesian tweets for emotion classification and word embedding construction*.
Sumber: [Mendeley Data](https://data.mendeley.com/datasets/jzgnjsff9f/5)

Lokasi: `Dataset/Indonesian-Emotion-Tweet-Dataset/`

| File | Jumlah baris | Kolom | Keterangan |
|------|-------------:|-------|------------|
| `EmoTweetID-Human.csv` | 2.243 | `tweet`, `label` | Tweet berlabel hasil anotasi manusia (**dipakai secara default**) |
| `EmoTweetID-Lexicon.csv` | 2.243 | `tweet`, `label` | Tweet yang sama, berlabel hasil anotasi berbasis leksikon |
| `EmoTweetID-Human-Lexicon-TranslatedEN.csv` | 2.243 | `tweet_en` | Terjemahan bahasa Inggris dari tweet berlabel |
| `EmoTweetID-Corpus.csv` | 3.126.987 | `tweet` | Korpus tweet tanpa label (untuk membangun *word embedding*) |
| `EmoTweetID-Corpus-TranslatedEN.csv` | 3.126.987 | `tweet` | Terjemahan bahasa Inggris dari korpus |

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

## Metodologi

### A. Exploratory Data Analysis
1. Memuat dataset dan memeriksa tipe data, *missing value*, serta duplikasi
2. Distribusi kelas emosi dan *imbalance ratio*
3. Karakteristik teks: panjang karakter/kata, keberadaan URL, mention, hashtag, dan emoji
4. Kata dominan, baik secara keseluruhan maupun per kelas emosi
5. Sampel tweet per kelas untuk pemeriksaan kualitatif (noise, slang, label ambigu)

### B. Preprocessing
- *Case folding*, penghapusan URL dan mention, serta normalisasi hashtag
- Normalisasi slang/singkatan
- Penghapusan stopword bahasa Indonesia
- Stemming (misalnya Sastrawi)
- Tokenisasi

### C. Representasi Fitur
- TF-IDF (unigram/bigram)
- *Word embedding* (misalnya Word2Vec/FastText) yang dilatih pada `EmoTweetID-Corpus.csv`

### D. Pemodelan
- Baseline: Multinomial Naive Bayes, Logistic Regression, Linear SVM
- Opsional: model berbasis embedding atau *transformer* (misalnya IndoBERT)

### E. Evaluasi
- *Stratified train/test split* atau *k-fold cross-validation*
- Metrik: Accuracy, Precision, Recall, **Macro F1-score**
- *Confusion matrix* dan analisis kesalahan
- Perbandingan hasil antara label manusia dan label leksikon

## Referensi

- Nugroho (2026). *EmoTweetID: A dataset of Indonesian tweets for emotion classification and word embedding construction*. Mendeley Data. https://data.mendeley.com/datasets/jzgnjsff9f/5
