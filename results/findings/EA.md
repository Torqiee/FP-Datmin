# EA · Analisis error model terbaik (Elyne)

> Notebook: `notebooks/EA_analisis_error.ipynb` (tanpa training, ±10 detik; memakai prediksi out-of-fold di `results/preds/`). Sampel beranotasi: `results/EA_sampel_error.csv`.

**Jawaban singkat:** Sebagian besar kesalahan model terbaik (`S3-indobert`, Macro F1 **0,8554 ± 0,0144**) berasal dari data dan cara bahasa dipakai, bukan dari kelemahan model. **79,9%** error-nya juga salah di TF-IDF + LinearSVC, separuhnya salah di kelima model S3, dan **72,5%** memuat keyword milik kelas yang ditebak. Di 30 sampel acak, **15 tweet** berlabel ambigu atau memuat lebih dari satu emosi, sehingga sulit disebut "salah model".

## Hasil

### Langkah 1 · Model terbaik dari semua skenario

Dibandingkan hanya eksperimen yang setupnya setara: label manusia (latih dan uji), data bersih 2.200 tweet, kondisi normal, 5 fold resmi. Gabungan `results.csv`, `results_s3.csv`, `results_s4.csv`, `results_s5.csv`.

| experiment_id | Model | Macro F1 (mean ± std) | Accuracy | Weighted F1 | vs `S3-indobert` |
|---|---|---|---|---|---|
| `S3-indobert` | IndoBERT | **0,8554 ± 0,0144** | 0,8527 | 0,8513 | terbaik |
| `S4-clean` = `S5-hh` | M_best, parameter tetap | 0,8511 ± 0,0168 | 0,8482 | 0,8471 | setara |
| `S2-LR` | LogisticRegression (nested CV) | 0,8478 ± 0,0145 | 0,8446 | 0,8432 | setara |
| `S2-SVM` | M_best, nested CV (= `S3-tfidf`) | 0,8474 ± 0,0169 | 0,8446 | 0,8429 | setara |
| `S3-indobertweet` | IndoBERTweet | 0,8443 ± 0,0148 | 0,8418 | 0,8403 | setara |
| `S1-cv5` | M_ref | 0,8436 ± 0,0156 | 0,8409 | 0,8398 | setara |
| `S3-bilstm` | BiLSTM + fastText | 0,8017 ± 0,0130 | 0,7986 | 0,7983 | lebih rendah |
| `S2-NB` | MultinomialNB | 0,7214 ± 0,0270 | 0,7236 | 0,7238 | lebih rendah |
| `S3-ftavg` | rata-rata fastText + LR | 0,6827 ± 0,0191 | 0,6791 | 0,6794 | lebih rendah |

Pembanding utama di analisis ini adalah `S2-SVM` (M_best versi nested CV, sama dengan `S3-tfidf` di S3).

### Langkah 2 · F1 per kelas dan confusion matrix

Prediksi out-of-fold gabungan 2.200 tweet (hanya untuk membaca pola; skor resmi tetap tabel di atas). IndoBERT salah pada **324 tweet (14,7%)**.

| Kelas | Precision | Recall | F1 IndoBERT | F1 `S2-SVM` | Support |
|---|---|---|---|---|---|
| anger | 0,7977 | 0,7462 | **0,7711** | 0,7566 | 465 |
| sadness | 0,7823 | 0,8322 | 0,8065 | 0,8013 | 298 |
| joy | 0,8542 | 0,7990 | 0,8257 | 0,8114 | 418 |
| surprise | 0,8865 | 0,8865 | 0,8865 | 0,8750 | 282 |
| disgust | 0,8702 | 0,9771 | 0,9206 | 0,9212 | 350 |
| fear | 0,9293 | 0,9173 | 0,9233 | 0,9182 | 387 |

Grafik: `results/figures/EA_confusion.png`.

### Langkah 3 · Pasangan yang paling sering tertukar

| Pasangan | Arah | Total | % dari semua error | Total `S2-SVM` |
|---|---|---|---|---|
| anger ↔ sadness | anger→sadness 47 · sadness→anger 32 | **79** | 24,4 | 81 |
| anger ↔ joy | anger→joy 22 · joy→anger 26 | **48** | 14,8 | 59 |
| anger ↔ disgust | anger→disgust 34 · disgust→anger 3 | **37** | 11,4 | 36 |

### Langkah 4 dan 5 · Kategori 30 sampel error

Sampel diambil acak dari 324 error (`sample(n=30, random_state=42)` setelah diurutkan menurut `id`). Satu tweet boleh masuk beberapa kategori. "Memuat keyword kelas lain" dan "terlalu pendek" dihitung otomatis; kategori lain dinilai manual dengan membaca tweet aslinya. Kategori utama dipilih dengan urutan tetap: label ambigu → lebih dari satu emosi → candaan atau sarkasme → keyword kelas lain → bahasa campur → terlalu pendek → lainnya.

| Kategori | Definisi singkat | Kategori utama | Semua yang berlaku |
|---|---|---|---|
| Label ambigu atau keliru | emosi tidak jelas, atau teks lebih mendukung kelas lain | 7 | 7 |
| Lebih dari satu emosi | penulis mengungkapkan ≥2 emosi, termasuk yang ditebak | 8 | 8 |
| Candaan atau sarkasme | makna harfiah berlawanan dengan maksud | 3 | 5 |
| Memuat keyword kelas lain | memuat keyword milik kelas yang ditebak (otomatis) | 11 | **21 (70%)** |
| Bahasa campur | sebagian besar Melayu, Sunda, atau dialek lain | 0 | 6 |
| Terlalu pendek | ≤5 token `text_light` (otomatis) | 0 | 1 |
| Lainnya | tidak masuk kategori mana pun | 1 | 1 |
| **Jumlah** | | **30** | 49 |

Grafik: `results/figures/EA_kategori.png`.

**Lima contoh untuk slide:**

| Tweet | Label | IndoBERT | `S2-SVM` | Kategori | Alasan |
|---|---|---|---|---|---|
| *DIA KLO GUGUP LUCU BANGET DONGG …* | joy | fear | fear | keyword kelas lain | *gugup* milik orang yang dibicarakan; penulis gemas |
| *Asli gue dr bangun sampe sekarang masih marah kesel kecewa dan jadinya capek …* | anger | sadness | sadness | lebih dari satu emosi | marah, kesal, dan kecewa disebut sekaligus |
| *Terkadang rasa kecewa yang mendalam disebabkan oleh harapan diri yang terlalu tinggi …* | anger | sadness | sadness | label ambigu | renungan tentang kecewa, lebih dekat ke sadness |
| *… Kurang perhatian kamu ya? Nih sudah diperhatiin banyak orang, puas?* | anger | joy | joy | sarkasme | *puas?* adalah sindiran, bukan rasa puas |
| *Yg kaya gini ttp aja masih banyak yg benci. Heran aing* | surprise | anger | **surprise** | keyword kelas lain + bahasa campur | *benci* milik orang lain; penulis heran (*aing*, Sunda) |

## Temuan

1. **Anger adalah kelas tersulit dan pusat kebingungan.** F1 anger 0,7711 (terendah, recall 0,746). Ketiga pasangan teratas melibatkan anger (anger↔sadness 79, anger↔joy 48, anger↔disgust 37), bersama-sama **50,6%** dari seluruh error. Secara keseluruhan 63,6% error melibatkan anger. `S2-SVM` punya urutan yang sama (81, 59, 36), jadi pola ini milik data, bukan milik satu model.
2. **Error sebagian besar sama antar model.** 259 dari 324 error IndoBERT (**79,9%**) juga salah di `S2-SVM`, walaupun representasinya sangat berbeda (TF-IDF unigram vs transformer). **164 tweet** salah di kelima model S3 (TF-IDF, rata-rata fastText, BiLSTM, IndoBERT, IndoBERTweet). Di 30 sampel, `S2-SVM` juga salah pada 25.
3. **IndoBERT tetap mengikuti keyword.** **72,5%** error IndoBERT (235/324) memuat keyword milik kelas yang ditebak; `S2-SVM` 76,6% dan M_best parameter tetap 73,4%. Pada tweet yang hanya memuat keyword kelas lain (244 tweet), akurasi IndoBERT **0,230**: sedikit di atas M_best (0,197) dan `S2-SVM` (0,131), tetapi tetap runtuh. Contoh roadmap *"wah belom liat muka gue lagi murka hahahaha"* ditebak benar (joy) oleh IndoBERT dan salah oleh M_best, tetapi itu pengecualian.
4. **Tiga mekanisme keyword yang menyesatkan** (dari 21 sampel yang memuat keyword kelas tebakan):
   - **negasi:** *tak puas hati*, *belum puas*, *ga murka*, *tidak mau tertipu*;
   - **emosi milik orang lain:** *gugup*, *terkejut*, dan *benci* yang dirasakan orang yang dibicarakan, bukan penulis;
   - **slang yang dinormalisasi menjadi keyword:** *bete* diubah menjadi *kesal* (keyword anger) oleh normalisasi slang.
5. **Tweet panjang lebih sulit, bukan tweet pendek.** Akurasi IndoBERT 0,916 untuk ≤5 token dan turun ke 0,792 untuk >20 token. Tweet >20 token adalah 32% data tetapi menyumbang 45,4% error; 13,1% di antaranya memuat keyword dari dua kelas atau lebih (≤5 token: 2,1%). Di sampel, hanya 1 dari 30 tweet yang terlalu pendek.
6. **Separuh sampel adalah masalah label, bukan model.** Label ambigu (7) dan lebih dari satu emosi (8) = **15 dari 30**. Untuk tweet seperti ini, satu label emosi tidak cukup. Model yang lebih besar tidak akan menyelesaikannya; yang dibutuhkan adalah label multi-emosi atau adjudikasi ulang.

## Keterbatasan

- Kategori makna (label ambigu, lebih dari satu emosi, candaan, bahasa campur) dinilai oleh satu orang tanpa anotator kedua, jadi subjektif. Alasan per tweet ada di `results/EA_sampel_error.csv` supaya bisa diperiksa ulang.
- 30 sampel hanya memberi proporsi kasar: 21/30 (70%) punya interval kepercayaan 95% sekitar 52% sampai 83%. Angka keyword yang lebih tepat adalah hitungan otomatis pada seluruh 324 error (72,5%).
- "Memuat keyword kelas lain" didefinisikan lebih tajam dari roadmap: keyword milik **kelas yang ditebak**. Tweet yang memuat keyword kelas ketiga (bukan label, bukan tebakan) tidak dihitung, misalnya *terpesona* pada tweet 384.
- Batas "terlalu pendek" (≤5 token) dipilih oleh kami; ±17% tweet (383) ada di bawah batas ini.
- IndoBERT dilatih di GPU Apple (MPS) yang tidak sepenuhnya deterministik. Jika S3b dilatih ulang, himpunan error bisa bergeser sedikit; sel anotasi notebook akan berhenti dengan pesan error supaya anotasinya diperbarui.
- Daftar keyword hanya 24 kata Tabel 4 paper. Kata emosi lain seperti *malu* dan *tersinggung* (S5 temuan 6) juga ikut menyesatkan di beberapa sampel (861, 796, 1360), tetapi tidak dihitung sebagai keyword.

## Catatan untuk tim

- **Untuk slide (evaluasi dan analisis):** `EA_confusion.png`, `EA_kategori.png`, dan lima contoh di atas. Kalimat utama: *"Model terbaik (IndoBERT) masih salah di tempat yang sama dengan model klasik: 80% error-nya sama, 72% error memuat keyword kelas lain, dan separuh sampel error adalah tweet berlabel ambigu atau berisi lebih dari satu emosi."*
- **Gabby (S5):** tanpa masking pun IndoBERT hanya sedikit lebih baik di subset `hanya_kelas_lain` (0,230 vs 0,197 M_best). Ini mendukung dugaan bahwa model kontekstual juga bergantung pada keyword, tetapi S5-b versi IndoBERT (dengan masking) tetap belum dijalankan.
- **Toriq (S0):** normalisasi slang *bete* → *kesal* membuat tweet yang tidak memuat keyword anger jadi memuatnya (contoh: tweet 37). Ini bukan bug dan `SLANG_DICT` tidak perlu diubah (roadmap §10), tetapi efeknya perlu disebut saat membahas S5-b.
- **Arfy (S4):** temuan S4 bahwa duplikat berlabel bertentangan hampir selalu salah sejalan dengan kategori "label ambigu" di sini: ambiguitas label sudah terlihat bahkan sebelum deduplikasi.
- Semua angka di file ini keluar dari bagian 11 notebook (`findings-numbers`).
