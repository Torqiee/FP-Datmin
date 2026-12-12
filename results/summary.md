# Ringkasan Hasil · Emotweeonal (Kelompok 8)

> Gabungan hasil S1–S5 dan EA (fase 3, Elyne). Detail tiap skenario ada di `results/findings/S1.md` … `S5.md` dan `EA.md`.
>
> **Sumber angka:** `results/results.csv` (S1, S2), `results/results_s3.csv`, `results/results_s4.csv`, `results/results_s5.csv`, dan prediksi out-of-fold di `results/preds/`. Semua angka rata-rata dan simpangan baku di file ini sudah dicocokkan dengan file hasil tersebut.
>
> **Protokol bersama (roadmap §5):** 2.200 tweet setelah deduplikasi, label manusia, Stratified 5-Fold resmi (`results/folds.csv`, seed 42), Macro F1 dilaporkan sebagai rata-rata ± simpangan baku 5 fold. Jika selisih dua model lebih kecil dari simpangan baku, keduanya ditulis **setara**.
>
> **Reproduksibilitas:** notebook S0, S1, S2, S4, S5, dan EA dijalankan ulang dari nol dengan versi di `requirements.txt` (Python 3.12). Fold, file `Dataset/processed/`, `best_classical.json`, dan semua prediksi out-of-fold keluar **identik**; yang berbeda hanya waktu training. Model deep learning S3 tidak dilatih ulang (butuh GPU dan tidak sepenuhnya deterministik di MPS).

## Jawaban singkat per skenario

| Skenario | PIC | Pertanyaan | Jawaban singkat |
|---|---|---|---|
| **S1** Validasi | Toriq | Seberapa labil satu split 80/20 seperti paper? | **Sangat labil.** 10 seed memberi rentang Macro F1 **0,0593** (0,8022–0,8616), 4,24× selisih empat model teratas paper (0,0140). Rata-rata 5-fold stabil: rentang antar 3 pengulangan hanya **0,0041**. |
| **S2** Model klasik | Aira | Model klasik mana yang terbaik setelah tuning adil (nested CV)? | **LinearSVC dan LogisticRegression setara** (0,8474 ± 0,0169 vs 0,8478 ± 0,0145); MultinomialNB jauh di bawah (0,7214). **M_best = TF-IDF unigram + LinearSVC(C=0,1)**, dipilih karena ±6× lebih cepat. Tuning hanya +0,0038 di atas M_ref (setara). |
| **S3** Representasi | Elyne | Apakah embedding atau transformer lebih baik dari TF-IDF? | **Tidak secara nyata.** IndoBERT tertinggi (**0,8554 ± 0,0144**) tetapi **setara** dengan TF-IDF + LinearSVC (+0,0080 < std), dengan waktu ±70× dan butuh GPU. BiLSTM + fastText ala paper justru **lebih rendah** (0,8017) dan paling overfit. |
| **S4** Duplikat | Arfy | Apakah duplikat dan label bertentangan menggelembungkan skor? | **Tidak.** Data mentah 0,8444 ± 0,0183 vs bersih 0,8511 ± 0,0168 (setara). Tweet bocor berlabel sama 23/23 benar, tetapi berlabel bertentangan hanya 3/15 benar, sehingga efek bersihnya negatif. Deduplikasi lebih tepat disebut perbaikan kualitas label. |
| **S5-a** Label | Gabby | Bisakah label leksikon menggantikan label manusia? | **Belum.** Latih dengan leksikon, uji dengan manusia: **0,7640 ± 0,0093**, turun **0,087** dari label manusia, di 5/5 fold. Leksikon condong ke joy (kecocokan dengan label manusia hanya 67,4%). |
| **S5-b** Keyword | Gabby | Seberapa bergantung model pada 24 keyword pengumpulan data? | **Sangat bergantung.** Menghapus keyword dari teks uji menjatuhkan Macro F1 **0,8511 → 0,2799** (−67%). Pada tweet yang hanya memuat keyword kelas lain, akurasi hanya **0,197**. IndoBERT juga turun 67,8% (0,8568 → 0,2760), setara dengan M_best, jadi model kontekstual tidak lebih tahan. |
| **EA** Analisis error | Elyne | Di mana dan mengapa model terbaik masih salah? | **Sebagian besar di data, bukan model.** 79,9% error IndoBERT juga salah di TF-IDF + LinearSVC, 72,5% memuat keyword milik kelas yang ditebak, dan 15 dari 30 sampel error berlabel ambigu atau memuat lebih dari satu emosi. |

## Kesimpulan besar

1. **Cara evaluasi menentukan kesimpulan.** Variasi akibat satu split (0,0593) lebih dari empat kali selisih antar model teratas paper (0,0140), jadi peringkat model dari satu split tidak bisa dipercaya. Semua kesimpulan proyek ini memakai 5-fold dan aturan "setara".
2. **Model klasik yang di-tuning setara dengan transformer.** Semua model dari M_ref (0,8436) sampai IndoBERT (0,8554) setara: selisih terbesarnya 0,0118, masih di bawah simpangan baku. Urutan paper (deep learning di atas model klasik) tidak muncul ketika model klasik di-tuning dan dievaluasi dengan 5-fold. BiLSTM + fastText ala paper justru lebih rendah.
3. **Model terutama menghafal kata kunci pengumpulan data.** Tanpa 24 keyword, Macro F1 jatuh 67% di M_best dan 68% di IndoBERT. Pada tweet yang keyword-nya milik kelas lain, model klasik hanya benar 19,7%, dan IndoBERT pun hanya 23,0%. Kesalahan terjadi saat keyword dinegasi (*tak puas*, *ga murka*), milik orang lain (*dia gugup*), atau dipakai bercanda dan menyindir (*puas?*).
4. **Kualitas label lebih menentukan daripada pilihan model.** Label leksikon menurunkan skor 0,087, lebih dari tujuh kali selisih antara model terbaik (IndoBERT) dan M_ref (0,0118). Duplikat berlabel bertentangan hampir selalu salah (S4), dan separuh sampel error model terbaik berlabel ambigu atau memuat lebih dari satu emosi (EA).
5. **Duplikat tidak menggelembungkan skor di data ini** (hanya 1,78% tweet uji yang bocor), tetapi deduplikasi tetap perlu karena membuang label yang saling bertentangan.

## Tabel utama: semua model pada setup yang sama

Label manusia (latih dan uji), data bersih 2.200 tweet, kondisi normal, 5 fold resmi. Diurutkan menurut Macro F1. "Setara" dibandingkan dengan model teratas.

| experiment_id | Skenario | Representasi dan model | Macro F1 (mean ± std) | Accuracy | Weighted F1 | Waktu/fold | vs terbaik |
|---|---|---|---|---|---|---|---|
| `S3-indobert` | S3 | IndoBERT (`indobert-base-p1`), fine-tuning | **0,8554 ± 0,0144** | 0,8527 | 0,8513 | 73,2 s (GPU) | terbaik |
| `S4-clean` = `S5-hh` | S4, S5 | M_best, parameter tetap | 0,8511 ± 0,0168 | 0,8482 | 0,8471 | <0,1 s | setara |
| `S2-LR` | S2 | TF-IDF + LogisticRegression, nested CV | 0,8478 ± 0,0145 | 0,8446 | 0,8432 | 6,21 s | setara |
| `S2-SVM` (= `S3-tfidf`) | S2, S3 | TF-IDF + LinearSVC, nested CV | 0,8474 ± 0,0169 | 0,8446 | 0,8429 | 1,04 s | setara |
| `S3-indobertweet` | S3 | IndoBERTweet, fine-tuning | 0,8443 ± 0,0148 | 0,8418 | 0,8403 | 69,2 s (GPU) | setara |
| `S1-cv5` | S1 | M_ref: TF-IDF 1–2 gram + LinearSVC(C=1) | 0,8436 ± 0,0156 | 0,8409 | 0,8398 | <0,1 s | setara |
| `S3-bilstm` | S3 | BiLSTM + fastText beku (arsitektur paper) | 0,8017 ± 0,0130 | 0,7986 | 0,7983 | 18,5 s | lebih rendah |
| `S2-NB` | S2 | TF-IDF + MultinomialNB, nested CV | 0,7214 ± 0,0270 | 0,7236 | 0,7238 | 1,10 s | lebih rendah |
| `S3-ftavg` | S3 | rata-rata fastText + LogisticRegression | 0,6827 ± 0,0191 | 0,6791 | 0,6794 | 0,8 s | lebih rendah |

Waktu S2 termasuk grid search. Waktu `S4-clean`, `S5-hh`, dan `S1-cv5` adalah satu kali fit tanpa grid search. Perangkat berbeda per anggota, jadi waktu hanya menunjukkan orde besarnya.

## Hasil per skenario

### S1 · Single split vs stratified 5-fold (Toriq)

Model tetap M_ref, supaya yang berubah hanya cara membagi data.

| experiment_id | Metode | Macro F1 (mean ± std) | Min–maks (rentang) |
|---|---|---|---|
| `S1-single` | Stratified 80/20, 10 seed (0–9) | 0,8466 ± 0,0205 | 0,8022–0,8616 (**0,0593**) |
| `S1-cv5` | Stratified 5-fold resmi | 0,8436 ± 0,0156 | 0,8168–0,8537 (0,0368) |
| `S1-rcv` | 5-fold diulang 3×, rata-rata tiap pengulangan | 0,8457 ± 0,0020 | 0,8436–0,8477 (**0,0041**) |

Grafik: `S1_stabilitas.png`.

### S2 · Model ML klasik, nested CV (Aira)

| experiment_id | Macro F1 (mean ± std) | Waktu/fold | `class_weight='balanced'` terpilih |
|---|---|---|---|
| `S2-LR` | 0,8478 ± 0,0145 | 6,21 s | 5/5 fold |
| `S2-SVM` | 0,8474 ± 0,0169 | 1,04 s | 4/5 fold |
| `S2-NB` | 0,7214 ± 0,0270 | 1,10 s | – |

**M_best** (`results/best_classical.json`): `TfidfVectorizer(ngram_range=(1,1), min_df=1, sublinear_tf=True)` + `LinearSVC(C=0.1, class_weight=None, random_state=42)`, dipilih dengan GridSearchCV di 2.200 data memakai fold resmi. Dipakai S3 (`S3-tfidf`), S4, dan S5. Grafik: `S2_perbandingan_model.png`, `S2_confusion_svm.png`.

### S3 · Representasi fitur (Elyne)

| experiment_id | Macro F1 (mean ± std) | vs `S3-tfidf` | Macro F1 latih | Celah latih–uji |
|---|---|---|---|---|
| `S3-tfidf` (= `S2-SVM`) | 0,8474 ± 0,0169 | acuan | 0,9167 | 0,0692 |
| `S3-ftavg` | 0,6827 ± 0,0191 | −0,1647 (0/5 fold lebih tinggi) | 0,9261 | **0,2434** |
| `S3-bilstm` | 0,8017 ± 0,0130 | −0,0457 (0/5) | 0,9257 | **0,1240** |
| `S3-indobert` | **0,8554 ± 0,0144** | +0,0080, setara (4/5) | 0,9159 | 0,0605 |
| `S3-indobertweet` | 0,8443 ± 0,0148 | −0,0031, setara (2/5) | 0,8917 | 0,0474 |

fastText dilatih dari 3.086.019 tweet korpus (kosakata 147.634 kata, 5 epoch) setelah membuang tweet yang sama dengan data berlabel. Transformer tidak lebih overfit dari TF-IDF; yang overfit adalah BiLSTM dan rata-rata fastText. Grafik: `S3_perbandingan.png`, `S3_kurva.png`.

### S4 · Duplikat dan kebocoran (Arfy)

| experiment_id | Data | Macro F1 (mean ± std) |
|---|---|---|
| `S4-raw` | 2.243 baris mentah, `folds_raw.csv` | 0,8444 ± 0,0183 |
| `S4-raw-noleak` | prediksi `S4-raw` tanpa 40 tweet uji yang bocor | 0,8467 ± 0,0196 |
| `S4-clean` | 2.200 baris bersih | 0,8511 ± 0,0168 |

| Tweet uji pada data mentah | Jumlah | Accuracy |
|---|---|---|
| Tidak bocor | 2.203 | 0,8438 |
| Bocor, label sama | 23 | 1,0000 |
| Bocor, label bertentangan | 15 | 0,2000 |
| Bocor, campuran | 2 | 1,0000 |

Grafik: `S4_kebocoran.png`.

### S5 · Kualitas label dan ablasi keyword (Gabby)

**S5-a · label** (M_best, parameter tetap):

| experiment_id | Latih | Uji | Macro F1 (mean ± std) |
|---|---|---|---|
| `S5-hh` | manusia | manusia | **0,8511 ± 0,0168** |
| `S5-lh` | leksikon | manusia | **0,7640 ± 0,0093** |
| `S5-ll` | leksikon | leksikon | 0,7341 ± 0,0262 |
| `S5-hl` | manusia | leksikon | 0,6892 ± 0,0210 |
| *label leksikon dipakai langsung* | – | manusia | 0,6758 ± 0,0217 |

**S5-b · ablasi 24 keyword** (Tabel 4 paper, dicocokkan pada bentuk stem):

| experiment_id | Teks latih | Teks uji | Macro F1 (mean ± std) | Penurunan |
|---|---|---|---|---|
| `S5-hh` | normal | normal | 0,8511 ± 0,0168 | – |
| `S5-mask-test` | normal | keyword dihapus | **0,2799 ± 0,0115** | −67,1% (5/5 fold) |
| `S5-mask-both` | keyword dihapus | keyword dihapus | 0,3336 ± 0,0170 | −60,8% (5/5 fold) |

**S5-b dengan IndoBERT** (setting sama dengan `S3-indobert`, dilatih ulang di Colab T4; kolom terakhir membandingkan dengan M_best pada kondisi teks yang sama):

| experiment_id | Teks latih | Teks uji | Macro F1 (mean ± std) | Penurunan | vs M_best |
|---|---|---|---|---|---|
| `S5-indobert` | normal | normal | 0,8568 ± 0,0211 | – | setara (+0,0057) |
| `S5-indobert-mask-test` | normal | keyword dihapus | **0,2760 ± 0,0324** | −67,8% (5/5 fold) | setara (−0,0040) |
| `S5-indobert-mask-both` | keyword dihapus | keyword dihapus | 0,3659 ± 0,0224 | −57,3% (5/5 fold) | lebih tinggi (+0,0323, 4/5 fold) |

Grafik: `S5_ablasi_indobert.png`.

**S5-subset · akurasi per subset keyword** (prediksi out-of-fold; kolom IndoBERT dari EA):

| Subset | Jumlah tweet | M_best (`S5-hh`) | `S2-SVM` | IndoBERT (`S3-indobert`, EA) |
|---|---|---|---|---|
| Hanya keyword kelas sendiri | 1.599 (72,7%) | 0,969 | 0,975 | 0,971 |
| Keyword kelas sendiri dan kelas lain | 145 (6,6%) | 0,628 | 0,621 | 0,628 |
| Hanya keyword kelas lain | 244 (11,1%) | **0,197** | 0,131 | 0,230 |
| Tanpa keyword | 212 (9,6%) | 0,835 | 0,835 | 0,830 |

Untuk subset dipakai **accuracy**, bukan Macro F1. Baris `S5-subset` di `results_s5.csv` memang mencatat Macro F1 per subset, tetapi angkanya tertarik turun oleh kelas yang hampir kosong (misalnya `tanpa_keyword` hanya punya 2 tweet fear dan 1 tweet surprise), jadi jangan dipakai di tabel perbandingan. Grafik: `S5_label_macro_f1.png`, `S5_crosstab_label.png`, `S5_label_perkelas.png`, `S5_ablasi_keyword.png`, `S5_subset_keyword.png`.

### EA · Analisis error model terbaik (Elyne)

Model terbaik `S3-indobert` salah pada 324 dari 2.200 tweet (14,7%).

- **Kelas tersulit:** anger (F1 0,7711). Tiga pasangan yang paling sering tertukar semuanya melibatkan anger: anger↔sadness 79, anger↔joy 48, anger↔disgust 37 (50,6% dari seluruh error).
- **Error yang sama antar model:** 79,9% error IndoBERT juga salah di `S2-SVM`; 164 tweet salah di kelima model S3.
- **Keyword:** 72,5% error IndoBERT memuat keyword milik kelas yang ditebak.
- **Panjang:** tweet >20 token adalah 32% data tetapi 45,4% error; tweet ≤5 token justru paling mudah (akurasi 0,916).
- **30 sampel error** (satu tweet bisa masuk beberapa kategori): memuat keyword kelas lain 21, lebih dari satu emosi 8, label ambigu atau keliru 7, bahasa campur 6, candaan atau sarkasme 5, terlalu pendek 1, lainnya 1.

Grafik: `EA_confusion.png`, `EA_kategori.png`. Sampel beranotasi: `results/EA_sampel_error.csv`.

## Posisi terhadap paper (sebagai acuan, bukan perbandingan langsung)

Paper memakai 2.243 tweet (masih ada duplikat), satu split 80/20, dan weighted F1. Kami memakai 2.200 tweet, 5-fold, dan Macro F1 sebagai metrik utama. Karena setupnya berbeda, angka di bawah **tidak** boleh dibaca sebagai "lebih baik dari paper".

| Model | Weighted F1 paper | Weighted F1 kami |
|---|---|---|
| BiLSTM + fastText | 0,8285 (terbaik di paper) | 0,7983 (`S3-bilstm`) |
| SVC RBF / LinearSVC + TF-IDF | 0,7651 (tanpa tuning, top-1.000 fitur) | 0,8429 (`S2-SVM`, di-tuning, kosakata penuh) |
| IndoBERT | tidak diuji | 0,8513 (`S3-indobert`) |
| Model berlabel leksikon | 0,61–0,69 | 0,7286 (`S5-ll`) |

Temuan yang **bisa** disebut: urutan model di paper (deep learning di atas model klasik) tidak muncul pada protokol kami, dan variasi satu split cukup besar sehingga urutan model teratas paper bisa terbalik hanya karena pembagian data (S1).

## Keterbatasan gabungan

- **Satu dataset kecil** (2.200 tweet, 6 kelas) yang dikumpulkan dengan keyword emosi. Kesimpulan tentang ketergantungan pada keyword (S5-b, EA) khas untuk data seperti ini.
- **Tuning tidak seimbang:** model klasik di-tuning dengan nested CV, sedangkan IndoBERT, IndoBERTweet, dan BiLSTM memakai setting tetap dari roadmap.
- **Deep learning tidak sepenuhnya deterministik** di GPU Apple (MPS), dan dijalankan di MacBook M4 Pro, bukan Colab. Waktu training diukur di perangkat berbeda.
- **S5-b IndoBERT memakai setting tetap dari S3b** dan satu kali pelatihan per kondisi (Colab T4). Fine-tuning di GPU tidak sepenuhnya deterministik, jadi `S5-indobert` (0,8568) sedikit berbeda dari `S3-indobert` (0,8554).
- **Daftar ablasi hanya 24 keyword resmi.** Kata emosi lain (*tersinggung*, *syukur*, *malu*) tidak ikut dihapus, jadi ketergantungan pada kata emosi secara umum kemungkinan lebih besar.
- **Anotasi kategori EA** dilakukan oleh satu orang pada 30 sampel.

## Grafik dan file untuk slide

| Bagian slide | Grafik | Pesan utama |
|---|---|---|
| Validasi data (S1) | `S1_stabilitas.png` | satu split labil, 5-fold stabil |
| Model klasik (S2) | `S2_perbandingan_model.png`, `S2_confusion_svm.png` | LR dan SVM setara; NB jauh di bawah |
| Representasi (S3) | `S3_perbandingan.png`, `S3_kurva.png` | IndoBERT setara TF-IDF dengan biaya ±70×; BiLSTM overfit |
| Kualitas data (S4) | `S4_kebocoran.png` | duplikat tidak menggelembungkan skor |
| Kualitas label (S5-a) | `S5_label_macro_f1.png`, `S5_crosstab_label.png` | label leksikon −0,087, condong ke joy |
| Ablasi keyword (S5-b) | `S5_ablasi_keyword.png`, `S5_subset_keyword.png`, `S5_ablasi_indobert.png` | −67% tanpa keyword; 0,197 pada keyword kelas lain; IndoBERT juga turun 68% tanpa keyword |
| Analisis error (EA) | `EA_confusion.png`, `EA_kategori.png` | anger pusat kebingungan; separuh error adalah masalah label |

Semua grafik ada di `results/figures/`.

## Status pekerjaan

| Pekerjaan (roadmap §8) | Status |
|---|---|
| S0 fondasi data, fold, `src/` | selesai |
| S1 validasi | selesai |
| S2 model klasik + `best_classical.json` | selesai |
| S3 fastText dari korpus, BiLSTM, IndoBERT, IndoBERTweet | selesai |
| S4 dengan M_best | selesai |
| S5-a dan S5-b dengan M_best | selesai, termasuk S5-b versi IndoBERT |
| EA analisis error | selesai |
| `results/summary.md` | selesai (file ini) |
| Update README (Progres) | belum |
| Slide dan laporan akhir | belum |
