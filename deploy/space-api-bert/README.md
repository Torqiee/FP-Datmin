---
title: Emotweeonal IndoBERT API
emoji: 🙂
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

Backend IndoBERT (checkpoint demo) untuk demo Emotweeonal. Model utama TF-IDF + LinearSVC
jalan in-process di aplikasi Streamlit; container ini hanya melayani `model="indobert"`.

Checkpoint = model demo (2 epoch, max_len 64, val internal 0,8517 pada 220 tweet) - BUKAN model
yang menghasilkan Macro F1 5-fold di laporan (S3 0,8554 / S5 0,8568).

Endpoint: `POST /predict`, `GET /health`, `GET /model-info`, `GET /metrics`.

Prediksi ini berasal dari model klasifikasi teks untuk tujuan analisis akademik. Hasil tidak
merepresentasikan keadaan psikologis seseorang secara pasti.
