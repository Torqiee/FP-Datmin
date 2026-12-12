---
title: Emotweeonal Emotion API
emoji: 🙂
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

API klasifikasi emosi tweet Indonesia (TF-IDF + LinearSVC, Macro F1 0,851 5-fold).

Endpoint: `POST /predict`, `POST /predict/batch`, `GET /health`, `GET /model-info`, `GET /metrics`.

Prediksi ini berasal dari model klasifikasi teks untuk tujuan analisis akademik. Hasil tidak
merepresentasikan keadaan psikologis seseorang secara pasti. Model bergantung pada kata kunci
dataset dan belum divalidasi pada data tweet baru.
