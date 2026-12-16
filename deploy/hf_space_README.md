---
title: Emotweeonal Emotion API
emoji: 🙂
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

API klasifikasi emosi tweet Indonesia. Dua backend: TF-IDF + LinearSVC (Macro F1 0,851 5-fold)
dan IndoBERT (toggle, checkpoint demo 2 epoch - val internal 0,852, tidak sebanding dengan 5-fold).
Untuk backend IndoBERT pakai `deploy/Dockerfile.hf.bert` (image ~1,8 GB, butuh models/indobert/).

Endpoint: `POST /predict`, `POST /predict/batch`, `GET /health`, `GET /model-info`, `GET /metrics`.

Prediksi ini berasal dari model klasifikasi teks untuk tujuan analisis akademik. Hasil tidak
merepresentasikan keadaan psikologis seseorang secara pasti. Model bergantung pada kata kunci
dataset dan belum divalidasi pada data tweet baru.
