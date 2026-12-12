# Cara push ke Hugging Face Docker Space

Prasyarat: sudah punya akun HF dan sudah membuat Space baru (SDK = **Docker**, template **Blank**).

```bash
# 1. clone repo Space kosong (ganti <user> dan <nama-space>)
cd /c/Users/airal            # keluar dari folder proyek
git clone https://huggingface.co/spaces/<user>/<nama-space> hf-api
cd hf-api

# 2. salin berkas dari proyek (bundel ini + kode + artefak model)
cp -r /c/Users/airal/OneDrive/Desktop/FP-Datmin/src .
cp -r /c/Users/airal/OneDrive/Desktop/FP-Datmin/deploy/space-api/. .
cp /c/Users/airal/OneDrive/Desktop/FP-Datmin/models/emotion_linear_svc.joblib models/
cp /c/Users/airal/OneDrive/Desktop/FP-Datmin/models/model_metadata.json models/
cp /c/Users/airal/OneDrive/Desktop/FP-Datmin/models/label_mapping.json models/

# 3. push (HF meminta username + token sebagai password)
git add .
git commit -m "deploy: emotion API v1.0.0"
git push
```

Catatan penting:
- `.joblib` **hanya masuk repo Space**, bukan repo proyek (roadmap §10 tetap dipatuhi).
- Jangan menyalin `.gitignore` proyek, nanti artefak model tidak ikut terunggah.
- Setelah build selesai, uji: `curl https://<user>-<nama-space>.hf.space/health`
- Isi variable `ALLOWED_ORIGINS` di Settings Space dengan domain Streamlit-mu, jangan `*`.
