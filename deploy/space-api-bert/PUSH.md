# Push backend IndoBERT ke Hugging Face Docker Space

## 1. Buat Space
huggingface.co -> New Space -> SDK **Docker** -> template **Blank**.
Nama saran: `emotweeonal-api-bert`. RAM free tier CPU = 16 GB, cukup untuk checkpoint 498 MB.

## 2. Clone repo Space lalu salin berkas (Git Bash)

```bash
cd /c/Users/airal
git clone https://huggingface.co/spaces/<user>/emotweeonal-api-bert hf-api-bert
cd hf-api-bert

P=/c/Users/airal/OneDrive/Desktop/FP-Datmin
cp -r "$P/src" .
cp "$P/deploy/space-api-bert/Dockerfile" .
cp "$P/deploy/space-api-bert/README.md" .
cp "$P/deploy/space-api-bert/requirements-deploy.txt" .
cp "$P/requirements-bert.txt" .

mkdir -p models
cp "$P/models/emotion_linear_svc.joblib" "$P/models/model_metadata.json" "$P/models/label_mapping.json" models/
cp -r "$P/models/indobert" models/
```

JANGAN menyalin `.gitignore` proyek - nanti `models/` ikut terabaikan.

## 3. Push (checkpoint 498 MB lewat LFS)

```bash
git lfs install
git lfs track "*.safetensors"
git add .gitattributes .
git status --short          # pastikan models/indobert/model.safetensors masuk
git commit -m "deploy: backend IndoBERT (checkpoint demo)"
git push
```

Alternatif tanpa git LFS:

```bash
pip install -U huggingface_hub
huggingface-cli upload <user>/emotweeonal-api-bert . . --repo-type space
```

## 4. Verifikasi

```bash
curl https://<user>-emotweeonal-api-bert.hf.space/health
# -> {"status":"ok","model_loaded":true,...,"indobert_tersedia":true}

curl -X POST "https://<user>-emotweeonal-api-bert.hf.space/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"gue kesel sama dosen","model":"indobert","top_k_words":0}'
```

Kalau `indobert_tersedia` masih `false`: `models/indobert/config.json` tidak ada di container
(cek LFS / path COPY). Kalau build gagal di `pip install`: lihat apakah `torch==2.15.0+cpu`
tersedia di index CPU; kalau tidak, turunkan versi dan catat di findings S5.

## 5. Isi secret di Streamlit Cloud

Dashboard Streamlit Cloud -> app `emotweeonal-deployment` -> Settings -> Secrets:

```toml
BERT_API_URL = "https://<user>-emotweeonal-api-bert.hf.space"
```

Lalu redeploy. Sidebar UI akan menampilkan "IndoBERT siap (checkpoint demo)".
Cold start Space bisa 1-2 menit setelah idle; request pertama IndoBERT 20-40 dtk di CPU.
