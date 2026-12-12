# Deploy UI (Streamlit)

`app.py` di folder ini = salinan `app/streamlit_app.py`. Kalau logika UI berubah, salin ulang:
`cp app/streamlit_app.py deploy/streamlit-cloud/app.py`

UI ini **tidak membawa model**. Dia memanggil API lewat HTTP, jadi yang wajib online lebih dulu
adalah API (`deploy/space-api/`). Isi `API_URL` dengan URL API-mu.

## Opsi 1 - Hugging Face Space (SDK: Streamlit), bisa upload lewat browser

1. huggingface.co -> New Space -> SDK **Streamlit** -> Blank.
2. Tab **Files** -> Add file -> Upload files: `app.py` dan `requirements.txt`.
3. Settings -> **Variables and secrets** -> New secret:
   `API_URL = https://<user>-<space-api>.hf.space`
4. Tunggu build, buka Space-nya, uji `gue kesel sama dosen`.

## Opsi 2 - Streamlit Community Cloud (butuh repo GitHub publik)

Streamlit Cloud **tidak menerima upload file**; dia menarik dari repo GitHub publik.

1. Buat repo GitHub baru (publik), misal `emotweeonal-demo`, isi: `app.py` + `requirements.txt`.
2. share.streamlit.io -> Create app -> pilih repo itu, branch `main`, main file path `app.py`.
3. Advanced settings -> Secrets, isi:
   ```toml
   API_URL = "https://<user>-<space-api>.hf.space"
   ```
4. Deploy. URL jadi `https://<nama-app>.streamlit.app`.

Catatan:
- Jangan pakai repo proyek utama: `requirements.txt` di root adalah environment training (berat),
  dan `models/` di-gitignore. Repo terpisah lebih bersih.
- Aplikasi wajib tetap menampilkan disclaimer "bukan sistem diagnosis emosi".
