"""UI demo Emotweeonal. Jalankan: streamlit run app/streamlit_app.py"""
import os

import pandas as pd
import requests
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
DISCLAIMER = ("Prediksi ini berasal dari model klasifikasi teks untuk tujuan analisis akademik. "
              "Hasil tidak merepresentasikan keadaan psikologis seseorang secara pasti.")
CONTOH = ["aku senang banget hari ini", "gue kesel sama dosen", "takut banget lihat itu",
          "ih jijik melihatnya", "sedih ditinggal pergi", "wow ga nyangka", "tidak senang sama sekali"]
COMPARISON = {'catatan': 'Semua angka = Macro F1 dari prediksi out-of-fold 2.200 tweet, StratifiedKFold(5, seed 42) di '
            'results/folds.csv. Selisih < std atau CI memuat nol = setara (roadmap §5.7).',
 'models': [{'nama': 'TF-IDF (unigram) + LinearSVC',
             'f1': 0.851145,
             'std': 0.016786,
             'acc': 0.848182,
             'waktu_5fold_s': 0.1,
             'gpu': False,
             'artefak_mb': 0.31,
             'dipakai': True,
             'sumber': 'S4-clean / S5-hh'},
            {'nama': 'IndoBERT (indobert-base-p1)',
             'f1': 0.856842,
             'std': 0.021068,
             'acc': 0.853636,
             'waktu_5fold_s': 398.6,
             'gpu': True,
             'artefak_mb': 440,
             'dipakai': False,
             'sumber': 'S5-indobert'},
            {'nama': 'IndoBERT (S3, run terpisah)',
             'f1': 0.855415,
             'std': 0.014376,
             'acc': 0.852727,
             'waktu_5fold_s': 366.0,
             'gpu': True,
             'artefak_mb': 440,
             'dipakai': False,
             'sumber': 'S3-indobert'},
            {'nama': 'IndoBERTweet',
             'f1': 0.844301,
             'std': 0.01475,
             'acc': 0.841818,
             'waktu_5fold_s': 346.0,
             'gpu': True,
             'artefak_mb': 440,
             'dipakai': False,
             'sumber': 'S3-indobertweet'},
            {'nama': 'BiLSTM + fastText (ala paper)',
             'f1': 0.801679,
             'std': 0.013012,
             'acc': 0.798636,
             'waktu_5fold_s': 92.6,
             'gpu': True,
             'artefak_mb': 180,
             'dipakai': False,
             'sumber': 'S3-bilstm'}],
 'per_kelas': [{'kelas': 'anger', 'support': 465, 'f1_svm': 0.7707, 'f1_bert': 0.7709},
               {'kelas': 'disgust', 'support': 350, 'f1_svm': 0.922, 'f1_bert': 0.9183},
               {'kelas': 'fear', 'support': 387, 'f1_svm': 0.9201, 'f1_bert': 0.9299},
               {'kelas': 'joy', 'support': 418, 'f1_svm': 0.8123, 'f1_bert': 0.822},
               {'kelas': 'sadness', 'support': 298, 'f1_svm': 0.8034, 'f1_bert': 0.8161},
               {'kelas': 'surprise', 'support': 282, 'f1_svm': 0.8793, 'f1_bert': 0.8851}],
 'uji_berpasangan': {'delta': 0.005709,
                     'ci95': [-0.005394, 0.016757],
                     'mcnemar_p': 0.372332,
                     'verdict': 'setara (selisih < std, CI memuat nol)'},
 'batasan': {'mask_keyword_f1': 0.279949,
             'mask_keyword_turun_pct': -67.1,
             'akurasi_keyword_kelas_lain': 0.197}}



def _api_url():
    """Urutan: st.secrets (Streamlit Cloud) -> env var -> default lokal."""
    try:
        if "API_URL" in st.secrets:
            return st.secrets["API_URL"]
    except Exception:
        pass
    return os.getenv("API_URL", "http://localhost:8000")


API_URL = _api_url()

st.set_page_config(page_title="Emotweeonal - Demo Emosi Tweet", page_icon="🙂")
st.title("Demo Klasifikasi Emosi Tweet")
st.caption("TF-IDF + LinearSVC (Macro F1 0,851, 5-fold) + IndoBERT (checkpoint demo) - 6 emosi Ekman")

with st.sidebar:
    st.subheader("API")
    st.code(API_URL, language=None)
    try:
        info = requests.get(f"{API_URL}/model-info", timeout=5).json()
        st.success(f"model v{info['version']} - {info['n_features']} fitur")
    except Exception:
        st.error("API tidak merespons")
    st.markdown("---")
    st.warning("Model bergantung pada kata kunci dataset. Menghapus keyword menjatuhkan Macro F1 "
               "dari 0,851 ke 0,280.")

tab_demo, tab_banding, tab_tentang = st.tabs(["Coba prediksi", "Perbandingan model", "Tentang & batasan"])

# ---------------- TAB 1: demo ----------------
with tab_demo:
    pilih = st.selectbox("Contoh cepat", ["-"] + CONTOH)
    teks = st.text_area("Tulis tweet (Indonesia)", value="" if pilih == "-" else pilih, height=90,
                        max_chars=1000)

    model_pilihan = st.radio("Model", ["TF-IDF + LinearSVC", "IndoBERT (checkpoint demo)"],
                             horizontal=True,
                             help="IndoBERT = checkpoint demo terpisah (2 epoch, max_len 64, val F1 0,852 "
                                  "pada 220 tweet). Angka 5-fold di tab Perbandingan berasal dari run S3/S5, "
                                  "BUKAN dari checkpoint ini. Hanya aktif kalau checkpoint ada di API.")
    kode_model = "linear_svc" if model_pilihan.startswith("TF") else "indobert"

    if st.button("Prediksi emosi", type="primary"):
        if not teks.strip():
            st.error("Teks tidak boleh kosong.")
        else:
            r = None
            # IndoBERT jalan di CPU: request pertama setelah container idle bisa 20-40 dtk
            # (lazy load + bobot 498 MB). LinearSVC tetap cepat, timeout-nya kecil saja.
            batas_dtk = 120 if kode_model == "indobert" else 30
            try:
                with st.spinner("Menjalankan IndoBERT di CPU - bisa puluhan detik..." if kode_model == "indobert"
                                else "Memprediksi..."):
                    r = requests.post(f"{API_URL}/predict",
                                      json={"text": teks, "top_k_words": 6, "model": kode_model},
                                      timeout=batas_dtk)
            except Exception as e:
                st.error(f"Gagal menghubungi API: {e}")
            if r is not None:
                if r.status_code == 503:
                    st.warning("Backend **IndoBERT** belum aktif di API ini "
                               "(checkpoint tidak ada di container API). Pakai TF-IDF + LinearSVC dulu.")
                elif r.status_code != 200:
                    st.error(r.json().get("error", {}).get("message", f"HTTP {r.status_code}"))
                else:
                    d = r.json()
                    kiri, kanan = st.columns([1, 1])
                    with kiri:
                        st.metric("Emosi", d["emotion_id"].capitalize())
                        st.progress(min(1.0, d["confidence"]), text=f"confidence {d['confidence']:.2f}")
                        st.caption("Skala confidence berbeda antar model (LinearSVC: margin, IndoBERT: softmax logits) "
                                   "- jangan dibandingkan angkanya.")
                        if d["low_confidence"]:
                            st.warning("Confidence rendah - prediksi ini tidak dapat diandalkan.")
                    with kanan:
                        st.caption("Skor tiap kelas (decision score)")
                        st.bar_chart(d["decision_scores"])

                    st.subheader("Kata yang paling memengaruhi")
                    fitur = d["top_features"]
                    if fitur:
                        for f in fitur:
                            arah = "mendorong" if f["bobot"] > 0 else "menahan"
                            st.markdown(f"- `{f['kata']}` - {arah} **{d['emotion_id']}** (bobot {f['bobot']:+.3f})")
                    elif kode_model == "indobert":
                        st.info("IndoBERT (transformer) tidak memberi bobot per kata - keputusan model ini "
                                "tidak bisa diuraikan menjadi kontribusi tiap kata. Pilih TF-IDF + LinearSVC "
                                "kalau butuh penjelasan kata.")
                    else:
                        st.info("Tidak ada token teks ini yang masuk kosakata TF-IDF (semua token OOV atau "
                                "terbuang saat preprocessing) - tidak ada kata yang bisa dijelaskan.")

                    with st.expander("Detail teknis"):
                        st.json({k: d[k] for k in ["text_clean", "margin_top1_top2", "latency_ms",
                                                   "confidence_type", "model_version"]})

# ---------------- TAB 2: perbandingan ----------------
with tab_banding:
    comp = COMPARISON
    if not comp:
        st.warning("Berkas comparison.json tidak ditemukan.")
    else:
        st.subheader("Model klasik vs IndoBERT")
        df = pd.DataFrame([{"Model": m["nama"], "Macro F1": m["f1"], "std": m["std"],
                            "Accuracy": m["acc"], "Latih 5-fold (s)": m["waktu_5fold_s"],
                            "GPU": "ya" if m["gpu"] else "tidak", "Artefak (MB)": m["artefak_mb"],
                            "Status": "DIPAKAI" if m["dipakai"] else "pembanding"} for m in comp["models"]])
        st.dataframe(df, hide_index=True, width="stretch")

        u = comp["uji_berpasangan"]
        st.markdown(f"**Uji berpasangan (2.200 tweet):** delta F1 = {u['delta']:+.6f}, "
                    f"bootstrap 95% CI [{u['ci95'][0]:+.6f}, {u['ci95'][1]:+.6f}], McNemar p = {u['mcnemar_p']:.3f} "
                    f"-> **{u['verdict']}**")
        st.caption(comp["catatan"])
        st.caption("Catatan: checkpoint IndoBERT di tab **Coba prediksi** adalah model demo terpisah "
                   "(2 epoch, max_len 64, val F1 0,852 pada 220 tweet) - bukan model yang menghasilkan "
                   "kolom F1 IndoBERT di tabel ini (run S3/S5, 5-fold).")

        st.subheader("Per kelas")
        st.dataframe(pd.DataFrame(comp["per_kelas"]).rename(columns={
            "kelas": "Kelas", "support": "Jumlah", "f1_svm": "F1 TF-IDF+SVM", "f1_bert": "F1 IndoBERT"}),
            hide_index=True, width="stretch")
        st.caption("Selisih terbesar hanya 0,0126 (sadness); pada disgust model TF-IDF justru lebih tinggi.")

        b = comp["batasan"]
        st.subheader("Batasan yang terukur")
        st.markdown(f"- Menghapus 24 keyword pengumpulan data dari teks uji: Macro F1 "
                    f"**{0.851145:.4f} -> {b['mask_keyword_f1']:.4f}** ({b['mask_keyword_turun_pct']}%)")
        st.markdown(f"- Tweet yang hanya memuat keyword kelas lain: akurasi **{b['akurasi_keyword_kelas_lain']:.3f}**")

# ---------------- TAB 3: tentang ----------------
with tab_tentang:
    st.subheader("Plus-minus tiap metode")
    st.caption("Macro F1 = rata-rata ± std 5 fold resmi (StratifiedKFold, seed 42; 2.200 tweet). "
               "Selisih < std ditulis setara (roadmap §5.7).")
    PM = [
        ("TF-IDF + MultinomialNB (S2)", "0,7214 ± 0,0270",
         "paling sederhana dan cepat, langsung memberi probabilitas kelas",
         "paling rendah (−0,13 dari LinearSVC); asumsi fitur saling independen tidak cocok dengan TF-IDF berbobot"),
        ("TF-IDF + LogisticRegression (S2)", "0,8478 ± 0,0145",
         "setara LinearSVC; koefisien bisa dibaca sebagai bobot tiap kata",
         "~6× lebih lambat (6,2 s vs 1,0 s per fold)"),
        ("TF-IDF + LinearSVC (S2, M_best)", "0,8474 ± 0,0169",
         "F1 klasik tertinggi setelah nested CV; tercepat (1,0 s/fold), tanpa GPU, artefak 0,31 MB; bisa dijelaskan per kata",
         "confidence = softmax dari decision score (bukan probabilitas terkalibrasi); sangat bergantung kata kunci"),
        ("TF-IDF unigram + LinearSVC (S4-clean = S5-hh, dipakai deployment)", "0,8511 ± 0,0168",
         "konfigurasi tetap M_best; bobot tiap kata langsung dari koefisien model",
         "selisih 0,0057 dengan IndoBERT < std → setara; turun ke 0,2799 saat 24 keyword dihapus"),
        ("fastText rata-rata + LogisticRegression (S3)", "0,6827 ± 0,0191",
         "tidak butuh TF-IDF; memanfaatkan subword",
         "terendah; rata-rata vektor membuang urutan kata; celah latih–uji 0,24 (overfit)"),
        ("BiLSTM + fastText (S3, arsitektur paper)", "0,8017 ± 0,0130",
         "menangkap urutan kata seperti paper",
         "tetap −0,046 di bawah TF-IDF; butuh GPU; celah latih–uji 0,124"),
        ("IndoBERT (S3 / S5)", "0,8554 ± 0,0144 / 0,8568 ± 0,0211",
         "tertinggi; memahami konteks (negasi, urutan kata)",
         "~70× lebih lambat (73 s/fold vs 1 s/fold, perlu GPU), artefak ~440 MB; tidak memberi bobot kata; "
         "vs LinearSVC hanya unggul di 2/5 fold (McNemar p = 0,372)"),
        ("IndoBERTweet (S3)", "0,8443 ± 0,0148",
         "dilatih khusus tweet Indonesia",
         "di bawah IndoBERT, tetap mahal; setara TF-IDF + LinearSVC"),
    ]
    for nama, f1, plus, minus in PM:
        st.markdown(f"**{nama}** — Macro F1 {f1}\n\n- **+** {plus}\n- **−** {minus}")
    st.markdown("Deployment memakai **TF-IDF + LinearSVC**: selisih dengan IndoBERT (0,0057) di bawah simpangan "
                "baku → **setara** (roadmap §5.7); ia 70–80× lebih murah (0,1 s vs 366–399 s untuk 5 fold), "
                "tanpa GPU, artefak 0,31 MB vs ~440 MB, dan bobot tiap kata terbaca dari koefisien model.")
    st.caption("Toggle IndoBERT di tab demo memakai checkpoint demo 2 epoch (val internal 0,852). "
               "Statusnya pembanding, bukan pengganti M_best.")
    st.info(DISCLAIMER)
    st.caption("Diketahui lemah pada: negasi kompleks (tidak senang -> senang), sarkasme, "
               "teks di luar domain tweet, dan teks tanpa kata kunci emosi. "
               "Belum divalidasi pada data tweet baru dan pergeseran temporal.")

st.markdown("---")
st.info(DISCLAIMER)
