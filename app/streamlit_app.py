"""UI demo Emotweeonal. Jalankan: streamlit run app/streamlit_app.py"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
DISCLAIMER = ("Prediksi ini berasal dari model klasifikasi teks untuk tujuan analisis akademik. "
              "Hasil tidak merepresentasikan keadaan psikologis seseorang secara pasti.")
CONTOH = ["aku senang banget hari ini", "gue kesel sama dosen", "takut banget lihat itu",
          "ih jijik melihatnya", "sedih ditinggal pergi", "wow ga nyangka", "tidak senang sama sekali"]

st.set_page_config(page_title="Emotweeonal - Demo Emosi Tweet", page_icon="🙂")
st.title("Demo Klasifikasi Emosi Tweet")
st.caption("TF-IDF + LinearSVC - Macro F1 0,851 (5-fold) - 6 emosi Ekman")

with st.sidebar:
    st.subheader("API")
    st.code(API_URL, language=None)
    try:
        info = requests.get(f"{API_URL}/model-info", timeout=5).json()
        st.success(f"model v{info['version']} - {info['n_features']} fitur")
    except Exception:
        st.error("API tidak merespons")
        info = None
    st.markdown("---")
    st.markdown("**Contoh cepat**")
    pilih = st.selectbox("pilih teks", ["-"] + CONTOH)
    st.markdown("---")
    st.warning("Model bergantung pada kata kunci dataset. Menghapus keyword menjatuhkan Macro F1 "
               "dari 0,851 ke 0,280.")

teks = st.text_area("Tulis tweet (Indonesia)", value="" if pilih == "-" else pilih, height=90,
                    max_chars=1000, placeholder="contoh: gue kesel sama dosen")

if st.button("Prediksi emosi", type="primary"):
    if not teks.strip():
        st.error("Teks tidak boleh kosong.")
    else:
        r = None
        try:
            r = requests.post(f"{API_URL}/predict", json={"text": teks, "top_k_words": 6}, timeout=30)
        except Exception as e:
            st.error(f"Gagal menghubungi API: {e}")
        if r is not None:
            if r.status_code != 200:
                st.error(r.json().get("error", {}).get("message", f"HTTP {r.status_code}"))
            else:
                d = r.json()
                kiri, kanan = st.columns([1, 1])
                with kiri:
                    st.metric("Emosi", d["emotion_id"].capitalize())
                    st.progress(min(1.0, d["confidence"]), text=f"confidence {d['confidence']:.2f}")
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
                else:
                    st.info("Tidak ada kata dalam kosakata model yang berpengaruh.")

                with st.expander("Detail teknis"):
                    st.json({k: d[k] for k in ["text_clean", "margin_top1_top2", "latency_ms",
                                               "confidence_type", "model_version"]})

st.markdown("---")
st.info(DISCLAIMER)
st.caption("Diketahui lemah pada: negasi kompleks (tidak senang -> senang), sarkasme, "
           "teks di luar domain tweet, dan teks tanpa kata kunci emosi. Belum divalidasi pada data tweet baru.")
