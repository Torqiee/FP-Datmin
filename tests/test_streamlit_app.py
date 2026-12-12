"""Uji UI Streamlit headless dengan AppTest. Butuh API hidup; dilewati kalau tidak ada."""
import os

import httpx
import pytest
from streamlit.testing.v1 import AppTest

API_URL = os.getenv("API_URL", "http://localhost:8000")


def _api_hidup():
    try:
        return httpx.get(f"{API_URL}/health", timeout=2).status_code == 200
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _api_hidup(), reason=f"API tidak hidup di {API_URL}")


@pytest.fixture(scope="module")
def at():
    os.environ["API_URL"] = API_URL
    app = AppTest.from_file("app/streamlit_app.py", default_timeout=60)
    app.run()
    return app


def test_boot_tanpa_exception(at):
    assert not at.exception
    assert at.title[0].value.startswith("Demo Klasifikasi Emosi")


def test_prediksi_dan_penjelasan_kata(at):
    at.text_area[0].set_value("gue kesel sama dosen").run()
    at.button[0].click().run()
    assert not at.exception
    assert at.metric[0].value == "Marah"
    assert any("kesal" in m.value for m in at.markdown)


def test_input_kosong_ditolak(at):
    at.text_area[0].set_value("").run()
    at.button[0].click().run()
    assert any("kosong" in e.value.lower() for e in at.error)


def test_tab_perbandingan_terisi(at):
    """Tabel perbandingan & uji berpasangan harus muncul (nilai tabel tidak dibaca:
    AppTest tidak bisa decode st.dataframe pada pyarrow 26 + pandas 2.3)."""
    teks = " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])
    assert "McNemar p" in teks and "Selisih terbesar" in teks


def test_disclaimer_tampil(at):
    assert any("tidak merepresentasikan" in i.value for i in at.info)
