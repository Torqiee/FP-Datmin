
import json

import pytest

from src.inference import MAX_BATCH, MAX_CHARS, EmotionPredictor, InputError


@pytest.fixture(scope="module")
def pred():
    return EmotionPredictor()


def test_enam_label_ekman(pred):
    assert sorted(pred.labels) == sorted(["anger","disgust","fear","joy","sadness","surprise"])


def test_output_lengkap(pred):
    r = pred.predict_one("gue kesel sama dosen")
    for k in ["emotion","emotion_id","confidence","low_confidence","decision_scores","top_features","latency_ms"]:
        assert k in r
    assert 0 < r["confidence"] < 1
    assert len(r["decision_scores"]) == 6


def test_prediksi_domain_jelas(pred):
    assert pred.predict_one("aku senang banget hari ini")["emotion"] == "joy"
    assert pred.predict_one("gue kesel sama dosen")["emotion"] == "anger"


def test_fitur_penjelas_masuk_akal(pred):
    r = pred.predict_one("gue kesel sama dosen")
    kata = [d["kata"] for d in r["top_features"]]
    assert "kesal" in kata          # hasil normalisasi slang, bukan "kesel"


def test_deterministik(pred):
    a, b = pred.predict_one("sedih ditinggal pergi"), pred.predict_one("sedih ditinggal pergi")
    assert a["emotion"] == b["emotion"] and a["confidence"] == b["confidence"]


def test_diluar_domain_ditandai_low_confidence(pred):
    r = pred.predict_one("wow ga nyangka")
    assert r["low_confidence"] is True


@pytest.mark.parametrize("buruk", ["", "   ", None, 123, "x" * (MAX_CHARS + 1)])
def test_validasi_input(pred, buruk):
    with pytest.raises(InputError):
        pred.predict_one(buruk)


def test_batch_dan_limit(pred):
    assert pred.predict_batch(["gue kesel", "aku senang"])["n"] == 2
    with pytest.raises(InputError):
        pred.predict_batch([])
    with pytest.raises(InputError):
        pred.predict_batch(["a"] * (MAX_BATCH + 1))


def test_batasannya_konsisten_dengan_metadata(pred):
    info = pred.model_info()
    assert info["limits"]["max_chars"] == MAX_CHARS
    assert "bukan" in info["disclaimer"].lower() or "tidak merepresentasikan" in info["disclaimer"]


def test_regresi_golden(pred):
    """Perubahan prediksi pada 20 kasus beku = breaking change artefak."""
    g = json.load(open("tests/golden.json", encoding="utf-8"))
    for c in g["cases"]:
        r = pred.predict_one(c["text"])
        assert r["emotion"] == c["emotion"], f"berubah: {c['text']!r}"


def test_batasan_negasi_terdokumentasi(pred):
    """NEGASI: diketahui lemah (argumen UI). Kalau test ini gagal, berarti model membaik -> update metadata."""
    assert pred.predict_one("tidak senang sama sekali")["emotion"] == "joy"
