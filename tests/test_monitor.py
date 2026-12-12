import json

from scripts.monitor import load, summarize


def _tulis(tmp_path, recs):
    p = tmp_path / "log.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    return str(p)


def test_ringkasan_dasar(tmp_path):
    p = _tulis(tmp_path, [
        {"text_hash": "a", "text_len": 20, "emotion": "joy", "confidence": 0.6, "latency_ms": 2.0},
        {"text_hash": "b", "text_len": 30, "emotion": "anger", "confidence": 0.2, "latency_ms": 4.0},
        {"event": "error", "error_type": "invalid_input", "status": 400},
    ])
    rep = summarize(load(p))
    assert rep["n_request"] == 3 and rep["n_sukses"] == 2 and rep["n_error"] == 1
    assert rep["error_rate_pct"] == 33.33
    assert rep["confidence"]["rata2"] == 0.4
    assert rep["distribusi_emosi"]["joy"]["n"] == 1


def test_tidak_menyimpan_teks_mentah(tmp_path):
    p = _tulis(tmp_path, [{"text_hash": "x", "text_len": 5, "emotion": "joy",
                           "confidence": 0.1, "latency_ms": 1.0}])
    rep = summarize(load(p))
    sampel = rep["sampel_low_confidence"][0]
    assert set(sampel) == {"text_hash", "text_len", "emotion", "confidence"}
