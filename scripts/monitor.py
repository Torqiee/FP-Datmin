"""Ringkas log prediksi jadi laporan monitoring (Fase 7).

Log tidak memuat teks mentah: hanya hash, panjang, emosi, confidence, latensi.

Pemakaian: python scripts/monitor.py [logs/requests.jsonl]
"""
import json
import sys
from collections import Counter

# prior kelas di data latih (2.200 tweet) -> pembanding deteksi drift distribusi
PRIOR_LATIH = {"anger": 0.2114, "joy": 0.19, "fear": 0.1759,
               "disgust": 0.1591, "sadness": 0.1355, "surprise": 0.1282}
LOW_CONF = 0.25


def load(path):
    rec = []
    with open(path, encoding="utf-8") as f:
        for baris in f:
            baris = baris.strip()
            if baris:
                rec.append(json.loads(baris))
    return rec


def _persen(arr, q):
    if not arr:
        return None
    a = sorted(arr)
    return round(a[min(len(a) - 1, int(q * len(a)))], 2)


def summarize(records):
    ok = [r for r in records if r.get("event") != "error"]
    err = [r for r in records if r.get("event") == "error"]
    lat = [r["latency_ms"] for r in ok if "latency_ms" in r]
    conf = [r["confidence"] for r in ok if "confidence" in r]
    emosi = Counter(r["emotion"] for r in ok if "emotion" in r)
    n = len(ok) + len(err)
    dist = {k: {"n": v, "pct": round(100 * v / max(1, len(ok)), 2),
                "prior_latih_pct": round(100 * PRIOR_LATIH.get(k, 0), 2)} for k, v in emosi.items()}
    drift = {k: round(100 * emosi.get(k, 0) / max(1, len(ok)) - 100 * PRIOR_LATIH.get(k, 0), 2)
             for k in PRIOR_LATIH}
    return {
        "n_request": n,
        "n_sukses": len(ok),
        "n_error": len(err),
        "error_rate_pct": round(100 * len(err) / max(1, n), 2),
        "error_types": dict(Counter(r.get("error_type") for r in err)),
        "status": dict(Counter(r.get("status") for r in err)),
        "latency_ms": {"p50": _persen(lat, .50), "p95": _persen(lat, .95), "max": max(lat) if lat else None},
        "panjang_teks": {"p50": _persen([r.get("text_len", 0) for r in ok], .50),
                          "max": max([r.get("text_len", 0) for r in ok], default=None)},
        "confidence": {"rata2": round(sum(conf) / len(conf), 4) if conf else None,
                        "p50": _persen(conf, .50),
                        "pct_low": round(100 * sum(1 for c in conf if c < LOW_CONF) / max(1, len(conf)), 2)},
        "distribusi_emosi": dist,
        "drift_pct_vs_latih": drift,
        "sampel_low_confidence": [{"text_hash": r.get("text_hash"), "text_len": r.get("text_len"),
                                    "emotion": r.get("emotion"), "confidence": r.get("confidence")}
                                   for r in sorted([r for r in ok if r.get("confidence", 1) < LOW_CONF],
                                                   key=lambda x: x.get("confidence", 1))[:10]],
    }


def main(path="logs/requests.jsonl"):
    rep = summarize(load(path))
    print(f"=== monitoring: {path} ===")
    print(f"request={rep['n_request']} sukses={rep['n_sukses']} error={rep['n_error']} "
          f"({rep['error_rate_pct']}%) {rep['error_types']}")
    print(f"latensi ms: p50={rep['latency_ms']['p50']} p95={rep['latency_ms']['p95']} max={rep['latency_ms']['max']}")
    print(f"panjang teks: p50={rep['panjang_teks']['p50']} max={rep['panjang_teks']['max']}")
    print(f"confidence: rata2={rep['confidence']['rata2']} p50={rep['confidence']['p50']} "
          f"low={rep['confidence']['pct_low']}%")
    print("distribusi emosi (actual vs prior latih):")
    for k, v in sorted(rep["distribusi_emosi"].items(), key=lambda x: -x[1]["n"]):
        print(f"  {k:9s} {v['n']:4d}  {v['pct']:5.2f}%  prior {v['prior_latih_pct']:5.2f}%  drift {rep['drift_pct_vs_latih'][k]:+.2f}")
    if any(abs(x) > 15 for x in rep["drift_pct_vs_latih"].values()):
        print("  PERINGATAN: drift distribusi > 15 poin -> periksa domain input")
    print(f"sampel confidence rendah: {len(rep['sampel_low_confidence'])} (hash saja, tanpa teks)")
    return rep


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logs/requests.jsonl")
