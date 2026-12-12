"""Latih ulang artefak produksi dari dataset bersih (Fase 1, reproducible).

Pemakaian:
    python -m src.train            # latih + simpan artefak dan metadata
    python -m src.train --check    # latih ulang, bandingkan sha256, tanpa menimpa

Aturan roadmap yang dijaga:
- TF-IDF hanya di-fit di dalam Pipeline (tidak pernah di seluruh data sebelum split).
- Fold resmi dari results/folds.csv (seed 42); tidak membuat fold baru.
"""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.metrics import f1_score

from src.model import LABEL_MAPPING, LABELS, build_pipeline

DATA = "Dataset/processed/EmoTweetID-Human-preprocessed.csv"
FOLDS = "results/folds.csv"
MODEL = "models/emotion_linear_svc.joblib"
META = "models/model_metadata.json"
EXPECT_F1_GATE2 = 0.851773          # fold 0, sama dengan results/preds/S4-clean.csv
GOLDEN_CONTOH = ["aku senang banget hari ini", "gue kesel sama dosen", "takut banget lihat itu",
                 "ih jijik melihatnya", "sedih ditinggal pergi", "wow ga nyangka",
                 "tidak senang sama sekali", "aku bukan marah kok", "hormat saya kepada bapak",
                 "wkwkwk ngakak banget", "ga ada yang peduli sama aku", "Dia menangis semalaman",
                 "mantap jiwa akhirnya lulus", "kok bisa gitu ya", "keren banget sih ini",
                 "aku takut kehilangan kamu", "benci banget sama dia", "seneng dong dapat hadiah",
                 "sedih ya ternyata begitu", "heran aku sama kelakuanmu"]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main(check=False):
    df = pd.read_csv(DATA).merge(pd.read_csv(FOLDS), on="id")
    assert len(df) == 2200, f"jumlah baris {len(df)} != 2200 (salah file?)"

    tr, te = df[df.fold != 0], df[df.fold == 0]
    pipe0 = build_pipeline().fit(tr.tweet.tolist(), tr.label.tolist())
    f1_gate = f1_score(te.label, pipe0.predict(te.tweet.tolist()), average="macro", labels=LABELS)
    print(f"gerbang 2: F1 fold 0 = {f1_gate:.6f} (harus {EXPECT_F1_GATE2})")
    assert abs(f1_gate - EXPECT_F1_GATE2) < 1e-6, "pipeline tidak mereproduksi hasil notebook"

    final = build_pipeline().fit(df.tweet.tolist(), df.label.tolist())

    if check:
        lama = json.load(open(META, encoding="utf-8"))["artefact"]["sha256"] if os.path.exists(META) else None
        tmp = "models/_check_tmp.joblib"
        joblib.dump(final, tmp, compress=3)
        baru = sha256(tmp)
        print(f"sha256 metadata    : {lama}")
        print(f"sha256 latih ulang : {baru}")
        print("IDENTIK" if lama == baru else "BERBEDA")
        return 0 if lama == baru else 1

    joblib.dump(final, MODEL, compress=3)
    meta = json.load(open(META, encoding="utf-8")) if os.path.exists(META) else {}
    meta.update({
        "model_name": "emotion_linear_svc", "version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trained_on": {"file": DATA, "n_train": int(len(df)), "text_version": "text_clean",
                        "label_source": "human", "dedup": True},
        "labels": LABELS, "label_mapping_id": LABEL_MAPPING,
        "artefact": {"file": MODEL, "size_mb": round(os.path.getsize(MODEL) / 1e6, 2), "sha256": sha256(MODEL)},
    })
    json.dump(meta, open(META, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump(LABEL_MAPPING, open("models/label_mapping.json", "w"), indent=2, ensure_ascii=False)
    print(f"artefak: {os.path.getsize(MODEL)/1e6:.2f} MB | sha256 {sha256(MODEL)[:16]}...")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="bandingkan hash tanpa menimpa artefak")
    raise SystemExit(main(ap.parse_args().check))
