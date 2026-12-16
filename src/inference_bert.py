"""Backend IndoBERT untuk toggle model. Torch/transformers diimpor malas
supaya API tetap ringan kalau backend ini tidak dipakai.

Butuh folder checkpoint hasil `save_pretrained` di models/indobert/.
"""
import json
import os
import time

import numpy as np

from src.inference import InputError

BERT_DIR = "models/indobert"
# 64 = max_len saat checkpoint demo dilatih (notebooks/train_indobert_colab_v2.py).
# Jangan dinaikkan tanpa retrain: token > 64 jadi di luar distribusi latih.
MAX_LEN = 64
LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
# model_metadata.json milik LinearSVC -> hanya dipakai untuk peta label -> id Indonesia.
LABEL_ID_PATH = "models/model_metadata.json"


def tersedia(path=BERT_DIR):
    if not os.path.isdir(path):
        return False
    return os.path.exists(os.path.join(path, "config.json"))


class BertEmotionPredictor:
    """Backend IndoBERT untuk toggle demo.

    Checkpoint di models/indobert/ adalah model DEMO (2 epoch, max_len 64, val internal
    0,8517 pada 220 tweet) - BUKAN model yang menghasilkan Macro F1 5-fold di laporan
    (S3 0,8554 / S5 0,8568). Versi dibaca dari training_info.json, bukan dari
    model_metadata.json (itu metadata LinearSVC, versinya 1.0.0 dan menyesatkan).
    """

    def __init__(self, path=BERT_DIR, label_id_path=LABEL_ID_PATH, train_info_path=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not tersedia(path):
            raise FileNotFoundError(f"checkpoint IndoBERT tidak ditemukan di {path}")
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model.eval()
        self.path = path
        meta = json.load(open(label_id_path, encoding="utf-8")) if os.path.exists(label_id_path) else {}
        self.label_id = meta.get("label_mapping_id", {})
        info_path = train_info_path or os.path.join(path, "training_info.json")
        self.info = json.load(open(info_path, encoding="utf-8")) if os.path.exists(info_path) else {}
        # urutan kelas: ikuti config checkpoint, fallback alfabetis (sama seperti sklearn)
        id2label = getattr(self.model.config, "id2label", None)
        self.labels = ([id2label[i] for i in sorted(id2label)] if id2label else list(LABELS))
        self.version = self._versi()

    def _versi(self):
        """Versi checkpoin demo, mis. 'demo-2ep-val0.8517'."""
        ep, val = self.info.get("epochs"), self.info.get("val_f1_macro")
        if ep is None and val is None:
            return "demo-metadata-tidak-ada"
        val_s = f"{val:.4f}" if isinstance(val, (int, float)) else "?"
        return f"demo-{ep}ep-val{val_s}"

    def predict_one(self, text, top_k_words=0):
        if not isinstance(text, str) or not text.strip():
            raise InputError("teks tidak boleh kosong")
        if len(text.strip()) > 1000:
            raise InputError("teks melebihi 1000 karakter")
        t0 = time.perf_counter()
        enc = self.tok(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        with self.torch.no_grad():
            logits = self.model(**enc).logits[0].numpy()
        e = np.exp(logits - logits.max())
        conf = e / e.sum()
        i = int(np.argmax(logits))
        urut = np.argsort(logits)[::-1]
        return {
            "emotion": self.labels[i],
            "emotion_id": self.label_id.get(self.labels[i], self.labels[i]),
            "confidence": round(float(conf[i]), 4),
            "confidence_type": "softmax atas logits IndoBERT",
            "low_confidence": bool(conf[i] < 0.25),
            "out_of_domain": False,  # belum ada penanda out-of-domain untuk backend ini
            "margin_top1_top2": round(float(logits[urut[0]] - logits[urut[1]]), 4),
            "decision_scores": {self.labels[j]: round(float(logits[j]), 4) for j in urut},
            "top_features": [],     # model transformer tidak memberi bobot kata langsung
            "text_clean": text,
            "input_chars": len(text),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "model_version": self.version,
        }

    def predict_batch(self, texts, top_k_words=0):
        if not isinstance(texts, list) or not texts:
            raise InputError("texts harus list of string tidak kosong")
        if len(texts) > 100:
            raise InputError("batch melebihi 100 teks")
        return {"n": len(texts), "results": [self.predict_one(t) for t in texts],
                "model_version": self.version}


    def model_info(self):
        return {"model_name": "indobert", "version": self.version, "labels": self.labels,
                "label_mapping_id": self.label_id, "checkpoint": self.path,
                "checkpoint_demo": True, "training_info": self.info,
                "catatan": "checkpoint demo (2 epoch, max_len 64); val internal 0,8517 TIDAK "
                           "sebanding dengan Macro F1 5-fold S3/S5 (0,8554 / 0,8568). "
                           "Tidak menyediakan penjelasan kata dan penanda out_of_domain."}
