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
MAX_LEN = 128
LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]


def tersedia(path=BERT_DIR):
    if not os.path.isdir(path):
        return False
    return os.path.exists(os.path.join(path, "config.json"))


class BertEmotionPredictor:
    def __init__(self, path=BERT_DIR, metadata_path="models/model_metadata.json"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not tersedia(path):
            raise FileNotFoundError(f"checkpoint IndoBERT tidak ditemukan di {path}")
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model.eval()
        self.path = path
        meta = json.load(open(metadata_path, encoding="utf-8")) if os.path.exists(metadata_path) else {}
        self.label_id = meta.get("label_mapping_id", {})
        # urutan kelas: ikuti config checkpoint, fallback alfabetis (sama seperti sklearn)
        id2label = getattr(self.model.config, "id2label", None)
        self.labels = ([id2label[i] for i in sorted(id2label)] if id2label else list(LABELS))
        self.version = meta.get("version", "unknown")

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
                "catatan": "tidak menyediakan penjelasan kata dan penanda out_of_domain"}
