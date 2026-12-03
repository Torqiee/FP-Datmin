"""Fungsi metrik evaluasi dan pencatatan hasil eksperimen bersama (S0)."""

import csv
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]

COLUMNS = [
    "scenario",
    "experiment_id",
    "model",
    "representation",
    "text_version",
    "label_train",
    "label_test",
    "data_version",
    "condition",
    "fold",
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
    "train_time_s",
    "n_train",
    "n_test",
    "params",
    "owner",
    "notes",
]


def score(y_true, y_pred):
    """Hitung metrik standar proyek (Macro F1 sebagai metrik utama)."""
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f),
        "f1_weighted": float(
            f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
        ),
    }


def log_result(row, path="results/results.csv"):
    """Tambahkan satu baris hasil eksperimen ke results/results.csv."""
    row = {**row, "params": json.dumps(row.get("params", {}), sort_keys=True)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)
