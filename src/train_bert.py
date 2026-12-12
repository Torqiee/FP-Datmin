"""Latih IndoBERT sebagai backend kedua deployment, di CPU lokal.

Pemakaian:
    python -m src.train_bert                 # 2 epoch, seq 64, batch 32  (~10 menit di CPU 16 core)
    python -m src.train_bert --freeze 6      # bekukan 6 layer bawah (~7 menit, kualitas turun)
    python -m src.train_bert --epochs 20     # batas atas 20 epoch + early stopping (berhenti sendiri ~epoch 3-4)
    python -m src.train_bert --epochs 4      # lebih dekat ke resep S3/S5

Dataset TIDAK diubah: membaca Dataset/processed/EmoTweetID-Human-preprocessed.csv apa adanya (2.200 baris).
VAL 10% dipotong dari data latih untuk memilih epoch - fold uji di results/folds.csv tidak disentuh.

Hasil: models/indobert/ (config, bobot, tokenizer) + models/indobert/training_info.json
"""
import argparse
import json
import os
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA = "Dataset/processed/EmoTweetID-Human-preprocessed.csv"
OUT = "models/indobert"
CKPT = "indobenchmark/indobert-base-p1"
LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
LAB2ID = {l: i for i, l in enumerate(LABELS)}


def main(epochs=2, max_len=64, batch=32, lr=2e-5, freeze=0, patience=2, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(os.cpu_count() or 4)
    dev = torch.device("cpu")
    print(f"[0] device CPU, {torch.get_num_threads()} thread | setelan: {epochs} epoch, seq {max_len}, "
          f"batch {batch}, freeze {freeze} layer", flush=True)

    df = pd.read_csv(DATA)
    assert len(df) == 2200, f"jumlah baris {len(df)} != 2200 (salah file?)"
    assert set(df.label) == set(LABELS)
    tr, va = train_test_split(df, test_size=0.10, stratify=df.label, random_state=seed)
    print(f"[1] train {len(tr)} | val {len(va)} (dipotong dari latih; fold uji tidak disentuh)", flush=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(CKPT)

    def enc(texts):
        e = tok(list(texts), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
        return e["input_ids"], e["attention_mask"]

    Xtr, Mtr = enc(tr.tweet); Xva, Mva = enc(va.tweet)
    ytr = torch.tensor([LAB2ID[l] for l in tr.label]); yva = torch.tensor([LAB2ID[l] for l in va.label])
    print(f"[2] tokenisasi sekali jalan: {time.time()-t0:.1f} s (token rata-rata "
          f"{float(Mtr.sum(1).float().mean()):.0f})", flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        CKPT, num_labels=6, id2label={i: l for i, l in enumerate(LABELS)}, label2id=LAB2ID)
    if freeze:
        for p in model.bert.embeddings.parameters():
            p.requires_grad = False
        for i, layer in enumerate(model.bert.encoder.layer):
            if i < freeze:
                for p in layer.parameters():
                    p.requires_grad = False
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    steps = int(np.ceil(len(tr) / batch)); total = steps * epochs
    print(f"[3] {steps} langkah/epoch x {epochs} = {total} langkah", flush=True)

    best_f1, best_state = -1.0, None
    sabar, patience_berhenti = 0, patience
    t_start = time.time(); langkah = 0
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(tr))
        for i in range(0, len(tr), batch):
            idx = perm[i:i + batch]
            out = model(input_ids=Xtr[idx], attention_mask=Mtr[idx], labels=ytr[idx])
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            langkah += 1
            if langkah % 10 == 0 or langkah == total:
                pakai = time.time() - t_start
                sisa = pakai / langkah * (total - langkah)
                print(f"    {langkah}/{total} | loss {out.loss.item():.4f} | "
                      f"{pakai:.0f}s terpakai, ~{sisa:.0f}s sisa", flush=True)
        model.eval(); P = []
        with torch.no_grad():
            for i in range(0, len(va), 64):
                P += list(model(input_ids=Xva[i:i+64], attention_mask=Mva[i:i+64]).logits.argmax(-1).numpy())
        f1 = f1_score([LABELS[g] for g in yva.numpy()], [LABELS[p] for p in P], average="macro", labels=LABELS)
        print(f"[4] epoch {ep}: val Macro F1 = {f1:.4f} (terbaik {max(best_f1, f1):.4f})", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            sabar = 0
            print("    -> checkpoint terbaik diperbarui", flush=True)
        else:
            sabar += 1
            print(f"    -> tidak membaik ({sabar}/{patience_berhenti})", flush=True)
            if patience_berhenti and sabar >= patience_berhenti:
                print(f"[4] early stop di epoch {ep}: val tidak naik {patience_berhenti} epoch berturut", flush=True)
                break
        model.train()

    model.load_state_dict(best_state)
    os.makedirs(OUT, exist_ok=True)
    model.save_pretrained(OUT); tok.save_pretrained(OUT)
    info = {"sumber": CKPT, "varian": "demo-lokal (bukan resep S3/S5)", "epochs": epochs,
            "max_len": max_len, "batch": batch, "lr": lr, "freeze_layer": freeze,
            "n_train": int(len(tr)), "n_val": int(len(va)), "val_f1_macro": round(float(best_f1), 4),
            "dipilih_epoch": "terbaik dari val internal 10% (early stopping)",
            "patience": patience, "device": "CPU",
            "catatan": ("Angka val ini TIDAK sebanding dengan Macro F1 5-fold di laporan "
                        "(S3/S5: 0,8554 / 0,8568). Gunakan sebagai backend demo/toggle saja."),
            "labels": LABELS}
    json.dump(info, open(os.path.join(OUT, "training_info.json"), "w"), indent=2, ensure_ascii=False)
    with zipfile.ZipFile(os.path.join(OUT, "..", "indobert_checkpoint.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in os.listdir(OUT):
            z.write(os.path.join(OUT, f), f)
    print(f"\n[5] selesai {time.time()-t_start:.0f}s | val F1 {best_f1:.4f} | tersimpan di {OUT}/", flush=True)
    print("    restart API, lalu GET /model-info -> \"indobert\": true", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--freeze", type=int, default=0, help="jumlah layer bawah yang dibekukan (0 = semua dilatih)")
    ap.add_argument("--patience", type=int, default=2,
                    help="berhenti kalau val F1 tidak naik selama N epoch (0 = nonaktif)")
    a = ap.parse_args()
    raise SystemExit(main(a.epochs, a.max_len, a.batch, a.lr, a.freeze, a.patience))
