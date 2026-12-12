"""Fine-tune IndoBERT (6 emosi) untuk backend deployment - versi tahan-lama.

Tempel SELURUH file ini ke SATU cell Colab. Runtime HARUS T4 GPU.
Dataset tidak diubah: memakai Dataset/processed/EmoTweetID-Human-preprocessed.csv apa adanya (2.200 baris).

Kenapa versi ini tidak lama:
  - tokenisasi seluruh data SEKALI di awal (bukan per sampel per epoch)
  - fp16 autocast di GPU
  - progress tiap 10 langkah + estimasi sisa waktu
  - langsung berhenti kalau GPU tidak ada
"""
# !pip -q install "transformers>=4.40"

import os, sys, time, zipfile
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ---------------- 0. cek GPU dulu, jangan lanjut kalau CPU ----------------
if not torch.cuda.is_available():
    raise SystemExit("GPU TIDAK ADA. Runtime > Change runtime type > T4 GPU, lalu jalankan ulang cell ini.")
DEV = torch.device("cuda")
print(f"[0] GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | "
      f"transformers {__import__('transformers').__version__}", flush=True)

LABELS = ["anger","disgust","fear","joy","sadness","surprise"]
LAB2ID = {l: i for i, l in enumerate(LABELS)}
CKPT, SEED, MAX_LEN, BS, EPOCHS, LR = "indobenchmark/indobert-base-p1", 42, 64, 32, 2, 2e-5
torch.manual_seed(SEED); np.random.seed(SEED)

# ---------------- 1. data ----------------
from google.colab import files
print("\n[1] UPLOAD file Dataset/processed/EmoTweetID-Human-preprocessed.csv", flush=True)
up = files.upload()
df = pd.read_csv(list(up.keys())[0])
assert len(df) == 2200, f"jumlah baris {len(df)} != 2200 (salah file?)"
assert set(df.label) == set(LABELS), f"label tidak sesuai: {sorted(set(df.label))}"
tr, va = train_test_split(df, test_size=0.10, stratify=df.label, random_state=SEED)
print(f"[1] total {len(df)} | train {len(tr)} | val {len(va)} (val dipotong dari latih, fold uji tidak disentuh)", flush=True)

# ---------------- 2. tokenisasi SEKALI ----------------
t0 = time.time()
tok = AutoTokenizer.from_pretrained(CKPT)
def enc(texts):
    e = tok(list(texts), truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")
    return e["input_ids"], e["attention_mask"]
Xtr, Mtr = enc(tr.tweet); Xva, Mva = enc(va.tweet)
ytr = torch.tensor([LAB2ID[l] for l in tr.label]); yva = torch.tensor([LAB2ID[l] for l in va.label])
Xtr, Mtr, ytr = Xtr.to(DEV), Mtr.to(DEV), ytr.to(DEV)
Xva, Mva, yva = Xva.to(DEV), Mva.to(DEV), yva.to(DEV)
print(f"[2] tokenisasi seluruh data selesai dalam {time.time()-t0:.1f} s (token rata-rata "
      f"{float(Mtr.sum(1).float().mean()):.0f})", flush=True)

# ---------------- 3. model + optimizer ----------------
model = AutoModelForSequenceClassification.from_pretrained(
    CKPT, num_labels=6, id2label={i: l for i, l in enumerate(LABELS)}, label2id=LAB2ID).to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps_per_epoch = int(np.ceil(len(tr) / BS)); total_steps = steps_per_epoch * EPOCHS
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.1 * total_steps))))
scaler = torch.amp.GradScaler("cuda")
print(f"[3] model siap | {steps_per_epoch} langkah/epoch x {EPOCHS} epoch = {total_steps} langkah", flush=True)

# ---------------- 4. latih ----------------
best_f1, best_state, perm = -1, None, torch.randperm(len(tr), device=DEV)
t_start = time.time(); langkah = 0
for ep in range(1, EPOCHS + 1):
    model.train(); perm = perm[torch.randperm(len(perm), device=DEV)]
    for i in range(0, len(tr), BS):
        idx = perm[i:i + BS]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=Xtr[idx], attention_mask=Mtr[idx], labels=ytr[idx]).loss
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad(set_to_none=True)
        langkah += 1
        if langkah % 10 == 0 or langkah == total_steps:
            pakai = time.time() - t_start; sisa = pakai / langkah * (total_steps - langkah)
            print(f"    langkah {langkah}/{total_steps} | loss {loss.item():.4f} | "
                  f"{pakai:.0f}s terpakai, ~{sisa:.0f}s sisa", flush=True)
    model.eval(); P, G = [], []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(va), 64):
            P += list(model(input_ids=Xva[i:i+64], attention_mask=Mva[i:i+64]).logits.argmax(-1).cpu().numpy())
    G = list(yva.cpu().numpy())
    f1 = f1_score([LABELS[g] for g in G], [LABELS[p] for p in P], average="macro", labels=LABELS)
    print(f"[4] epoch {ep} selesai ({time.time()-t_start:.0f}s): val Macro F1 = {f1:.4f}", flush=True)
    if f1 > best_f1:
        best_f1 = f1; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print("    -> checkpoint terbaik diperbarui", flush=True)

# ---------------- 5. simpan + unduh ----------------
model.load_state_dict(best_state)
os.makedirs("indobert", exist_ok=True)
model.save_pretrained("indobert"); tok.save_pretrained("indobert")
with zipfile.ZipFile("indobert_checkpoint.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir("indobert"): z.write(os.path.join("indobert", f), f)
print(f"\n[5] selesai total {time.time()-t_start:.0f}s | val F1 {best_f1:.4f} | "
      f"zip {os.path.getsize('indobert_checkpoint.zip')/1e6:.0f} MB", flush=True)
files.download("indobert_checkpoint.zip")
