"""Latih IndoBERT untuk backend kedua deployment. Jalankan di Google Colab (GPU T4).

Tempel seluruh isi file ini ke satu cell Colab, jalankan, lalu unduh indobert_checkpoint.zip
dan ekstrak ke models/indobert/ di repo proyek.

Resep = sama dengan S3/S5 (agar angkanya sebanding):
  indobert-base-p1, lr 2e-5, 4 epoch, batch 16, max_length 128,
  warmup 10%, weight decay 0.01, epoch terbaik dipilih dari 10% data latih (BUKAN fold uji).
"""
# !pip -q install "transformers>=4.40" scikit-learn

import numpy as np, pandas as pd, torch, os, zipfile
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from google.colab import files

LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
LAB2ID = {l: i for i, l in enumerate(LABELS)}
CKPT = "indobenchmark/indobert-base-p1"
SEED, MAX_LEN, BS, EPOCHS, LR = 42, 128, 16, 4, 2e-5
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED); np.random.seed(SEED)
print("device:", DEV, "|", torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU (akan lambat!)")

print("\nUPLOAD Dataset/processed/EmoTweetID-Human-preprocessed.csv")
up = files.upload()
df = pd.read_csv(list(up.keys())[0])
assert len(df) == 2200, f"jumlah baris {len(df)} != 2200"
assert set(df.label) == set(LABELS)
print(df.label.value_counts().to_string())

tr, va = train_test_split(df, test_size=0.10, stratify=df.label, random_state=SEED)
print(f"\ntrain {len(tr)} | val internal {len(va)} (dipotong dari data latih, fold uji tidak disentuh)")

tok = AutoTokenizer.from_pretrained(CKPT)

class DS(Dataset):
    def __init__(self, d): self.t = list(d.tweet); self.y = [LAB2ID[l] for l in d.label]
    def __len__(self): return len(self.t)
    def __getitem__(self, i):
        e = tok(self.t[i], truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")
        return {"input_ids": e["input_ids"][0], "attention_mask": e["attention_mask"][0],
                "labels": torch.tensor(self.y[i])}

dl_tr = DataLoader(DS(tr), batch_size=BS, shuffle=True)
dl_va = DataLoader(DS(va), batch_size=32)

model = AutoModelForSequenceClassification.from_pretrained(
    CKPT, num_labels=6, id2label={i: l for i, l in enumerate(LABELS)}, label2id=LAB2ID).to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total = len(dl_tr) * EPOCHS
sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

best_f1, best_state = -1, None
for ep in range(1, EPOCHS + 1):
    model.train()
    for b in dl_tr:
        b = {k: v.to(DEV) for k, v in b.items()}
        out = model(**b); loss = out.loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad()
    model.eval(); preds, gold = [], []
    with torch.no_grad():
        for b in dl_va:
            y = b.pop("labels")
            p = model(**{k: v.to(DEV) for k, v in b.items()}).logits.argmax(-1).cpu().numpy()
            preds += list(p); gold += list(y.numpy())
    f1 = f1_score([LABELS[g] for g in gold], [LABELS[p] for p in preds], average="macro", labels=LABELS)
    print(f"epoch {ep}: val Macro F1 = {f1:.4f}")
    if f1 > best_f1:
        best_f1, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  -> epoch terbaik sejauh ini ({best_f1:.4f})")

model.load_state_dict(best_state)
os.makedirs("indobert", exist_ok=True)
model.save_pretrained("indobert"); tok.save_pretrained("indobert")
with zipfile.ZipFile("indobert_checkpoint.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir("indobert"): z.write(os.path.join("indobert", f), f)
print(f"\nval F1 terbaik {best_f1:.4f} | ukuran zip {os.path.getsize('indobert_checkpoint.zip')/1e6:.0f} MB")
files.download("indobert_checkpoint.zip")
print("Ekstrak ke models/indobert/ lalu restart API. /model-info harus menunjukkan indobert: true")
