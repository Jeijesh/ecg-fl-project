"""Baseline terpusat (batas atas) dan lokal (batas bawah), di luar Flower.

Memakai file .pt dan file split yang sama dengan run FL. Tiga puluh round x 1 epoch lokal
setara 30 epoch. Contoh:
    python -m src.baselines --mode central --seed 67
    python -m src.baselines --mode local --client g12ec --seed 67
Semua seed dan mode sekaligus: bash run_baselines.sh

Epoch terbaik dipilih dari Macro-F1 VALIDASI. Selain Macro-F1 threshold 0,5, tiap epoch juga mencatat
"test_f1_tuned": threshold per kelas dipilih dari data validasi tiap client (grid 0,05-0,95, langkah 0,05,
sama dengan src/client.py), diterapkan ke data uji client itu, dirata-rata pada kelas yang punya positif
di data uji, lalu dibobot jumlah data uji antar client (sama dengan test_f1_macro_tuned run FL).
Epoch terbaik juga menyimpan "test_per_class_f1": F1 uji per kelas per client (threshold 0,5).
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

from src.metrics import multilabel_metrics
from src.models.resnet1d import ResNet1D, NUM_CLASSES, DEFAULT_BASE_FILTERS
from src.preprocessing.dataset import DIAGNOSTIC_CLASSES as C
from src.splits import load_or_create_split

CLIENTS = ["ptbxl", "chapman", "g12ec"]


def load_parts(name, data_dir="data", split_seed=42):
    d = torch.load(os.path.join(data_dir, f"{name}_preprocessed.pt"), weights_only=False)
    idx = load_or_create_split(name, d["record_ids"], d["patient_ids"], seed=split_seed)

    def take(k):
        t = torch.as_tensor(idx[k], dtype=torch.long)
        return d["signals"][t].float(), d["labels"][t].float()

    return {k: take(k) for k in ("train", "val", "test")}


DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict(model, X, Y, bs=512):
    model.eval()
    P = []
    with torch.inference_mode():
        for i in range(0, len(X), bs):
            P.append(torch.sigmoid(model(X[i:i + bs].to(DEV))).cpu())
    return Y.numpy(), torch.cat(P).numpy()


def per_class(y, p, thr=0.5):
    """Recall, F1, dan support per kelas pada threshold 0,5 (data uji gabungan)."""
    pred = p >= thr
    out = {}
    for j, c in enumerate(C):
        pos = int(y[:, j].sum())
        tp = int((pred[:, j] & (y[:, j] == 1)).sum())
        fp = int((pred[:, j] & (y[:, j] == 0)).sum())
        rec = tp / pos if pos else None
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = (2 * prec * rec / (prec + rec) if (prec + rec) else 0.0) if pos else None
        out[c] = {"support": pos, "recall": rec, "f1": f1}
    return out


THR_GRID = np.arange(0.05, 0.96, 0.05)   # sama dengan src/client.py


def tuned_f1(yv, pv, yt, pt):
    """Macro-F1 uji dengan threshold per kelas dari VALIDASI (identik dengan evaluate() di src/client.py)."""
    from sklearn.metrics import f1_score
    thr = np.full(pv.shape[1], 0.5)
    for j in range(pv.shape[1]):
        if yv[:, j].sum() > 0:
            scores = [f1_score(yv[:, j], pv[:, j] >= t, zero_division=0) for t in THR_GRID]
            thr[j] = THR_GRID[int(np.argmax(scores))]
    pred = (pt >= thr).astype(np.int8)
    sup = np.where(yt.sum(axis=0) > 0)[0]
    if not len(sup):
        return float("nan")
    return float(np.mean([f1_score(yt[:, j], pred[:, j], zero_division=0) for j in sup]))


def weighted(ms, ns, key):
    vals = [(m[key], n) for m, n in zip(ms, ns) if not np.isnan(m[key])]
    return float(np.average([v for v, _ in vals], weights=[n for _, n in vals])) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["central", "local"], required=True)
    ap.add_argument("--client", choices=CLIENTS)          # wajib untuk mode local
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--base_filters", type=int, default=DEFAULT_BASE_FILTERS)  # lebar ResNet1D (64/48/32/24/16)
    ap.add_argument("--batch_size", type=int, default=128)  # samakan dengan BATCH_SIZE run FL
    ap.add_argument("--data_dir", default="data")
    a = ap.parse_args()
    if a.mode == "local" and not a.client:
        ap.error("--client wajib untuk --mode local")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    parts = {c: load_parts(c, a.data_dir, a.split_seed) for c in CLIENTS}
    train_on = CLIENTS if a.mode == "central" else [a.client]
    Xtr = torch.cat([parts[c]["train"][0] for c in train_on])
    Ytr = torch.cat([parts[c]["train"][1] for c in train_on])
    evals = train_on  # central: ketiga client; local: client itu saja

    print(f"Perangkat: {DEV} | lebar ResNet1D: {a.base_filters}", flush=True)
    model = ResNet1D(in_channels=12, num_classes=NUM_CLASSES, base_filters=a.base_filters).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    crit = nn.BCEWithLogitsLoss()
    best, history = {"val_f1_macro": -1}, []
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr) - a.batch_size + 1, a.batch_size):
            b = perm[i:i + a.batch_size]
            opt.zero_grad()
            loss = crit(model(Xtr[b].to(DEV)), Ytr[b].to(DEV))
            loss.backward()
            opt.step()
        vp = [predict(model, *parts[c]["val"]) for c in evals]
        mv = [multilabel_metrics(y, p, C) for y, p in vp]
        tp = [predict(model, *parts[c]["test"]) for c in evals]
        mt = [multilabel_metrics(y, p, C) for y, p in tp]
        nv = [len(parts[c]["val"][0]) for c in evals]
        nt = [len(parts[c]["test"][0]) for c in evals]
        for m, (yv, pv), (yt, pt_) in zip(mt, vp, tp):   # threshold per kelas dari validasi client itu
            m["f1_tuned"] = tuned_f1(yv, pv, yt, pt_)
        row = {"epoch": ep,
               "val_f1_macro": weighted(mv, nv, "f1_macro"),
               "test_f1_macro": weighted(mt, nt, "f1_macro"),
               "test_auroc": weighted(mt, nt, "auroc"),
               "test_f1_tuned": weighted(mt, nt, "f1_tuned"),
               "per_client_test": {c: {"f1_macro": m["f1_macro"], "auroc": m["auroc"], "f1_tuned": m["f1_tuned"],
                                       "n_val": n_v, "n_test": n_t}
                                   for c, m, n_v, n_t in zip(evals, mt, nv, nt)},
               "per_class_test": per_class(np.concatenate([y for y, _ in tp]),
                                           np.concatenate([p for _, p in tp]))}
        # F1 uji per kelas per client (threshold 0,5; None bila kelas tidak punya positif di data uji client)
        per_class_f1 = {c: {k: (None if np.isnan(m[f"f1_c_{k}"]) else float(m[f"f1_c_{k}"])) for k in C}
                        for c, m in zip(evals, mt)}
        history.append(row)
        if row["val_f1_macro"] > best["val_f1_macro"]:   # epoch dipilih dari VALIDASI
            best = dict(row, test_per_class_f1=per_class_f1)
        print({k: v for k, v in row.items() if k != "per_class_test"}, flush=True)

    os.makedirs("results/baselines", exist_ok=True)
    tag = a.mode if a.mode == "central" else f"local-{a.client}"
    if a.base_filters != DEFAULT_BASE_FILTERS:
        tag += f"-w{a.base_filters}"
    out = f"results/baselines/{tag}-seed{a.seed}.json"
    with open(out, "w") as f:
        json.dump({"args": vars(a), "best": best, "history": history}, f, indent=2)
    print("Tersimpan:", out)


if __name__ == "__main__":
    main()
