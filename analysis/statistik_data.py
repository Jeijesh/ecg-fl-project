"""Statistik data untuk Tabel 4.3, 4.4, 4.6, Gambar A.1, bobot CBR, dan batas bawah sepele.

Semua angka dihitung dari data/<client>_preprocessed.pt dan file split seed 42 yang SUDAH ADA
(src.splits.load_or_create_split; skrip ini menolak jalan bila file split belum ada, agar tidak
membuat split baru). Hanya membaca data; tidak menulis apa pun selain results/summary/.

Dua langkah, karena tiap VM klien hanya punya dataset-nya sendiri:
  1. Ringkasan per client -> results/summary/statistik/<client>.json (hanya hitungan, tanpa data pasien)
  2. Gabungan ketiga ringkasan -> CSV + PNG di results/summary/

Semua data di satu mesin (Colab/laptop):
    python analysis/statistik_data.py --data_dir data --split_dir splits
Di VM klien (satu client; jalankan di tiap VM, lalu kumpulkan ketiga JSON ke satu mesin):
    python analysis/statistik_data.py --clients chapman --data_dir /data/chapman --split_dir splits
Hanya menggabungkan JSON yang sudah ada (tanpa data, mis. di laptop):
    python analysis/statistik_data.py --combine

Keluaran (results/summary/):
  tabel_4_3_jumlah_data.csv, jumlah_split.csv, proporsi_kelas.csv, gambar_A1_histogram.png,
  bobot_cbr.csv, baseline_sepele.csv. Bisa dijalankan ulang; file lama ditimpa dengan hasil yang sama.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLIENTS, CLIENT_LABEL, CLIENT_STYLE, LABEL_SCHEMA, SPLIT_SEED, SUMMARY_DIR,  # noqa: E402
                    comma_axis, fmt_id, legend_above, setup_matplotlib, write_csv)

FEDBB_ALPHA = 0.5
PARTIAL_DIR = SUMMARY_DIR / "statistik"


# ---------- langkah 1: ringkasan per client ----------
def find_pt(data_dir, client):
    for p in (Path(data_dir) / f"{client}_preprocessed.pt", Path(data_dir) / client / f"{client}_preprocessed.pt"):
        if p.exists():
            return p
    return None


def summarize_client(client, pt_path, split_dir):
    import torch
    from src.preprocessing.dataset import DIAGNOSTIC_CLASSES
    from src.splits import load_or_create_split, split_path

    sp = Path(split_path(client, str(split_dir), SPLIT_SEED))
    if not sp.exists():
        raise SystemExit(f"❌ File split {sp} tidak ada. Salin dari VM (jangan membuat split baru).")
    try:   # mmap: tensor sinyal tidak perlu dimuat seluruhnya ke RAM
        d = torch.load(pt_path, weights_only=False, mmap=True)
    except Exception:
        d = torch.load(pt_path, weights_only=False)
    if d.get("label_schema") != LABEL_SCHEMA:
        raise SystemExit(f"❌ {pt_path}: label_schema {d.get('label_schema')}, seharusnya {LABEL_SCHEMA}")
    labels = d["labels"].float()
    idx = load_or_create_split(client, d["record_ids"], d["patient_ids"], out_dir=str(split_dir), seed=SPLIT_SEED)
    parts = {}
    for k in ("train", "val", "test"):
        lab = labels[torch.as_tensor(idx[k], dtype=torch.long)]
        parts[k] = {"n": int(lab.shape[0]), "pos": lab.sum(dim=0).int().tolist(),
                    "n_patients": len({d["patient_ids"][i] for i in idx[k]})}
    # Skor keseimbangan CBR, rumus PERSIS src/client.py (torch.std = simpangan baku sampel, ddof=1)
    counts = labels[torch.as_tensor(idx["train"], dtype=torch.long)].sum(dim=0)
    balance = float(1.0 / (1.0 + counts.std() / (counts.mean() + 1e-8)))
    return {
        "client": client, "classes": list(DIAGNOSTIC_CLASSES), "label_schema": LABEL_SCHEMA,
        "n": int(labels.shape[0]), "shape": list(d["signals"].shape), "pos": labels.sum(dim=0).int().tolist(),
        "n_patients": len(set(d["patient_ids"])), "split_seed": SPLIT_SEED, "split_file": sp.name,
        "splits": parts, "balance_score": balance, "source": Path(pt_path).name,
    }


# ---------- langkah 2: gabungan ----------
def entropy(p):
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log(p) + (1 - p) * math.log(1 - p))


def wavg(vals, ws):
    tw = sum(ws)
    return sum(v * w for v, w in zip(vals, ws)) / tw if tw else float("nan")


def combine(stats, out_dir, make_png=True):
    C = stats[CLIENTS[0]]["classes"]
    out = {}

    # 1. jumlah data (Tabel 4.3)
    rows = [{"client": c, "dataset": CLIENT_LABEL[c], "n_sampel_valid": s["n"], "n_pasien": s["n_patients"],
             "bentuk_tensor": "(" + ", ".join(str(x) for x in s["shape"]) + ")"} for c, s in stats.items()]
    rows.append({"client": "total", "dataset": "Total", "n_sampel_valid": sum(s["n"] for s in stats.values()),
                 "n_pasien": sum(s["n_patients"] for s in stats.values()), "bentuk_tensor": ""})
    out["tabel_4_3"] = write_csv(out_dir / "tabel_4_3_jumlah_data.csv", rows,
                                 ["client", "dataset", "n_sampel_valid", "n_pasien", "bentuk_tensor"],
                                 {"n_sampel_valid_teks": lambda r: f"{r['n_sampel_valid']:,}".replace(",", ".")})

    # 2. jumlah split
    rows = []
    for c, s in stats.items():
        sp = s["splits"]
        r = {"client": c, "dataset": CLIENT_LABEL[c], "total": s["n"]}
        for k in ("train", "val", "test"):
            r[f"n_{k}"] = sp[k]["n"]
            r[f"persen_{k}"] = 100.0 * sp[k]["n"] / s["n"]
            r[f"pasien_{k}"] = sp[k]["n_patients"]
        rows.append(r)
    cols = ["client", "dataset", "n_train", "n_val", "n_test", "total", "persen_train", "persen_val", "persen_test",
            "pasien_train", "pasien_val", "pasien_test"]
    out["split"] = write_csv(out_dir / "jumlah_split.csv", rows, cols,
                             {f"persen_{k}_teks": (lambda r, k=k: fmt_id(r[f"persen_{k}"], 2)) for k in ("train", "val", "test")})

    # 3. proporsi kelas (% sampel yang positif kelas itu, terhadap jumlah SAMPEL client)
    rows = []
    for j, k in enumerate(C):
        r = {"kelas": k}
        empty = []
        for c, s in stats.items():
            r[f"n_{c}"] = s["pos"][j]
            r[f"persen_{c}"] = 100.0 * s["pos"][j] / s["n"]
            if s["pos"][j] == 0:
                empty.append(c)
        r["client_tanpa_sampel"] = ";".join(empty)
        rows.append(r)
    cols = ["kelas"] + [f"{p}_{c}" for c in stats for p in ("n", "persen")] + ["client_tanpa_sampel"]
    out["proporsi"] = write_csv(out_dir / "proporsi_kelas.csv", rows, cols,
                                {f"persen_{c}_teks": (lambda r, c=c: fmt_id(r[f"persen_{c}"], 4)) for c in stats})
    kosong = [(r["kelas"], r["client_tanpa_sampel"]) for r in rows if r["client_tanpa_sampel"]]

    # 5. bobot CBR (src/strategies/fedbb.py): k_b = n_latih/total, k_a = skor/sum(skor), w = (1-a)k_b + a k_a
    n_tr = {c: s["splits"]["train"]["n"] for c, s in stats.items()}
    score = {c: s["balance_score"] for c, s in stats.items()}
    tot_n, tot_s = sum(n_tr.values()), sum(score.values()) or 1.0
    rows = []
    for c in stats:
        kb, ka = n_tr[c] / tot_n, score[c] / tot_s
        rows.append({"client": c, "n_latih": n_tr[c], "bobot_fedavg": kb, "skor_keseimbangan": score[c],
                     "skor_dinormalisasi": ka, "alpha": FEDBB_ALPHA, "bobot_cbr": (1 - FEDBB_ALPHA) * kb + FEDBB_ALPHA * ka})
    s_cbr = sum(r["bobot_cbr"] for r in rows)
    for r in rows:
        r["bobot_cbr"] /= s_cbr   # normalisasi akhir seperti fedbb.py (jumlahnya sudah 1)
    cols = ["client", "n_latih", "bobot_fedavg", "skor_keseimbangan", "skor_dinormalisasi", "alpha", "bobot_cbr"]
    out["cbr"] = write_csv(out_dir / "bobot_cbr.csv", rows, cols,
                           {f"{k}_teks": (lambda r, k=k: fmt_id(r[k])) for k in cols[2:] if k != "alpha"})
    cbr_rows = rows

    # 6. batas bawah sepele
    rows = []
    for c, s in stats.items():
        te, va = s["splits"]["test"], s["splits"]["val"]
        p_te = [x / te["n"] for x in te["pos"]]
        p_va = [x / va["n"] for x in va["pos"]]
        f1s = [2 * p / (1 + p) for p in p_te if p > 0]   # F1 bila selalu memprediksi positif
        rows.append({"client": c, "n_uji": te["n"], "n_kelas_ada_di_uji": len(f1s),
                     "macro_f1_dasar_uji": sum(f1s) / len(f1s) if f1s else float("nan"),
                     "n_val": va["n"], "l0_val": sum(entropy(p) for p in p_va) / len(p_va)})
    rows.append({"client": "rata-rata terbobot", "n_uji": sum(r["n_uji"] for r in rows), "n_kelas_ada_di_uji": "",
                 "macro_f1_dasar_uji": wavg([r["macro_f1_dasar_uji"] for r in rows], [r["n_uji"] for r in rows]),
                 "n_val": sum(r["n_val"] for r in rows),
                 "l0_val": wavg([r["l0_val"] for r in rows], [r["n_val"] for r in rows])})
    cols = ["client", "n_uji", "n_kelas_ada_di_uji", "macro_f1_dasar_uji", "n_val", "l0_val"]
    out["sepele"] = write_csv(out_dir / "baseline_sepele.csv", rows, cols,
                              {"macro_f1_dasar_uji_teks": lambda r: fmt_id(r["macro_f1_dasar_uji"]),
                               "l0_val_teks": lambda r: fmt_id(r["l0_val"])})
    sepele = rows

    # 4. Gambar A.1
    if make_png:
        try:
            out["gambar"] = plot_histogram(stats, C, out_dir / "gambar_A1_histogram.png")
        except ImportError:
            print("⚠️ matplotlib tidak terpasang: gambar_A1_histogram.png dilewati (jalankan --combine di mesin lain).")

    # ringkasan terminal
    print("\n=== Ringkasan statistik data ===")
    for c, s in stats.items():
        sp = s["splits"]
        print(f"{CLIENT_LABEL[c]:17s} N={s['n']:6d}  bentuk={tuple(s['shape'])}  "
              f"latih/val/uji={sp['train']['n']}/{sp['val']['n']}/{sp['test']['n']}  "
              f"skor keseimbangan={fmt_id(s['balance_score'])}")
    print("Kelas tanpa sampel: " + ("; ".join(f"{k} ({w})" for k, w in kosong) or "tidak ada"))
    print("Bobot FedAvg / CBR: " + " | ".join(f"{r['client']} {fmt_id(r['bobot_fedavg'])} / {fmt_id(r['bobot_cbr'])}" for r in cbr_rows))
    print("Batas bawah sepele: " + " | ".join(f"{r['client']} F1={fmt_id(r['macro_f1_dasar_uji'])} L0={fmt_id(r['l0_val'])}" for r in sepele))
    print("File: " + ", ".join(p.name for p in out.values()))
    return out


def plot_histogram(stats, C, path):
    plt = setup_matplotlib()
    import numpy as np
    x = np.arange(len(C))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    for i, (c, s) in enumerate(stats.items()):
        pct = [100.0 * v / s["n"] for v in s["pos"]]
        ax.bar(x + (i - 1) * w, pct, width=w, color=CLIENT_STYLE[c]["color"], edgecolor="white",
               linewidth=0.4, label=f"{CLIENT_LABEL[c]} (n = {s['n']:,})".replace(",", "."))
    ax.set_xticks(x)
    ax.set_xticklabels(C, rotation=90)
    ax.set_xlim(-0.6, len(C) - 0.4)
    ax.set_ylabel("Sampel positif (%)")
    ax.set_xlabel("Kelas diagnosis")
    comma_axis(ax, "y")
    legend_above(ax, ncol=3)
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clients", nargs="+", choices=CLIENTS, default=CLIENTS)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split_dir", default="splits")
    ap.add_argument("--out_dir", default=str(SUMMARY_DIR))
    ap.add_argument("--combine", action="store_true", help="hanya gabungkan results/summary/statistik/*.json")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    part_dir = out_dir / "statistik"
    part_dir.mkdir(parents=True, exist_ok=True)

    if not a.combine:
        for c in a.clients:
            pt = find_pt(a.data_dir, c)
            if pt is None:
                print(f"⏭️  {c}: {c}_preprocessed.pt tidak ada di {a.data_dir}, dilewati")
                continue
            s = summarize_client(c, pt, a.split_dir)
            (part_dir / f"{c}.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
            print(f"✅ {c}: N={s['n']} -> {part_dir / (c + '.json')}")

    stats = {}
    for c in CLIENTS:
        f = part_dir / f"{c}.json"
        if f.exists():
            stats[c] = json.loads(f.read_text(encoding="utf-8"))
    missing = [c for c in CLIENTS if c not in stats]
    if missing:
        print(f"\nRingkasan belum lengkap (belum ada: {', '.join(missing)}). Jalankan di VM client itu, lalu kumpulkan "
              f"ketiga file {part_dir}/<client>.json dan jalankan --combine.")
        return
    combine(stats, out_dir)


if __name__ == "__main__":
    main()
