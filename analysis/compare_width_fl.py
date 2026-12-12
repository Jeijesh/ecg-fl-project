"""USANG: lebar model sudah ditetapkan base_filters=64. Skrip ini hanya disimpan agar hasil uji lebar
yang sudah ada bisa direproduksi; jangan dipakai untuk analisis utama.

Uji kesetaraan lebar ResNet1D dari run FL berlabel width-test.

    python analysis/compare_width_fl.py [results/runs] [--delta 0.02]

Untuk tiap run: round dipilih dari Macro-F1 VALIDASI, yang dibandingkan adalah Macro-F1 UJI pada round itu.
Lebar kecil dibandingkan dengan 64 secara berpasangan per seed: d = F1(64) - F1(lebar), IK90% dari uji t.
  SETARA          : -delta < batas bawah dan batas atas < delta (sama dengan dua uji satu sisi, alfa 5%)
  LEBIH BURUK     : batas bawah > delta
  BELUM BISA DISIMPULKAN : selain itu (tambah seed)
Delta harus ditetapkan sebelum melihat hasil.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

print('⚠️ USANG: lebar model sudah ditetapkan 64; skrip ini hanya untuk mereproduksi uji lebar lama.', file=__import__('sys').stderr)
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("runs_dir", nargs="?", default="results/runs")
ap.add_argument("--delta", type=float, default=0.02)
ap.add_argument("--tag", default="width-test")
ap.add_argument("--train_fraction", type=float, default=None, help="hanya run dengan fraksi ini (default: fraksi terbaru)")
a = ap.parse_args()

res = defaultdict(dict)   # lebar -> seed -> dict
files = sorted(Path(a.runs_dir).glob("*/metrics.json"), key=lambda p: p.stat().st_mtime)
cands = [(f, json.load(open(f))) for f in files]
cands = [(f, m) for f, m in cands if m.get("config", {}).get("tag") == a.tag]
frac = a.train_fraction if a.train_fraction is not None else (
    cands[-1][1]["config"].get("train_fraction", 1.0) if cands else 1.0)
print(f"Run width-test dengan train_fraction = {frac:g} (ganti dengan --train_fraction)\n")
for f, m in cands:
    c = m.get("config", {})
    if m.get("status") != "completed" or c.get("smoke") or c.get("train_fraction", 1.0) != frac:
        continue
    rounds = [r for r in m["rounds"] if (r.get("global") or {}).get("test_f1_macro") is not None]
    if not rounds:
        continue
    best = max(rounds, key=lambda r: r["global"]["f1_macro"])
    # F1 per kelas (rata-rata antar client yang punya positif untuk kelas itu)
    pc = defaultdict(list)
    for cl in best["clients"].values():
        for k, v in (cl.get("test_per_class_f1") or {}).items():
            pc[k].append(v)
    dur = [cl.get("train_duration") for r in m["rounds"] for cl in r["clients"].values() if cl.get("train_duration")]
    res[int(c.get("base_filters", 64))][int(c["seed"])] = {
        "f1": best["global"]["test_f1_macro"], "auroc": best["global"].get("test_auroc"),
        "round": best["round"], "per_class": {k: float(np.mean(v)) for k, v in pc.items()},
        "max_dur": max(dur) if dur else None, "up": best.get("upload_mib_total"),
    }

if 64 not in res:
    raise SystemExit("Belum ada run width-test lebar 64 yang selesai.")

print(f"{'lebar':>5} {'n':>2} {'test Macro-F1':>17} {'AUROC':>7} {'round terbaik':>14} {'detik/round*':>12} {'unggah MiB':>10}")
for w in sorted(res, reverse=True):
    v = list(res[w].values())
    f1 = np.array([x["f1"] for x in v])
    sd = f1.std(ddof=1) if len(f1) > 1 else float("nan")
    au = np.mean([x["auroc"] for x in v if x["auroc"] is not None])
    dur = np.mean([x["max_dur"] for x in v if x["max_dur"]])
    print(f"{w:>5} {len(v):>2} {f1.mean():8.4f} ± {sd:6.4f} {au:7.4f} {str([res[w][s]['round'] for s in sorted(res[w])]):>14} "
          f"{dur:12.0f} {np.mean([x['up'] or 0 for x in v]):10.1f}")
print("* durasi pelatihan client terlambat (biasanya Chapman), rata-rata per round\n")

print(f"Uji kesetaraan terhadap lebar 64, delta = {a.delta} (d = F1 64 - F1 lebar, IK90%):")
for w in sorted(res, reverse=True):
    if w == 64:
        continue
    seeds = sorted(set(res[w]) & set(res[64]))
    if len(seeds) < 2:
        print(f"  lebar {w}: seed berpasangan {seeds} < 2, belum bisa diuji")
        continue
    d = np.array([res[64][s]["f1"] - res[w][s]["f1"] for s in seeds])
    se = d.std(ddof=1) / np.sqrt(len(d))
    t = stats.t.ppf(0.95, len(d) - 1)
    lo, hi = d.mean() - t * se, d.mean() + t * se
    if -a.delta < lo and hi < a.delta:
        verdict = "SETARA: boleh dipakai"
    elif lo > a.delta:
        verdict = "LEBIH BURUK dari 64"
    elif hi < -a.delta:
        verdict = "LEBIH BAIK dari 64"
    else:
        verdict = "BELUM BISA DISIMPULKAN: tambah seed"
    print(f"  lebar {w:>2}: n={len(d)} selisih {d.mean():+.4f}, IK90% [{lo:+.4f}, {hi:+.4f}] -> {verdict}")

# Kelas yang hilang di lebar kecil
ref_pc = defaultdict(list)
for x in res[64].values():
    for k, v in x["per_class"].items():
        ref_pc[k].append(v)
ref_mean = {k: np.mean(v) for k, v in ref_pc.items()}
weak = [k for k, _ in sorted(ref_mean.items(), key=lambda kv: kv[1]) if ref_mean[k] > 0][:8]
print("\nF1 uji per kelas (8 kelas terlemah di lebar 64 yang masih > 0; rata-rata antar seed dan client):")
print(f"{'kelas':>7} " + " ".join(f"{'lebar ' + str(w):>9}" for w in sorted(res, reverse=True)))
for k in weak:
    row = []
    for w in sorted(res, reverse=True):
        vals = [x["per_class"].get(k) for x in res[w].values() if x["per_class"].get(k) is not None]
        row.append(f"{np.mean(vals):9.3f}" if vals else f"{'—':>9}")
    print(f"{k:>7} " + " ".join(row))
print("Kelas yang > 0 di lebar 64 tetapi 0 di lebar kecil = tanda kapasitas tidak cukup, walau Macro-F1 'setara'.")
