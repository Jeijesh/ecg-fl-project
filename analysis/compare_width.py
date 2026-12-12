"""USANG: lebar model sudah ditetapkan base_filters=64. Skrip ini hanya disimpan agar hasil uji lebar
yang sudah ada bisa direproduksi; jangan dipakai untuk analisis utama.

Bandingkan lebar ResNet1D dari baseline terpusat: python analysis/compare_width.py [results/baselines]

Membaca central*-seed*.json hasil src/baselines.py. Untuk tiap lebar: rata-rata ± simpangan baku
Macro-F1 dan AUROC data uji (epoch dipilih dari validasi). Lebar kecil dibandingkan dengan 64 lewat
uji t berpasangan per seed dan aturan "dalam 1 SD dari lebar 64". Recall kelas langka dicek terpisah,
karena Macro-F1 rata-rata bisa terlihat aman walau kelas langka sudah hilang.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

print('⚠️ USANG: lebar model sudah ditetapkan 64; skrip ini hanya untuk mereproduksi uji lebar lama.', file=__import__('sys').stderr)
from scipy import stats

d = Path(sys.argv[1] if len(sys.argv) > 1 else "results/baselines")
runs = defaultdict(dict)   # lebar -> seed -> best
for f in sorted(d.glob("central*-seed*.json")):
    r = json.load(open(f))
    a, best = r["args"], r["best"]
    runs[int(a.get("base_filters", 64))][int(a["seed"])] = best
if 64 not in runs:
    sys.exit(f"Tidak ada run lebar 64 di {d}. Jalankan: python -m src.baselines --mode central --base_filters 64 --seed 42")

ms = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"))
print(f"{'lebar':>5} {'seed':>10} {'test Macro-F1':>18} {'test AUROC':>16} {'epoch terbaik':>14}")
for w in sorted(runs, reverse=True):
    s = runs[w]
    f1m, f1s = ms([b["test_f1_macro"] for b in s.values()])
    aum, aus = ms([b["test_auroc"] for b in s.values()])
    print(f"{w:>5} {','.join(map(str, sorted(s))):>10} {f1m:9.4f} ± {f1s:6.4f} {aum:8.4f} ± {aus:6.4f} "
          f"{str([s[k]['epoch'] for k in sorted(s)]):>14}")

ref = runs[64]
ref_m, ref_sd = ms([b["test_f1_macro"] for b in ref.values()])
print("\nBanding dengan lebar 64 (selisih = lebar kecil - 64):")
for w in sorted(runs, reverse=True):
    if w == 64:
        continue
    seeds = sorted(set(runs[w]) & set(ref))
    if not seeds:
        print(f"  lebar {w}: tidak ada seed yang sama dengan lebar 64")
        continue
    x = np.array([runs[w][s]["test_f1_macro"] for s in seeds])
    y = np.array([ref[s]["test_f1_macro"] for s in seeds])
    diff = x - y
    line = f"  lebar {w}: selisih rata-rata {diff.mean():+.4f} (seed {seeds})"
    if len(seeds) >= 2:
        t, p = stats.ttest_rel(x, y)
        half = stats.t.ppf(0.975, len(seeds) - 1) * diff.std(ddof=1) / np.sqrt(len(seeds))
        line += f" | t={t:.2f}, p={p:.3f}, CI95 [{diff.mean() - half:+.4f}, {diff.mean() + half:+.4f}]"
    within = abs(x.mean() - ref_m) <= ref_sd if not np.isnan(ref_sd) else None
    line += f" | dalam 1 SD lebar 64: {'YA' if within else ('TIDAK' if within is not None else 'butuh >= 2 seed')}"
    print(line)

# Recall kelas langka (data uji gabungan, threshold 0,5)
pc_ref = [b.get("per_class_test") for b in ref.values() if b.get("per_class_test")]
if pc_ref:
    support = {c: v["support"] for c, v in pc_ref[0].items()}
    rare = [c for c, n in sorted(support.items(), key=lambda kv: kv[1]) if n > 0][:8]
    print("\nRecall 8 kelas paling langka (rata-rata antar seed; threshold 0,5):")
    print(f"{'kelas':>7} {'support':>8} " + " ".join(f"{'lebar ' + str(w):>10}" for w in sorted(runs, reverse=True)))
    for c in rare:
        vals = []
        for w in sorted(runs, reverse=True):
            r = [b["per_class_test"][c]["recall"] for b in runs[w].values()
                 if b.get("per_class_test") and b["per_class_test"][c]["recall"] is not None]
            vals.append(f"{np.mean(r):10.3f}" if r else f"{'—':>10}")
        print(f"{c:>7} {support[c]:>8} " + " ".join(vals))
    print("Kelas dengan recall 0 di lebar kecil tetapi > 0 di lebar 64 = tanda kapasitas model tidak cukup.")
else:
    print("\n(Recall per kelas tidak ada: jalankan ulang baseline dengan kode terbaru.)")
