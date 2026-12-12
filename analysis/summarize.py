"""Ringkas semua run: python analysis/summarize.py results/runs

Round terbaik dipilih dari Macro-F1 VALIDASI; angka yang dilaporkan adalah metrik UJI pada round itu.
Perbandingan antar metode memakai t-test berpasangan per seed (+ CI 95% selisih rata-rata).

Bagian pertama keluaran = ringkasan lama (semua run completed). Bagian kedua = tabel Bab 5 dari RUN UTAMA saja
(aturan di analysis/common.py: seed 67-69, 30 round, lebar 64, cinc2020-24, tanpa run uji), ditulis ke
results/summary/ (atau folder SUMMARY_OUT):
  tabel_5_1_global.csv, tabel_5_2_per_client.csv, tabel_5_3_kurva.csv, tabel_5_5_waktu.csv,
  tabel_5_6_komunikasi.csv, f1_per_kelas.csv, ringkasan.txt (seluruh keluaran terminal).
Baseline terpusat/lokal dibaca dari results/baselines/ (src/baselines.py). Hanya membaca results/runs;
aman dijalankan berulang kali.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


class _Tee:
    """Salin semua print ke buffer agar bisa disimpan sebagai ringkasan.txt."""
    def __init__(self, stream):
        self.stream, self.buf = stream, []

    def write(self, s):
        self.buf.append(s)
        return self.stream.write(s)

    def flush(self):
        self.stream.flush()


_tee = _Tee(sys.stdout)
sys.stdout = _tee

runs_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "results/runs")
rows, skipped = [], 0
for f in sorted(runs_dir.glob("*/metrics.json")):
    m = json.load(open(f))
    if m.get("status") != "completed":
        continue
    cfg = m.get("config", {})
    if cfg.get("smoke") or cfg.get("tag") or cfg.get("train_fraction", 1) < 1 or cfg.get("eval_fraction", 1) < 1:
        continue   # run uji alur / uji konfigurasi, bukan hasil eksperimen utama
    if cfg.get("label_schema") != "cinc2020-24":
        continue   # run dengan skema label lama (27 kelas / pemetaan lama) tidak dibandingkan
    rounds = [r for r in m["rounds"]
              if r.get("global", {}).get("f1_macro") is not None
              and r["global"].get("test_f1_macro") is not None]
    if not rounds:
        skipped += 1   # run lama tanpa data uji
        continue
    best = max(rounds, key=lambda r: r["global"]["f1_macro"])   # dipilih dari VALIDASI
    label = m["strategy"] + ("-sgd" if cfg.get("optimizer") == "sgd" and m["strategy"] != "scaffold" else "")
    width = int(cfg.get("base_filters", 64))
    if m["strategy"] == "fedbb":   # varian ablasi FedBB
        if not cfg.get("use_pnb", True):
            label = "fedbb-cbr-saja"
        elif float(cfg.get("alpha", 0.5)) == 0.0:
            label = "fedbb-pnb-saja"
    if width != 64:
        label += f"-w{width}"   # lebar model lain = konfigurasi terpisah, tidak dirata-rata dengan 64
    durs = [r["duration"] for r in rounds if "duration" in r]
    rows.append({
        "method": label, "seed": cfg.get("seed"), "best_round": best["round"],
        "run_id": m.get("run_id", f.parent.name), "started_at": m.get("started_at") or 0,
        "test_f1": best["global"]["test_f1_macro"], "test_auroc": best["global"]["test_auroc"],
        "test_f1_tuned": best["global"].get("test_f1_macro_tuned"),
        "clients": {k: v.get("test_f1_macro") for k, v in best["clients"].items()},
        "sec_per_round": float(np.mean(durs)) if durs else float("nan"),
        "up_mib_round": float(np.mean([r.get("upload_mib_total", np.nan) for r in m["rounds"]])),
        "down_mib_round": float(np.mean([r.get("download_mib_total", np.nan) for r in m["rounds"]])),
    })
if skipped:
    print(f"(dilewati {skipped} run tanpa metrik uji)\n")

# Satu run per (metode, seed): pilihan dasbor (results/analysis_selection.json) bila ada, selain itu yang terbaru.
sel_file = runs_dir.parent / "analysis_selection.json"
sel = json.loads(sel_file.read_text()) if sel_file.exists() else {}
by = defaultdict(dict)
for r in sorted(rows, key=lambda r: r["started_at"]):
    want = sel.get(f"{r['method']}|{r['seed']}")
    if want == "none":
        continue
    cur = by[r["method"]].get(r["seed"])
    if want and cur is not None and cur["run_id"] == want:
        continue   # run yang dipin sudah terpilih, jangan ditimpa run yang lebih baru
    if want and r["run_id"] != want and any(x["run_id"] == want for x in rows):
        continue   # ada run yang dipin untuk sel ini; run lain diabaikan
    by[r["method"]][r["seed"]] = r
by = defaultdict(dict, {k: v for k, v in by.items() if v})
if sel:
    print(f"(pilihan run dari {sel_file.name}: {len(sel)} sel diatur manual)\n")


def ms(v):
    v = np.array(v, dtype=float)
    return f"{np.nanmean(v):.4f} ± {(np.nanstd(v, ddof=1) if len(v) > 1 else float('nan')):.4f}"


print("metode | n | test Macro-F1 (rata² ± SD) | test AUROC | F1 (threshold tuned) | detik/round | MiB unggah/round | MiB unduh/round")
for meth, runs in sorted(by.items()):
    v = list(runs.values())
    tuned = [x["test_f1_tuned"] for x in v if x["test_f1_tuned"] is not None]
    print(f"{meth} | {len(v)} | {ms([x['test_f1'] for x in v])} | {ms([x['test_auroc'] for x in v])} | "
          f"{ms(tuned) if tuned else '-'} | {np.mean([x['sec_per_round'] for x in v]):.1f} | "
          f"{np.mean([x['up_mib_round'] for x in v]):.2f} | {np.mean([x['down_mib_round'] for x in v]):.2f}")

print("\nTest Macro-F1 per client (rata² antar seed):")
for meth, runs in sorted(by.items()):
    ds = sorted({d for x in runs.values() for d in x["clients"]})
    print(f"{meth}: " + " | ".join(
        f"{d}={np.nanmean([x['clients'].get(d) if x['clients'].get(d) is not None else np.nan for x in runs.values()]):.4f}"
        for d in ds))


def compare(a, b):
    seeds = sorted(set(by[a]) & set(by[b]), key=lambda s: (s is None, s))
    if len(seeds) < 2:
        print(f"{a} vs {b}: seed berpasangan < 2, uji dilewati")
        return
    x = np.array([by[a][s]["test_f1"] for s in seeds])
    y = np.array([by[b][s]["test_f1"] for s in seeds])
    d = x - y
    t, p = stats.ttest_rel(x, y)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    print(f"{a} vs {b}: n={len(d)} selisih={d.mean():+.4f} "
          f"(CI95 {d.mean() - half:+.4f} s.d. {d.mean() + half:+.4f}), p={p:.4f}")


print("\nUji berpasangan (t-test, per seed):")
if "fedavg" in by:
    for meth in sorted(by):
        if meth not in ("fedavg", "fedavg-sgd", "scaffold"):
            compare(meth, "fedavg")
if "scaffold" in by and "fedavg-sgd" in by:
    compare("scaffold", "fedavg-sgd")   # pasangan yang adil untuk SCAFFOLD


# =====================================================================================
# Tabel Bab 5 (run utama saja) -> results/summary/
# =====================================================================================
import os  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
from bab5 import write_bab5_tables  # noqa: E402

out_dir = Path(os.environ.get("SUMMARY_OUT") or runs_dir.parent / "summary")
print("\n" + "=" * 78 + "\nTABEL BAB 5 (run utama: seed 67-69, 30 round, lebar 64, cinc2020-24)\n" + "=" * 78)
write_bab5_tables(runs_dir, out_dir, runs_dir.parent / "baselines")
sys.stdout = _tee.stream
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "ringkasan.txt").write_text("".join(_tee.buf), encoding="utf-8")
print(f"Keluaran terminal disimpan: {out_dir / 'ringkasan.txt'}")
