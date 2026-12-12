"""Penelusuran satu sampel uji Chapman dari sinyal mentah sampai prediksi model global FedBB.

Pilihan rekaman deterministik: rekaman UJI pertama (urutan file split seed 42) yang punya minimal 2 label
positif dan file mentahnya ditemukan. Prapemrosesan memakai src.preprocessing.filter.ECGPreprocessor
(parameter sama dengan preprocess_data.py), dan hasil akhirnya dicek terhadap tensor di file .pt.
Model: best.pt (round terbaik menurut Macro-F1 validasi) dari run FedBB seed 67. Threshold per kelas
dipilih dari data VALIDASI Chapman dengan grid yang sama dengan src/client.py.

Butuh di satu mesin: data mentah Chapman (.hea/.mat), chapman_preprocessed.pt, splits/chapman_split_seed42.json,
dan folder run (metrics.json + best.pt). Contoh di VM3 (best.pt disalin dulu dari VM1):
    python analysis/trace_sample.py --raw_dir /data/chapman --pt /data/chapman/chapman_preprocessed.pt \\
        --split_dir splits --run_dir /tmp/fedbb-run --threads 2
Atau biarkan skrip memilih run FedBB seed 67 sendiri dari results/runs (aturan analysis/common.py):
    python analysis/trace_sample.py --raw_dir ... --pt ... --runs_dir results/runs

Keluaran (results/summary/ atau --out_dir): gambar_trace.png, trace.csv, trace.txt. Hanya membaca data dan model.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402

CLIENT = "chapman"
LEAD_II = 1   # urutan lead standar: I, II, III, aVR, aVL, aVF, V1-V6


def pick_run(a):
    if a.run_dir:
        d = Path(a.run_dir)
        return d, json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    by, _ = cm.load_main_runs(a.runs_dir)
    run = by.get("fedbb", {}).get(67)
    if not run:
        raise SystemExit("❌ Run utama FedBB seed 67 belum ada di " + str(a.runs_dir))
    return Path(run["_dir"]), run


def read_raw(path):
    """Sinyal mentah (12, N) + fs + komentar header; cara baca sama dengan preprocess_data.process_single_record."""
    import wfdb
    sig, fs, comments = None, 500, []
    try:
        rec = wfdb.rdrecord(path)
        sig = rec.p_signal.T if rec.p_signal is not None else rec.d_signal.T.astype(np.float32)
        fs = int(rec.fs) if rec.fs else 500
        comments = rec.comments or []
    except Exception:
        from scipy.io import loadmat
        if os.path.exists(path + ".mat"):
            sig = loadmat(path + ".mat")["val"].astype(np.float32)
        if os.path.exists(path + ".hea"):
            with open(path + ".hea", encoding="utf-8", errors="ignore") as f:
                comments = [ln.strip() for ln in f if ln.startswith("#")]
    if sig is None:
        return None, fs, comments
    sig = np.nan_to_num(np.asarray(sig, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if sig.shape[0] < 12:
        pad = np.zeros((12, sig.shape[1]), dtype=np.float32)
        pad[:sig.shape[0]] = sig
        sig = pad
    return sig[:12], fs, comments


def dx_codes(comments):
    for c in comments:
        line = c.strip().lstrip("#").strip()
        if line.lower().startswith("dx"):
            return [t.strip() for t in line.partition(":")[2].replace(";", ",").split(",") if t.strip()]
    return []


def predict(model, X, bs=256):
    import torch
    out = []
    with torch.inference_mode():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(X[i:i + bs].float())).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_dir", required=True, help="folder data mentah Chapman (.hea/.mat)")
    ap.add_argument("--pt", required=True, help="chapman_preprocessed.pt")
    ap.add_argument("--split_dir", default="splits")
    ap.add_argument("--run_dir", help="folder run FedBB seed 67 (metrics.json + best.pt)")
    ap.add_argument("--runs_dir", default=str(cm.ROOT / "results" / "runs"))
    ap.add_argument("--out_dir", default=str(cm.SUMMARY_DIR))
    ap.add_argument("--threads", type=int, default=2, help="thread CPU (kecil agar tidak mengganggu run lain)")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(max(1, a.threads))
    from preprocess_data import discover_records
    from src.models.resnet1d import ResNet1D
    from src.preprocessing.dataset import DIAGNOSTIC_CLASSES as C, SNOMED_TO_CLASS
    from src.preprocessing.filter import ECGPreprocessor
    from src.splits import load_or_create_split, split_path

    run_dir, run = pick_run(a)
    cfg = run.get("config", {})
    if run.get("strategy") != "fedbb" or int(cfg.get("seed", -1)) != 67:
        print(f"⚠️ Run {run.get('run_id')} bukan FedBB seed 67 (strategi {run.get('strategy')}, seed {cfg.get('seed')}).")
    best = (run.get("models") or {}).get("best", {})
    if best.get("excludes_batchnorm"):
        raise SystemExit("❌ best.pt run ini tanpa BatchNorm (FedBN); pakai run FedBB.")

    sp = Path(split_path(CLIENT, a.split_dir, cm.SPLIT_SEED))
    if not sp.exists():
        raise SystemExit(f"❌ {sp} tidak ada (salin dari VM; jangan membuat split baru).")
    try:
        d = torch.load(a.pt, weights_only=False, mmap=True)
    except Exception:
        d = torch.load(a.pt, weights_only=False)
    idx = load_or_create_split(CLIENT, d["record_ids"], d["patient_ids"], out_dir=a.split_dir, seed=cm.SPLIT_SEED)
    labels = d["labels"]

    raw_paths = {}
    for p in discover_records(a.raw_dir):
        raw_paths.setdefault(os.path.basename(p), p)
    chosen = None
    for i in idx["test"]:   # urutan file split
        if int(labels[i].sum()) >= 2 and d["record_ids"][i] in raw_paths:
            chosen = i
            break
    if chosen is None:
        raise SystemExit("❌ Tidak ada rekaman uji dengan >= 2 label positif yang file mentahnya ditemukan.")
    rid = d["record_ids"][chosen]
    raw, fs, comments = read_raw(raw_paths[rid])
    if raw is None:
        raise SystemExit(f"❌ Sinyal mentah {rid} tidak bisa dibaca.")

    pre = ECGPreprocessor(orig_rate=500, target_rate=100, target_duration=10, lowcut=0.5, highcut=45.0,
                          norm_method="zscore")   # sama dengan preprocess_data.py
    step_b = pre.apply_resampling(pre.apply_filtering(raw.copy()), fs=fs)   # filter 0,5-45 Hz + resampling 100 Hz
    step_c = pre.process_record(raw.copy(), fs=fs)                          # + z-score + panjang 1000
    stored = d["signals"][chosen].float().numpy()
    max_diff = float(np.abs(step_c - stored).max())

    # Model global FedBB pada round terbaik
    model = ResNet1D(in_channels=12, num_classes=len(C), base_filters=int(cfg.get("base_filters", 64)))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False))
    model.eval()
    prob = predict(model, torch.from_numpy(stored)[None])[0]

    # Threshold per kelas dari VALIDASI Chapman (sama dengan evaluate() di src/client.py)
    from sklearn.metrics import f1_score
    vi = torch.as_tensor(idx["val"], dtype=torch.long)
    v_true = labels[vi].numpy().astype(np.int8)
    v_prob = predict(model, d["signals"][vi])
    grid = np.arange(0.05, 0.96, 0.05)
    thr = np.full(len(C), 0.5)
    for j in range(len(C)):
        if v_true[:, j].sum() > 0:
            thr[j] = grid[int(np.argmax([f1_score(v_true[:, j], v_prob[:, j] >= t, zero_division=0) for t in grid]))]

    y = labels[chosen].numpy().astype(int)
    rows = []
    for j, k in enumerate(C):
        p05, pt_ = int(prob[j] >= 0.5), int(prob[j] >= thr[j])
        rows.append({"kelas": k, "label": int(y[j]), "probabilitas": float(prob[j]), "prediksi_05": p05,
                     "benar_05": "benar" if p05 == y[j] else "salah", "threshold_kelas": float(thr[j]),
                     "prediksi_threshold_kelas": pt_, "benar_threshold_kelas": "benar" if pt_ == y[j] else "salah"})
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cm.write_csv(out_dir / "trace.csv", rows, list(rows[0]),
                 {"probabilitas_teks": lambda r: cm.fmt_id(r["probabilitas"]),
                  "threshold_kelas_teks": lambda r: cm.fmt_id(r["threshold_kelas"], 2)})

    codes = dx_codes(comments)
    pos = [k for k, v in zip(C, y) if v]
    lines = [
        f"Rekaman            : {rid} (client {CLIENT}, bagian uji, urutan ke-{idx['test'].index(chosen) + 1} di file split)",
        f"Kode diagnosis asli: {', '.join(codes) or '-'}",
        "  pemetaan         : " + ", ".join(f"{c} -> {SNOMED_TO_CLASS.get(c, 'di luar 24 kelas')}" for c in codes),
        f"Label 24 kelas     : {', '.join(pos)} (multi-hot: {''.join(map(str, y))})",
        f"Sinyal mentah      : {raw.shape[1]} titik @ {fs} Hz; setelah prapemrosesan: {tuple(step_c.shape)}",
        f"Cek ulang          : selisih maks. dengan tensor di .pt = {max_diff:.2e}"
        + (" (sama)" if max_diff < 1e-4 else " (BERBEDA, periksa parameter prapemrosesan)"),
        f"Model              : {run.get('run_id')} best.pt, round {best.get('round')} (Macro-F1 validasi {cm.fmt_id(best.get('f1_macro'))})",
        "",
        f"{'kelas':7s} {'label':>5s} {'prob':>7s} {'thr0,5':>7s} {'thr kelas':>10s} {'pred':>5s}",
    ]
    for r in rows:
        if r["label"] or r["prediksi_05"] or r["prediksi_threshold_kelas"]:
            lines.append(f"{r['kelas']:7s} {r['label']:5d} {cm.fmt_id(r['probabilitas']):>7s} "
                         f"{r['prediksi_05']:3d} {r['benar_05']:5s} {cm.fmt_id(r['threshold_kelas'], 2):>5s} "
                         f"{r['prediksi_threshold_kelas']:3d} {r['benar_threshold_kelas']}")
    lines.append(f"\nBenar pada threshold 0,5: {sum(r['benar_05'] == 'benar' for r in rows)}/24 kelas; "
                 f"threshold per kelas: {sum(r['benar_threshold_kelas'] == 'benar' for r in rows)}/24 kelas")
    txt = "\n".join(lines)
    (out_dir / "trace.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)

    # Gambar: lead II pada tiga tahap
    plt = cm.setup_matplotlib()
    fig, axes = plt.subplots(3, 1, figsize=(7.4, 5.6), sharex=True)
    panels = [(raw[LEAD_II], fs, f"Mentah, {fs} Hz (mV)"), (step_b[LEAD_II], 100, "Filter + 100 Hz (mV)"),
              (step_c[LEAD_II], 100, "Z-score, 1000 titik")]
    for ax, (s, f, ylab), lab in zip(axes, panels, ("(a)", "(b)", "(c)")):
        ax.plot(np.arange(len(s)) / f, s, color=cm.GLOBAL_STYLE["color"], lw=0.9)
        ax.set_ylabel(ylab)
        cm.comma_axis(ax, "y")
        ax.text(0.0, 1.03, lab, transform=ax.transAxes, ha="left", va="bottom", fontsize=10, fontweight="bold")
    axes[-1].set_xlabel("Waktu (detik)")
    cm.comma_axis(axes[-1], "x")
    fig.tight_layout(h_pad=1.2)
    fig.savefig(out_dir / "gambar_trace.png")
    plt.close(fig)
    print(f"\nFile: {out_dir / 'gambar_trace.png'}, trace.csv, trace.txt")


if __name__ == "__main__":
    main()
