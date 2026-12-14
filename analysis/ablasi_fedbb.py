"""Ablasi FedBB: FedAvg, FedBB (utama), FedBB (PNB saja), FedBB (CBR saja), seed 67-69.

    python analysis/ablasi_fedbb.py [results/runs]     # keluaran ke results/summary/ablasi/ (atau SUMMARY_OUT/ablasi)

Varian (label sama dengan analysis/common.method_label dan _analysis_label di dasbor):
  fedbb-pnb-saja  strategy fedbb, alpha 0,   PNB aktif   (BCE berbobot, agregasi setara FedAvg)
  fedbb-cbr-saja  strategy fedbb, alpha 0,5, PNB mati    (BCE biasa, agregasi CBR)
Run varian harus memenuhi aturan run utama yang lain (selesai, cinc2020-24, lebar 64, 30 round, seed 67-69,
tanpa smoke/tag/fraksi). FedAvg dan FedBB utama diambil dengan cm.load_main_runs, jadi run-nya SAMA dengan
Bab 5. Satu run per (varian, seed): pilihan "<label>|<seed>" di results/analysis_selection.json bila ada,
selain itu yang terbaru.

Round terbaik = Macro-F1 validasi global tertinggi; metrik uji dilaporkan pada round itu (bab5._per_run).
Uji t berpasangan per seed dan IK95% memakai cm.paired, sama dengan Tabel 5.1.

Keluaran di results/summary/ablasi/:
  tabel_ablasi_global.csv      per konfigurasi: Macro-F1 / AUROC / Macro-F1 threshold per kelas (rata-rata ± SD),
                               kurva validasi (round 1, terbaik + round-nya, round pertama >= 90% terbaik),
                               detik per round dan MiB unggah per round
  tabel_ablasi_uji.csv         uji t berpasangan: PNB saja vs FedAvg, CBR saja vs FedAvg, FedBB vs PNB saja,
                               FedBB vs CBR saja (selisih, IK95%, p) untuk ketiga metrik
  tabel_ablasi_per_client.csv  Macro-F1 (dan AUROC) uji per client
  f1_per_kelas_ablasi.csv      F1 uji per kelas dan 5 kelas paling naik/turun tiap konfigurasi vs FedAvg
  ringkasan_ablasi.txt         seluruh keluaran terminal
  gambar_ablasi.png            titik Macro-F1 uji (rata-rata ± SD) global dan per client, empat konfigurasi
  runs/<run_id>.json           salinan metrics.json run varian yang dipakai (isi folder dibuat ulang)
Seed yang belum lengkap hanya memberi peringatan. Hanya membaca results/runs; aman dijalankan berulang kali.
"""
import io
import json
import math
import os
import shutil
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
from bab5 import METRICS, _ci_text, _mean_curve, _nan, _per_run, _pm  # noqa: E402

CONFIGS = ["fedavg", "fedbb", "fedbb-pnb-saja", "fedbb-cbr-saja"]
LABEL = {"fedavg": "FedAvg", "fedbb": "FedBB", "fedbb-pnb-saja": "FedBB (PNB saja)", "fedbb-cbr-saja": "FedBB (CBR saja)"}
VARIANTS = {"fedbb-pnb-saja": {"alpha": 0.0, "use_pnb": True}, "fedbb-cbr-saja": {"alpha": 0.5, "use_pnb": False}}
SHORT = {"f1": "F1", "auroc": "AUROC", "f1_tuned": "F1-thr"}
PAIRS = [("fedbb-pnb-saja", "fedavg"), ("fedbb-cbr-saja", "fedavg"), ("fedbb", "fedbb-pnb-saja"), ("fedbb", "fedbb-cbr-saja")]
STYLE = {"fedavg": cm.METHOD_STYLE["fedavg"], "fedbb": cm.METHOD_STYLE["fedbb"],
         "fedbb-pnb-saja": {"color": "#f47230", "marker": "s"}, "fedbb-cbr-saja": {"color": "#00b894", "marker": "^"}}


def _variant_of(run):
    """Label varian bila run adalah ablasi FedBB yang sah (selain itu None)."""
    lab = cm.method_label(run)
    want = VARIANTS.get(lab)
    if not want:
        return None
    cfg = run.get("config", {})
    if float(cfg.get("alpha", 0.5)) != want["alpha"] or bool(cfg.get("use_pnb", True)) != want["use_pnb"]:
        return None
    return lab


def load_ablation_runs(runs_dir, sel):
    """{varian: {seed: run}}: aturan run utama kecuali syarat 'bukan varian FedBB'."""
    cands = defaultdict(list)
    for r in cm.load_runs(runs_dir):
        lab = _variant_of(r)
        if not lab or cm.exclusion_reason(r) != "varian/ablasi FedBB":
            continue   # exclusion_reason memeriksa status/skema/lebar/round/smoke/fraksi/seed sebelum syarat varian
        if not cm.scored_rounds(r):
            continue
        cands[(lab, int(r["config"]["seed"]))].append(r)
    by = defaultdict(dict)
    for (lab, seed), rs in cands.items():
        rs.sort(key=lambda r: r.get("started_at") or 0)
        want = sel.get(f"{lab}|{seed}")
        if want == "none":
            continue
        pinned = [r for r in rs if r["run_id"] == want]
        by[lab][seed] = pinned[0] if pinned else rs[-1]
    return {k: dict(sorted(v.items())) for k, v in by.items()}


def _curve_stats(seed_runs):
    curve = _mean_curve(seed_runs)
    if not curve:
        return float("nan"), None, float("nan"), None
    rr = sorted(curve)
    best_r = max(rr, key=lambda k: curve[k])
    r90 = next((k for k in rr if curve[k] >= 0.9 * curve[best_r]), None)
    return curve.get(1, float("nan")), best_r, curve[best_r], r90


def run(runs_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    main, sel = cm.load_main_runs(runs_dir)
    abl = load_ablation_runs(runs_dir, sel)
    raw = {"fedavg": main.get("fedavg", {}), "fedbb": main.get("fedbb", {}), **abl}
    R = {c: {s: _per_run(r) for s, r in raw.get(c, {}).items()} for c in CONFIGS}
    configs = [c for c in CONFIGS if R[c]]

    # salinan metrics.json run varian
    rdir = out_dir / "runs"
    if rdir.exists():
        shutil.rmtree(rdir)
    rdir.mkdir(parents=True)
    for lab in VARIANTS:
        for r in raw.get(lab, {}).values():
            shutil.copy2(Path(r["_dir"]) / "metrics.json", rdir / f"{r['run_id']}.json")

    print("Ablasi FedBB: run terpilih")
    for c in CONFIGS:
        print(f"  {LABEL[c]:17s} " + (", ".join(f"{s}:{v['run_id']}" for s, v in R[c].items()) or "belum ada"))
    kurang = [f"{LABEL[c]} ({len(R[c])}/3 seed)" for c in CONFIGS if len(R[c]) < len(cm.MAIN_SEEDS)]
    if kurang:
        print("⚠️ Belum lengkap: " + ", ".join(kurang) + ". Tabel memakai seed yang ada; uji berpasangan butuh >= 2 seed sama.")
    if not configs:
        print("Belum ada run; tabel ablasi tidak dibuat.")
        return {}
    files = {}

    # ---------- a, e, f: tabel global per konfigurasi ----------
    rows = []
    for c in configs:
        v = R[c]
        r = {"konfigurasi": c, "label": LABEL[c], "n_seed": len(v), "seed": ";".join(map(str, v)),
             "round_terbaik": ";".join(str(x["best_round"]) for x in v.values())}
        for key, _, _ in METRICS:
            r[f"{key}_mean"], r[f"{key}_sd"], _ = cm.mean_sd([x[key] for x in v.values()])
        r["f1_val_round_1"], r["kurva_round_terbaik"], r["f1_val_terbaik"], r["round_90persen"] = _curve_stats(v)
        r["detik_per_round_mean"], r["detik_per_round_sd"], _ = cm.mean_sd([x["sec_round"] for x in v.values()])
        r["unggah_mib_per_round_mean"], r["unggah_mib_per_round_sd"], _ = cm.mean_sd([x["up"] for x in v.values()])
        rows.append(r)
    cols = ["konfigurasi", "label", "n_seed", "seed", "round_terbaik"]
    for key, _, _ in METRICS:
        cols += [f"{key}_mean", f"{key}_sd"]
    cols += ["f1_val_round_1", "kurva_round_terbaik", "f1_val_terbaik", "round_90persen",
             "detik_per_round_mean", "detik_per_round_sd", "unggah_mib_per_round_mean", "unggah_mib_per_round_sd"]
    text = {f"{key}_teks": (lambda r, k=key: _pm(r[f"{k}_mean"], r[f"{k}_sd"])) for key, _, _ in METRICS}
    text.update({"f1_val_round_1_teks": lambda r: cm.fmt_id(r["f1_val_round_1"]),
                 "f1_val_terbaik_teks": lambda r: cm.fmt_id(r["f1_val_terbaik"]),
                 "detik_per_round_teks": lambda r: cm.fmt_ms(r["detik_per_round_mean"], r["detik_per_round_sd"], 1),
                 "unggah_mib_per_round_teks": lambda r: cm.fmt_ms(r["unggah_mib_per_round_mean"], r["unggah_mib_per_round_sd"], 2)})
    files["global"] = cm.write_csv(out_dir / "tabel_ablasi_global.csv", rows, cols, text)
    print("\n(a) Global (rata-rata ± SD antar seed, metrik uji pada round terbaik):")
    for r in rows:
        print(f"  {r['label']:17s} F1 {text['f1_teks'](r):17s} AUROC {text['auroc_teks'](r):17s} F1-thr {text['f1_tuned_teks'](r)}")

    # ---------- b: uji t berpasangan ----------
    urows = []
    for a, b in PAIRS:
        if not (R[a] and R[b]):
            print(f"⚠️ {LABEL[a]} vs {LABEL[b]}: dilewati (salah satu belum ada run)")
            continue
        r = {"konfigurasi": a, "pembanding": b, "label": f"{LABEL[a]} vs {LABEL[b]}"}
        for key, _, _ in METRICS:
            n, d, lo, hi, p = cm.paired({s: x[key] for s, x in R[a].items()}, {s: x[key] for s, x in R[b].items()})
            r.update({f"{key}_n_pasangan": n, f"{key}_selisih": d, f"{key}_ik95_bawah": lo, f"{key}_ik95_atas": hi, f"{key}_p": p})
        urows.append(r)
    cols = ["konfigurasi", "pembanding", "label"]
    utext = {}
    for key, _, _ in METRICS:
        cols += [f"{key}_n_pasangan", f"{key}_selisih", f"{key}_ik95_bawah", f"{key}_ik95_atas", f"{key}_p"]
        utext[f"{key}_selisih_teks"] = (lambda r, k=key: _ci_text(_nan(r[f"{k}_selisih"]), _nan(r[f"{k}_ik95_bawah"]), _nan(r[f"{k}_ik95_atas"])))
        utext[f"{key}_p_teks"] = (lambda r, k=key: cm.fmt_id(_nan(r[f"{k}_p"])))
    files["uji"] = cm.write_csv(out_dir / "tabel_ablasi_uji.csv", urows, cols, utext)
    print("\n(b) Uji t berpasangan per seed (selisih, IK95%, p):")
    for r in urows:
        print(f"  {r['label']:36s} " + " | ".join(
            f"{SHORT[k]} {utext[f'{k}_selisih_teks'](r)}, p={utext[f'{k}_p_teks'](r)} (n={r[f'{k}_n_pasangan']})"
            for k, _, _ in METRICS))

    # ---------- c: per client ----------
    prows = []
    for c in configs:
        for cl in cm.CLIENTS:
            f1 = cm.mean_sd([x["clients"].get(cl, {}).get("f1") for x in R[c].values()])
            au = cm.mean_sd([x["clients"].get(cl, {}).get("auroc") for x in R[c].values()])
            prows.append({"konfigurasi": c, "label": LABEL[c], "client": cl, "n_seed": f1[2],
                          "f1_mean": f1[0], "f1_sd": f1[1], "auroc_mean": au[0], "auroc_sd": au[1]})
    files["client"] = cm.write_csv(out_dir / "tabel_ablasi_per_client.csv", prows,
                                   ["konfigurasi", "label", "client", "n_seed", "f1_mean", "f1_sd", "auroc_mean", "auroc_sd"],
                                   {"f1_teks": lambda r: _pm(r["f1_mean"], r["f1_sd"]),
                                    "auroc_teks": lambda r: _pm(r["auroc_mean"], r["auroc_sd"])})
    print("\n(c) Macro-F1 uji per client (rata-rata ± SD):")
    for c in configs:
        cells = [r for r in prows if r["konfigurasi"] == c]
        print(f"  {LABEL[c]:17s} " + " | ".join(f"{cm.CLIENT_LABEL[r['client']]} {_pm(r['f1_mean'], r['f1_sd'])}" for r in cells))

    # ---------- d: F1 per kelas (cara sama dengan bab5: rata-rata antar client, lalu antar seed) ----------
    from src.preprocessing.dataset import DIAGNOSTIC_CLASSES as C
    per = {}
    for c in configs:
        per[c] = {}
        for k in C:
            seed_vals = []
            for x in R[c].values():
                cv = [x["clients"][cl]["per_class"].get(k) for cl in x["clients"]]
                cv = [y for y in cv if y is not None]
                if cv:
                    seed_vals.append(sum(cv) / len(cv))
            per[c][k] = (cm.mean_sd(seed_vals)[0], len(seed_vals))
    krows = []
    for c in configs:
        diffs = {}
        for k in C:
            f, n = per[c][k]
            d = f - per["fedavg"][k][0] if "fedavg" in per and c != "fedavg" else float("nan")
            if not math.isnan(d):
                diffs[k] = d
            krows.append({"konfigurasi": c, "label": LABEL[c], "kelas": k, "n_seed": n, "f1_uji": f,
                          "selisih_vs_fedavg": d, "tanda": ""})
        up_ = sorted(diffs, key=lambda k: -diffs[k])[:5]
        down_ = sorted(diffs, key=lambda k: diffs[k])[:5]
        for r in krows:
            if r["konfigurasi"] == c and r["kelas"] in up_ and diffs[r["kelas"]] > 0:
                r["tanda"] = f"naik-{up_.index(r['kelas']) + 1}"
            elif r["konfigurasi"] == c and r["kelas"] in down_ and diffs[r["kelas"]] < 0:
                r["tanda"] = f"turun-{down_.index(r['kelas']) + 1}"
    files["kelas"] = cm.write_csv(out_dir / "f1_per_kelas_ablasi.csv", krows,
                                  ["konfigurasi", "label", "kelas", "n_seed", "f1_uji", "selisih_vs_fedavg", "tanda"],
                                  {"f1_uji_teks": lambda r: cm.fmt_id(r["f1_uji"]),
                                   "selisih_teks": lambda r: cm.fmt_id(r["selisih_vs_fedavg"], signed=True)})
    print("\n(d) F1 per kelas: 5 kelas paling naik / turun vs FedAvg:")
    for c in configs:
        if c == "fedavg":
            continue
        mr = sorted([r for r in krows if r["konfigurasi"] == c and r["tanda"]], key=lambda r: r["tanda"])
        naik = [f"{r['kelas']} {cm.fmt_id(r['selisih_vs_fedavg'], signed=True)}" for r in mr if r["tanda"].startswith("naik")]
        turun = [f"{r['kelas']} {cm.fmt_id(r['selisih_vs_fedavg'], signed=True)}" for r in mr if r["tanda"].startswith("turun")]
        print(f"  {LABEL[c]:17s} naik: {', '.join(naik) or '-'} | turun: {', '.join(turun) or '-'}")

    print("\n(e) Kurva Macro-F1 validasi (rata-rata seed):")
    for r in rows:
        print(f"  {r['label']:17s} r1 {cm.fmt_id(r['f1_val_round_1'])} | terbaik {cm.fmt_id(r['f1_val_terbaik'])} "
              f"di round {r['kurva_round_terbaik']} | 90% di round {r['round_90persen']}")
    print("\n(f) Waktu dan komunikasi per round:")
    for r in rows:
        print(f"  {r['label']:17s} {text['detik_per_round_teks'](r)} detik/round | unggah {text['unggah_mib_per_round_teks'](r)} MiB/round")

    files["gambar"] = _figure(out_dir, configs, R)
    print(f"\n{sum(len(raw.get(lab, {})) for lab in VARIANTS)} metrics.json run varian disalin ke {rdir}")
    print("File: " + ", ".join(p.name for p in files.values()))
    return files


def _figure(out_dir, configs, R):
    """Titik rata-rata ± SD Macro-F1 uji: global dan tiga client, empat konfigurasi berdampingan."""
    plt = cm.setup_matplotlib()
    from matplotlib.lines import Line2D
    groups = [("global", "Model global")] + [(cl, cm.CLIENT_LABEL[cl]) for cl in cm.CLIENTS]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    off = np.linspace(-0.27, 0.27, len(CONFIGS))
    lo, hi = [], []
    for i, c in enumerate(CONFIGS):
        if c not in configs:
            continue
        st = STYLE[c]
        for g, (key, _) in enumerate(groups):
            vals = [x["f1"] if key == "global" else x["clients"].get(key, {}).get("f1") for x in R[c].values()]
            m, sd, n = cm.mean_sd(vals)
            if n == 0:
                continue
            x = g + off[i]
            ax.scatter([x] * n, [v for v in vals if v is not None], s=14, color=st["color"], alpha=0.35,
                       marker=st["marker"], linewidths=0, zorder=2)   # tiap seed
            ax.errorbar(x, m, yerr=0 if math.isnan(sd) else sd, fmt=st["marker"], ms=7, color=st["color"],
                        mec="white", mew=1.0, ecolor="#262626", elinewidth=1.0, capsize=3, zorder=3)
            lo.append(m - (0 if math.isnan(sd) else sd))
            hi.append(max([m + (0 if math.isnan(sd) else sd)] + [v for v in vals if v is not None]))
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[1] for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel("Macro-F1 uji")
    ax.grid(axis="x", visible=False)
    if lo:
        ax.set_ylim(max(0.0, math.floor(min(lo) * 20) / 20), max(hi) + 0.01)   # ruang atas agar titik tidak terpotong
    from matplotlib.ticker import MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))   # kelipatan 0,02/0,05: 2 desimal pas
    cm.comma_axis(ax, "y", 2)
    handles = [Line2D([], [], color=STYLE[c]["color"], marker=STYLE[c]["marker"], ls="", ms=7, mec="white") for c in configs]
    cm.legend_above(ax, handles, [LABEL[c] for c in configs], ncol=len(configs))
    ax.text(1.0, -0.2, "Titik besar = rata-rata, garis = ± SD antar seed, titik kecil = tiap seed",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=cm.TEXT_SECONDARY)
    fig.tight_layout()
    path = out_dir / "gambar_ablasi.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    runs_dir = Path(sys.argv[1] if len(sys.argv) > 1 else cm.ROOT / "results" / "runs")
    out_dir = Path(os.environ.get("SUMMARY_OUT") or runs_dir.parent / "summary") / "ablasi"
    buf = io.StringIO()

    class _Both(io.TextIOBase):
        def write(self, s):
            buf.write(s)
            return sys.__stdout__.write(s)

    with redirect_stdout(_Both()):
        run(runs_dir, out_dir)
    if out_dir.exists():
        (out_dir / "ringkasan_ablasi.txt").write_text(buf.getvalue(), encoding="utf-8")
        print(f"Keluaran terminal disimpan: {out_dir / 'ringkasan_ablasi.txt'}")


if __name__ == "__main__":
    main()
