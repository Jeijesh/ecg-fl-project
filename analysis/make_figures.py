"""Gambar hasil Bab 5 dan Lampiran B dari run utama (aturan di analysis/common.py).

    python analysis/make_figures.py [results/runs]        # keluaran ke results/summary/ (atau SUMMARY_OUT)

Keluaran PNG 200 dpi:
  gambar_5_1.png   batang Macro-F1 uji (a) dan Macro-AUROC uji (b) per metode, error bar SD antar seed
  gambar_5_2.png   batang waktu rata-rata per round per metode, error bar SD
  gambar_B1.png    kurva Macro-F1 validasi global per round (rata-rata 3 seed, pita ± SD)
  gambar_B2.png    kurva Macro-AUROC validasi global
  gambar_B3.png    kurva validation loss global
  gambar_B4.png .. gambar_B10.png  satu per metode (urutan FedAvg, FedProx, SCAFFOLD, FedBN, FedBB, FedSOL,
                   FedAvg-SGD): (a) Macro-F1, (b) AUROC, (c) validation loss; model global + tiga client
Lingkaran penuh = round terbaik (Macro-F1 validasi tertinggi pada kurva rata-rata), dipakai juga di B2/B3
agar ketiga kurva menunjuk round yang sama. Tanpa judul di dalam gambar (judul ada di caption skripsi).
Hanya membaca results/runs; aman dijalankan berulang kali.
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
from bab5 import _per_run  # noqa: E402

FIG_W = 7.4   # lebar teks halaman skripsi (inci)
CURVE_METRICS = [("f1_macro", "Macro-F1 validasi"), ("auroc", "Macro-AUROC validasi"), ("val_loss", "Validation loss")]


def series(run, key, client=None):
    """{round: nilai} untuk metrik validasi global atau satu client."""
    out = {}
    for r in run.get("rounds", []):
        src = (r.get("clients") or {}).get(client) if client else r.get("global")
        if src and src.get(key) is not None:
            out[int(r["round"])] = float(src[key])
    return out


def mean_band(seed_runs, key, client=None):
    """Round yang ada di semua seed -> (rounds, mean, sd)."""
    ss = [series(r, key, client) for r in seed_runs.values()]
    ss = [s for s in ss if s]
    if not ss:
        return None
    rr = sorted(set.intersection(*[set(s) for s in ss]))
    if not rr:
        return None
    M = np.array([[s[k] for k in rr] for s in ss])
    sd = M.std(axis=0, ddof=1) if len(ss) > 1 else np.zeros(len(rr))
    return np.array(rr), M.mean(axis=0), sd


def best_round_of(seed_runs):
    b = mean_band(seed_runs, "f1_macro")
    return None if b is None else int(b[0][int(np.argmax(b[1]))])


def bar_panel(ax, methods, vals, ylabel, nd=None):
    x = np.arange(len(methods))
    means = [np.mean(v) if v else np.nan for v in vals]
    sds = [np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in vals]
    ax.bar(x, means, width=0.62, color=[cm.METHOD_STYLE[m]["color"] for m in methods], edgecolor="white", linewidth=0.6,
           yerr=sds, error_kw={"ecolor": "#262626", "elinewidth": 1.0, "capsize": 3, "capthick": 1.0})
    ax.set_xticks(x)
    ax.set_xticklabels([cm.METHOD_LABEL[m] for m in methods], rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    cm.comma_axis(ax, "y", nd)
    ax.set_ylim(bottom=0)   # batang selalu dari nol (panjang batang = nilai); selisih kecil dilaporkan di tabel


def panel_label(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold")


def main():
    runs_dir = Path(sys.argv[1] if len(sys.argv) > 1 else cm.ROOT / "results" / "runs")
    out_dir = Path(os.environ.get("SUMMARY_OUT") or runs_dir.parent / "summary")
    out_dir.mkdir(parents=True, exist_ok=True)
    plt = cm.setup_matplotlib()
    from matplotlib.lines import Line2D

    by, _ = cm.load_main_runs(runs_dir)
    methods = [m for m in cm.METHODS if m in by]
    if not methods:
        print("Belum ada run utama; tidak ada gambar.")
        return
    R = {m: {s: _per_run(r) for s, r in by[m].items()} for m in methods}
    written = []

    # ---------- Gambar 5.1 ----------
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.4))
    bar_panel(axes[0], methods, [[v["f1"] for v in R[m].values()] for m in methods], "Macro-F1 uji", 2)
    bar_panel(axes[1], methods, [[v["auroc"] for v in R[m].values()] for m in methods], "Macro-AUROC uji", 3)
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")
    fig.tight_layout(w_pad=2.5)
    written.append(out_dir / "gambar_5_1.png")
    fig.savefig(written[-1])
    plt.close(fig)

    # ---------- Gambar 5.2 ----------
    fig, ax = plt.subplots(figsize=(FIG_W * 0.62, 3.2))
    bar_panel(ax, methods, [[v["sec_round"] for v in R[m].values()] for m in methods], "Waktu per round (detik)", 0)
    fig.tight_layout()
    written.append(out_dir / "gambar_5_2.png")
    fig.savefig(written[-1])
    plt.close(fig)

    # ---------- Gambar B1-B3 ----------
    for i, (key, ylabel) in enumerate(CURVE_METRICS, start=1):
        fig, ax = plt.subplots(figsize=(FIG_W, 3.6))
        handles = []
        for m in methods:
            b = mean_band(by[m], key)
            if b is None:
                continue
            rr, mu, sd = b
            st = cm.METHOD_STYLE[m]
            ax.fill_between(rr, mu - sd, mu + sd, color=st["color"], alpha=0.12, linewidth=0)
            ax.plot(rr, mu, color=st["color"], ls=st["ls"], lw=1.6)
            br = best_round_of(by[m])
            if br in set(rr):
                j = list(rr).index(br)
                ax.plot([br], [mu[j]], "o", ms=7, color=st["color"], markeredgecolor="white", markeredgewidth=1.2, zorder=5)
            handles.append(Line2D([], [], color=st["color"], ls=st["ls"], lw=1.6, label=cm.METHOD_LABEL[m]))
        handles.append(Line2D([], [], color="#262626", marker="o", ls="", ms=6, label="Round terbaik"))
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.5, cm.MAIN_ROUNDS + 0.5)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        cm.comma_axis(ax, "y")
        cm.legend_above(ax, handles, [h.get_label() for h in handles], ncol=4)
        fig.tight_layout()
        written.append(out_dir / f"gambar_B{i}.png")
        fig.savefig(written[-1])
        plt.close(fig)

    # ---------- Gambar B4-B10 ----------
    for i, m in enumerate(cm.METHODS, start=4):
        if m not in by:
            print(f"⏭️  gambar_B{i}.png dilewati: belum ada run {cm.METHOD_LABEL[m]}")
            continue
        fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.9))
        br = best_round_of(by[m])
        lines = [(None, cm.GLOBAL_STYLE, cm.GLOBAL_STYLE["label"])] + \
                [(c, cm.CLIENT_STYLE[c], cm.CLIENT_LABEL[c]) for c in cm.CLIENTS]
        for ax, (key, ylabel), lab in zip(axes, CURVE_METRICS, ("(a)", "(b)", "(c)")):
            for client, st, _ in lines:
                b = mean_band(by[m], key, client)
                if b is None:
                    continue
                rr, mu, _sd = b
                ax.plot(rr, mu, color=st["color"], ls=st["ls"], lw=1.9 if client is None else 1.4,
                        zorder=4 if client is None else 3)
                if client is None and br in set(rr):
                    j = list(rr).index(br)
                    ax.plot([br], [mu[j]], "o", ms=6.5, color=st["color"], markeredgecolor="white", markeredgewidth=1.1, zorder=6)
            ax.set_xlabel("Round")
            ax.set_ylabel(ylabel)
            ax.set_xlim(0.5, cm.MAIN_ROUNDS + 0.5)
            ax.set_xticks([1, 10, 20, 30])
            cm.comma_axis(ax, "y")
            panel_label(ax, lab)
        handles = [Line2D([], [], color=st["color"], ls=st["ls"], lw=1.6, label=name) for _, st, name in lines]
        handles.append(Line2D([], [], color="#262626", marker="o", ls="", ms=6, label="Round terbaik (global)"))
        fig.tight_layout(w_pad=1.6, rect=(0, 0, 1, 0.86))
        fig.legend(handles, [h.get_label() for h in handles], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5,
                   frameon=False, handlelength=2.6, columnspacing=1.0)
        written.append(out_dir / f"gambar_B{i}.png")
        fig.savefig(written[-1])
        plt.close(fig)

    print("Gambar ditulis ke " + str(out_dir) + ": " + ", ".join(p.name for p in written))


if __name__ == "__main__":
    main()
