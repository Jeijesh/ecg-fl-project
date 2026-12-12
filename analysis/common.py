"""Bagian bersama skrip analisis skripsi: aturan run utama, format angka Indonesia, CSV, dan gaya gambar.

Dipakai oleh summarize.py, make_figures.py, statistik_data.py, trace_sample.py, export_summary.sh.
Daftar run utama yang terpilih (untuk diperiksa sebelum mengisi tabel):
    python analysis/common.py [results/runs]
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))   # agar `import src...` jalan dari mana saja

SUMMARY_DIR = ROOT / "results" / "summary"

# ---------- konfigurasi baku eksperimen utama ----------
CLIENTS = ["ptbxl", "chapman", "g12ec"]
CLIENT_LABEL = {"ptbxl": "PTB-XL", "chapman": "Chapman-Shaoxing", "g12ec": "G12EC"}
METHODS = ["fedavg", "fedprox", "scaffold", "fedbn", "fedbb", "fedsol", "fedavg-sgd"]
METHOD_LABEL = {"fedavg": "FedAvg", "fedprox": "FedProx", "scaffold": "SCAFFOLD", "fedbn": "FedBN",
                "fedbb": "FedBB", "fedsol": "FedSOL", "fedavg-sgd": "FedAvg-SGD"}
MAIN_SEEDS = (67, 68, 69)
MAIN_ROUNDS = 30
MAIN_WIDTH = 64
LABEL_SCHEMA = "cinc2020-24"
SPLIT_SEED = 42


def reference_of(method):
    """Pembanding berpasangan: SCAFFOLD (selalu SGD) dibandingkan dengan FedAvg-SGD, lainnya dengan FedAvg."""
    return "fedavg-sgd" if method == "scaffold" else "fedavg"


def method_label(run):
    """Label metode, sama dengan _analysis_label di src/ui/server.py (kunci analysis_selection.json)."""
    cfg = run.get("config", {})
    strat = run["strategy"]
    label = strat + ("-sgd" if cfg.get("optimizer") == "sgd" and strat != "scaffold" else "")
    if strat == "fedbb" and not cfg.get("use_pnb", True):
        label = "fedbb-cbr-saja"
    elif strat == "fedbb" and float(cfg.get("alpha", 0.5)) == 0.0:
        label = "fedbb-pnb-saja"
    return label


def exclusion_reason(run):
    """None bila run termasuk eksperimen utama; selain itu alasan dikecualikan."""
    cfg = run.get("config", {})
    if run.get("status") != "completed":
        return f"status {run.get('status')}"
    if cfg.get("label_schema") != LABEL_SCHEMA:
        return f"label_schema {cfg.get('label_schema')}"
    if int(cfg.get("base_filters", 64)) != MAIN_WIDTH:
        return f"base_filters {cfg.get('base_filters')}"
    if int(cfg.get("num_rounds", -1)) != MAIN_ROUNDS:
        return f"num_rounds {cfg.get('num_rounds')}"
    if cfg.get("smoke") or cfg.get("tag"):
        return "run uji (smoke/tag)"
    if float(cfg.get("train_fraction", 1)) < 1 or float(cfg.get("eval_fraction", 1)) < 1:
        return "fraksi data < 1"
    if cfg.get("seed") not in MAIN_SEEDS:
        return f"seed {cfg.get('seed')}"
    if run["strategy"] == "fedbb" and (not cfg.get("use_pnb", True) or float(cfg.get("alpha", 0.5)) != 0.5):
        return "varian/ablasi FedBB"
    if method_label(run) not in METHODS:
        return f"metode {method_label(run)}"
    if not scored_rounds(run):
        return "tanpa metrik uji"
    return None


def scored_rounds(run):
    """Round yang punya metrik validasi DAN uji global."""
    return [r for r in run.get("rounds", [])
            if (r.get("global") or {}).get("f1_macro") is not None
            and r["global"].get("test_f1_macro") is not None]


def best_round(run):
    """Round terbaik dipilih dari Macro-F1 VALIDASI (yang dilaporkan: metrik UJI pada round itu)."""
    rds = scored_rounds(run)
    return max(rds, key=lambda r: r["global"]["f1_macro"]) if rds else None


def load_runs(runs_dir):
    out = []
    for f in sorted(Path(runs_dir).glob("*/metrics.json")):
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"⚠️ {f} tidak bisa dibaca: {e}", file=sys.stderr)
            continue
        m.setdefault("run_id", f.parent.name)
        m["_dir"] = str(f.parent)
        out.append(m)
    return out


def load_main_runs(runs_dir, selection_file=None, verbose=False):
    """{metode: {seed: run}} hanya run utama. Satu run per (metode, seed): pilihan di
    results/analysis_selection.json bila ada ("<metode>|<seed>": run_id atau "none"), selain itu yang terbaru."""
    runs_dir = Path(runs_dir)
    selection_file = Path(selection_file) if selection_file else runs_dir.parent / "analysis_selection.json"
    sel = json.loads(selection_file.read_text(encoding="utf-8")) if selection_file.exists() else {}
    cands = defaultdict(list)
    for r in load_runs(runs_dir):
        why = exclusion_reason(r)
        if why:
            if verbose:
                print(f"   - {r['run_id']}: dikecualikan ({why})")
            continue
        cands[(method_label(r), int(r["config"]["seed"]))].append(r)
    by = defaultdict(dict)
    for (meth, seed), rs in cands.items():
        rs.sort(key=lambda r: r.get("started_at") or 0)
        want = sel.get(f"{meth}|{seed}")
        if want == "none":
            continue
        pinned = [r for r in rs if r["run_id"] == want]
        by[meth][seed] = pinned[0] if pinned else rs[-1]
    return {m: dict(sorted(by[m].items())) for m in METHODS if by.get(m)}, sel


# ---------- statistik ----------
def mean_sd(vals):
    v = [float(x) for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return float("nan"), float("nan"), 0
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan")
    return m, sd, len(v)


def paired(a, b):
    """Uji t berpasangan: a, b = {seed: nilai}. Mengembalikan (n, selisih rata-rata, IK95% bawah, atas, p)."""
    import numpy as np
    from scipy import stats
    seeds = sorted(s for s in set(a) & set(b) if a[s] is not None and b[s] is not None)
    if len(seeds) < 2:
        return len(seeds), float("nan"), float("nan"), float("nan"), float("nan")
    x = np.array([a[s] for s in seeds], dtype=float)
    y = np.array([b[s] for s in seeds], dtype=float)
    d = x - y
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    p = float(stats.ttest_rel(x, y).pvalue) if d.std(ddof=1) > 0 else float("nan")
    return len(d), float(d.mean()), float(d.mean() - half), float(d.mean() + half), p


# ---------- format angka Indonesia ----------
def fmt_id(x, nd=4, signed=False):
    """0.12345 -> '0,1235' (koma desimal, nd angka di belakang koma). NaN/None -> '-'."""
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "-"
    s = f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"
    return s.replace(".", ",")


def fmt_ms(m, sd, nd=4):
    return fmt_id(m, nd) if sd is None or (isinstance(sd, float) and math.isnan(sd)) else f"{fmt_id(m, nd)} ± {fmt_id(sd, nd)}"


def write_csv(path, rows, columns, text=None):
    """Tulis CSV titik desimal. `text` = {kolom_teks: fungsi(row)} untuk kolom berformat Indonesia."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = text or {}
    cols = list(columns) + list(text)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            vals = []
            for c in columns:
                v = r.get(c)
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    v = ""
                elif isinstance(v, float):
                    v = repr(round(v, 10))
                vals.append("" if v is None else v)
            vals += [fn(r) for fn in text.values()]
            w.writerow(vals)
    return path


# ---------- gaya gambar (sama di semua gambar) ----------
# Palet kategorikal acuan (urutan tetap). 7 metode tidak bisa dibedakan dengan warna saja,
# jadi tiap metode juga punya gaya garis dan penanda sendiri (aman dicetak hitam-putih / buta warna).
METHOD_STYLE = {
    "fedavg":     {"color": "#257de0", "ls": "-",  "marker": "o"},
    "fedprox":    {"color": "#f47230", "ls": "--", "marker": "s"},
    "scaffold":   {"color": "#00b894", "ls": "-.", "marker": "^"},
    "fedbn":      {"color": "#f2a600", "ls": ":",  "marker": "D"},
    "fedbb":      {"color": "#ee7fac", "ls": "-",  "marker": "v"},
    "fedsol":     {"color": "#008a17", "ls": "--", "marker": "P"},
    "fedavg-sgd": {"color": "#6a4ce2", "ls": "-.", "marker": "X"},
}
# Model global = tinta teks gelap; tiga client = tiga slot pertama (aman untuk semua pasangan).
GLOBAL_STYLE = {"color": "#262626", "ls": "-", "marker": "o", "label": "Model global"}
CLIENT_STYLE = {"ptbxl": {"color": "#257de0", "ls": "--", "marker": "s"},
                "chapman": {"color": "#f47230", "ls": "-.", "marker": "^"},
                "g12ec": {"color": "#00b894", "ls": ":", "marker": "D"}}
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e3e3e3"


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": "#262626", "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6, "savefig.dpi": 200,
        "savefig.bbox": "tight", "figure.dpi": 100, "axes.formatter.use_locale": False,
    })
    return plt


def comma_axis(ax, axis="y", nd=None):
    """Label sumbu memakai koma desimal (gaya Indonesia)."""
    from matplotlib.ticker import FuncFormatter

    def f(v, _):
        s = f"{v:.{nd}f}" if nd is not None else f"{v:g}"
        return s.replace(".", ",")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FuncFormatter(f))


def legend_above(ax_or_fig, handles=None, labels=None, ncol=4, y=1.02):
    kw = {"loc": "lower center", "bbox_to_anchor": (0.5, y), "ncol": ncol, "frameon": False,
          "handlelength": 2.6, "columnspacing": 1.2}
    if handles is not None:
        return ax_or_fig.legend(handles, labels, **kw)
    return ax_or_fig.legend(**kw)


if __name__ == "__main__":
    rd = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "runs"
    print(f"Run di {rd}:")
    by, sel = load_main_runs(rd, verbose=True)
    print(f"\nRun utama terpilih ({len(sel)} sel diatur manual di analysis_selection.json):")
    for m in METHODS:
        seeds = by.get(m, {})
        print(f"  {METHOD_LABEL[m]:11s}: " + (", ".join(f"seed {s} -> {r['run_id']}" for s, r in seeds.items()) or "belum ada"))
