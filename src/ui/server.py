#!/usr/bin/env python3
"""
CardioPulse FL - Dedicated Web Dashboard & Orchestration Server
Provides:
  - Experiment Control REST API (/api/experiment/start, /api/experiment/stop)
  - Real-time Subprocess Management for Flower Server
  - Live Log Streaming (/api/logs)
  - Live Metric Tracking (/api/status, /api/metrics)
  - Best Model Weight Download (/api/download-model)
Runs on Port 8501.
"""

import os
import sys
import json
import time
import socket
import signal
import subprocess
import threading
import mimetypes
import urllib.parse
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

PORT = int(os.environ.get("PORT", os.environ.get("STREAMLIT_SERVER_PORT", 8501)))
HOST = os.environ.get("HOST", "0.0.0.0")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(LOG_DIR, exist_ok=True)

SERVER_LOG_FILE = os.path.join(LOG_DIR, "server_exec.log")

sys.path.insert(0, str(BASE_DIR))
os.environ.setdefault("RESULTS_DIR", str(BASE_DIR / "results"))
from src import results_store as rs  # noqa: E402
from src.strategy_info import STRATEGY_INFO  # noqa: E402
from src import telemetry as _telemetry  # noqa: E402


def _strategy_list(value):
    if isinstance(value, list):
        return [str(s).strip().lower() for s in value if str(s).strip()]
    return [s.strip().lower() for s in str(value or "").split(",") if s.strip()]


def _first_strategy(value):
    names = _strategy_list(value)
    if names and names[0] == "all":
        return next(iter(STRATEGY_INFO))
    return names[0] if names else None


def _finished_rounds(run):
    return [rd for rd in run.get("rounds", []) if "global" in rd]


def _run_view(run):
    """Ubah satu run menjadi seri per-ronde untuk grafik (semua nilai dari evaluasi nyata)."""
    rds = _finished_rounds(run)
    view = {
        "run_id": run["run_id"],
        "status": run.get("status"),
        "rounds": [rd["round"] for rd in rds],
        "loss": [rd["global"].get("val_loss") for rd in rds],
        "train_loss": [rd.get("train_loss") for rd in rds],
        "val_loss": [rd["global"].get("val_loss") for rd in rds],
        "f1_macro": [rd["global"].get("f1_macro") for rd in rds],
        "auroc": [rd["global"].get("auroc") for rd in rds],
        "test_f1_macro": [rd["global"].get("test_f1_macro") for rd in rds],
        "test_auroc": [rd["global"].get("test_auroc") for rd in rds],
        "round_duration": [rd.get("duration") for rd in rds],
    }
    datasets = {ds for rd in rds for ds in rd.get("clients", {})}
    datasets |= {c["dataset"] for c in KNOWN_CLIENTS.values()}
    for ds in sorted(datasets):
        cl = [rd.get("clients", {}).get(ds, {}) for rd in rds]
        view[ds] = {
            "loss": [c.get("val_loss") for c in cl],
            "train_loss": [c.get("train_loss") for c in cl],
            "f1_macro": [c.get("f1_macro") for c in cl],
            "auroc": [c.get("auroc") for c in cl],
        }
    return view


def build_metrics_history(active_strat):
    runs = rs.list_runs()
    with_rounds = [r for r in runs if _finished_rounds(r)]
    latest = {}
    for r in with_rounds:  # urut waktu -> yang terakhir menang; FedAvg-SGD & ablasi FedBB terpisah
        latest[_label_of(r)] = r

    hist = {"rounds": [], "loss": [], "val_loss": [], "f1_macro": [], "auroc": [], "strategies": {}}
    for c in KNOWN_CLIENTS.values():
        hist[c["dataset"]] = {"loss": [], "f1_macro": [], "auroc": []}

    for sk in STRATEGY_INFO:
        if sk in latest:
            hist["strategies"][sk] = _run_view(latest[sk])
    # strategi non-registry (mis. run lama) tetap ditampilkan
    for sk, r in latest.items():
        if sk not in hist["strategies"]:
            hist["strategies"][sk] = _run_view(r)

    live = [r for r in with_rounds if r.get("status") == "running"]
    focus = (live[-1] if live else None) or latest.get(active_strat) or (with_rounds[-1] if with_rounds else None)
    if focus:
        v = _run_view(focus)
        hist.update({k: v[k] for k in ("rounds", "val_loss", "f1_macro", "auroc", "test_f1_macro", "test_auroc", "round_duration")})
        hist["loss"] = v["train_loss"]
        hist["run_id"] = focus["run_id"]
        hist["focus_strategy"] = focus["strategy"]
        for c in KNOWN_CLIENTS.values():
            hist[c["dataset"]] = v[c["dataset"]]
    return hist


def _mean_sd(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else None
    return m, sd


ANALYSIS_NUM_ROUNDS = int(os.environ.get("ANALYSIS_NUM_ROUNDS", 30))   # jumlah round eksperimen utama


def _analysis_label(r, cfg):
    strat = r["strategy"]
    label = strat + ("-sgd" if cfg.get("optimizer") == "sgd" and strat != "scaffold" else "")
    if strat == "fedbb" and not cfg.get("use_pnb", True):
        label = "fedbb-cbr-saja"
    elif strat == "fedbb" and float(cfg.get("alpha", 0.5)) == 0.0:
        label = "fedbb-pnb-saja"
    return label


def _label_of(r):
    return _analysis_label(r, r.get("config", {}) or {})


SELECTION_FILE = rs.RESULTS_DIR / "analysis_selection.json"


def _load_selection():
    """Pilihan manual run per (metode, seed) untuk analysis: {"scaffold|42": "<run_id>" | "none"}.
    Tanpa entri = otomatis (run terbaru). Disimpan di results/ agar tetap ada setelah restart."""
    try:
        d = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _save_selection(sel):
    SELECTION_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SELECTION_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(sel, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(SELECTION_FILE)


def build_analysis(seeds=None, rounds=None, width=None, methods_sel=None, complete=True):
    """Ringkasan antar-run untuk tab Bandingkan.
    Round terbaik dipilih dari Macro-F1 VALIDASI; yang dilaporkan adalah metrik UJI pada round itu.
    Filter: seeds (list int), rounds (jumlah round run), width (base_filters), methods_sel (list label),
    complete=True -> hanya seed yang dimiliki SEMUA metode terpilih (rata-rata antar metode memakai seed yang sama)."""
    pool = []   # (label, seed, width, num_rounds, run, cfg, rds)
    for r in rs.list_runs():
        if r.get("status") != "completed":
            continue
        rds = [rd for rd in _finished_rounds(r) if rd["global"].get("test_f1_macro") is not None]
        if not rds:
            continue
        cfg = r.get("config", {})
        if cfg.get("smoke") or cfg.get("tag") or cfg.get("train_fraction", 1) < 1 or cfg.get("eval_fraction", 1) < 1:
            continue   # run uji alur / uji konfigurasi tidak masuk analisis
        if cfg.get("label_schema") != "cinc2020-24":
            continue   # skema label lama tidak dibandingkan dengan yang baru
        pool.append((_analysis_label(r, cfg), cfg.get("seed"), int(cfg.get("base_filters", 64)),
                     int(cfg.get("num_rounds") or 0), r, cfg, rds))

    widths = sorted({p[2] for p in pool})
    if width is None or width not in widths:
        width = 64 if 64 in widths else (widths[-1] if widths else 64)
    rounds_av = sorted({p[3] for p in pool if p[2] == width})
    if rounds is None or rounds not in rounds_av:
        rounds = ANALYSIS_NUM_ROUNDS if ANALYSIS_NUM_ROUNDS in rounds_av else (rounds_av[-1] if rounds_av else ANALYSIS_NUM_ROUNDS)
    pool = [p for p in pool if p[2] == width and p[3] == rounds]
    methods_av = sorted({p[0] for p in pool})
    seeds_av = sorted({p[1] for p in pool if p[1] is not None})
    if methods_sel:
        pool = [p for p in pool if p[0] in methods_sel]
    if seeds:
        pool = [p for p in pool if p[1] in seeds]
    # satu run per (metode, seed): pilihan manual bila ada, selain itu yang terbaru
    sel = _load_selection()
    groups = {}
    for p in sorted(pool, key=lambda p: p[4].get("started_at") or 0):
        groups.setdefault((p[0], p[1]), []).append(p)
    candidates = []
    chosen = []
    for (label, seed), ps in groups.items():
        want = sel.get(f"{label}|{seed}")
        ids = [p[4]["run_id"] for p in ps]
        if want == "none":
            pick, mode = None, "none"
        elif want in ids:
            pick, mode = ps[ids.index(want)], "manual"
        else:
            pick, mode = ps[-1], "auto"
        if pick is not None:
            chosen.append(pick)
        candidates.append({
            "label": label, "seed": seed, "mode": mode,
            "chosen": pick[4]["run_id"] if pick else None,
            "runs": [{
                "run_id": p[4]["run_id"], "started_at": p[4].get("started_at"),
                "optimizer": p[5].get("optimizer"), "lr": p[5].get("learning_rate"),
                "test_f1": max(p[6], key=lambda rd: rd["global"].get("f1_macro") or -1.0)["global"].get("test_f1_macro"),
            } for p in reversed(ps)],
        })
    pool = chosen
    dropped = []
    if complete and pool:
        by_m = {}
        for p in pool:
            by_m.setdefault(p[0], set()).add(p[1])
        common = set.intersection(*by_m.values())
        dropped = sorted({p[1] for p in pool if p[1] not in common and p[1] is not None})
        pool = [p for p in pool if p[1] in common]

    methods = {}
    for label, _seed, _w, _nr, r, cfg, rds in pool:
        best = max(rds, key=lambda rd: rd["global"].get("f1_macro") or -1.0)
        durs = [rd["duration"] for rd in rds if rd.get("duration") is not None]
        ups = [rd.get("upload_mib_total") for rd in _finished_rounds(r)]
        downs = [rd.get("download_mib_total") for rd in _finished_rounds(r)]
        clients = {ds: {"test_f1": c.get("test_f1_macro"), "test_auroc": c.get("test_auroc"),
                        "n_test": c.get("num_test_examples")}
                   for ds, c in best.get("clients", {}).items()}
        per_class = {ds: c.get("test_per_class_f1", {}) for ds, c in best.get("clients", {}).items()}
        entry = {
            "run_id": r["run_id"], "seed": cfg.get("seed"), "best_round": best["round"],
            "val_f1": best["global"].get("f1_macro"),
            "test_f1": best["global"].get("test_f1_macro"),
            "test_auroc": best["global"].get("test_auroc"),
            "test_f1_tuned": best["global"].get("test_f1_macro_tuned"),
            "clients": clients, "per_class": per_class,
            "sec_per_round": sum(durs) / len(durs) if durs else None,
            "up_mib": [v for v in ups], "down_mib": [v for v in downs],
            "rounds": [rd["round"] for rd in rds],
            "curve_val_f1": [rd["global"].get("f1_macro") for rd in rds],
            "curve_test_f1": [rd["global"].get("test_f1_macro") for rd in rds],
        }
        methods.setdefault(label, []).append(entry)

    order = []
    for sk in STRATEGY_INFO:
        order.append(sk)
        if sk == "fedavg":
            order.append("fedavg-sgd")
    order += ["fedbb-pnb-saja", "fedbb-cbr-saja"]
    order += [k for k in methods if k not in order]

    out = {}
    for label in [k for k in order if k in methods]:
        runs = sorted(methods[label], key=lambda e: (e["seed"] is None, e["seed"]))
        f1m, f1sd = _mean_sd([e["test_f1"] for e in runs])
        aum, ausd = _mean_sd([e["test_auroc"] for e in runs])
        # rata-rata per kelas & per client antar seed
        pc = {}
        for e in runs:
            for ds, d in e["per_class"].items():
                for cls, v in d.items():
                    pc.setdefault(ds, {}).setdefault(cls, []).append(v)
        pc = {ds: {c: sum(v) / len(v) for c, v in d.items()} for ds, d in pc.items()}
        cl = {}
        for e in runs:
            for ds, d in e["clients"].items():
                cl.setdefault(ds, []).append(d.get("test_f1"))
        cl = {ds: _mean_sd(v)[0] for ds, v in cl.items()}
        latest = runs[-1]
        out[label] = {
            "label": label, "n_runs": len(runs), "seeds": [e["seed"] for e in runs],
            "test_f1_mean": f1m, "test_f1_sd": f1sd, "test_auroc_mean": aum, "test_auroc_sd": ausd,
            "test_f1_tuned_mean": _mean_sd([e["test_f1_tuned"] for e in runs])[0],
            "val_f1_mean": _mean_sd([e["val_f1"] for e in runs])[0],
            "test_f1_by_seed": [e["test_f1"] for e in runs],
            "test_auroc_by_seed": [e["test_auroc"] for e in runs],
            "client_test_f1": cl, "per_class_f1": pc,
            "sec_per_round": _mean_sd([e["sec_per_round"] for e in runs])[0],
            "curve": {"rounds": latest["rounds"], "val_f1": latest["curve_val_f1"],
                      "test_f1": latest["curve_test_f1"], "run_id": latest["run_id"],
                      "best_round": latest["best_round"]},
            "comm": {"up_mib": latest["up_mib"], "down_mib": latest["down_mib"]},
        }
    used = sorted({e["seed"] for v in methods.values() for e in v if e["seed"] is not None})
    return {"order": list(out.keys()), "methods": out,
            "filters": {"width": width, "rounds": rounds, "seeds": used, "complete": bool(complete), "dropped_seeds": dropped},
            "available": {"widths": widths, "rounds": rounds_av, "seeds": seeds_av, "methods": methods_av},
            "candidates": sorted(candidates, key=lambda c: (c["label"], c["seed"] is None, c["seed"] or 0))}


def build_benchmark(is_running, active_strat):
    """Tabel benchmark = ringkasan run TERBAIK tiap strategi (pilih run dengan Macro-F1 tertinggi)."""
    runs = rs.list_runs()
    out = {}
    labels = {_label_of(r) for r in runs if r.get("strategy")}
    keys = list(STRATEGY_INFO) + sorted(labels - set(STRATEGY_INFO))
    live_all = [r for r in runs if r.get("status") == "running"]
    active_label = _label_of(live_all[-1]) if (is_running and live_all) else active_strat
    for sk in keys:
        if sk == "fedavg-sgd":
            info = dict(STRATEGY_INFO["fedavg"], name="FedAvg-SGD", full_name="Federated Averaging (SGD tanpa momentum)",
                        note="Pasangan adil SCAFFOLD: optimizer dan LR sama")
        else:
            info = STRATEGY_INFO.get(sk, {"name": sk.upper(), "full_name": sk, "mechanism": "-", "target": "-", "note": ""})
        item = {k: v for k, v in info.items() if k != "exclude_bn"}
        item.update({
            "macro_f1": None,
            "f1_macro": None,
            "auroc": None,
            "final_loss": None,
            "val_loss": None,
            "speed_sec": None,
            "duration_per_round": None,
            "status": "pending",
            "rounds_done": 0,
            "completed_rounds": 0,
            "rounds_converged": "--",
            "run_id": None,
            "best_f1": None,
            "best_round": None,
            "target_heterogeneity": item.get("target", "-"),
            "num_runs": sum(1 for r in runs if r.get("strategy") and _label_of(r) == sk)
        })
        mine = [r for r in runs if r.get("strategy") and _label_of(r) == sk]
        live = [r for r in mine if r.get("status") == "running"]
        with_rounds = [r for r in mine if _finished_rounds(r)]
        
        # Jika sedang aktif berjalan untuk strategi ini, prioritaskan live run
        if live and is_running and sk == active_label:
            best_run = live[-1]
        elif with_rounds:
            # Ambil run dengan score Macro-F1 TERBAIK yang pernah dicapai
            def _score_run(r):
                rds = _finished_rounds(r)
                scored = [rd["global"].get("f1_macro", -1.0) for rd in rds if rd.get("global", {}).get("f1_macro") is not None]
                return max(scored) if scored else -1.0
            best_run = max(with_rounds, key=_score_run)
        else:
            best_run = None

        if best_run:
            rds = _finished_rounds(best_run)
            item["run_id"] = best_run["run_id"]
            item["rounds_done"] = len(rds)
            item["completed_rounds"] = len(rds)
            item["rounds_converged"] = f"{len(rds)} Ronde"
            status = best_run.get("status", "pending")
            if status == "running" and not (is_running and sk == active_label):
                status = "completed" if len(rds) >= 10 else "interrupted"
            item["status"] = status
            if rds:
                last_g = rds[-1].get("global", {})
                scored = [(rd["global"].get("f1_macro"), rd["round"]) for rd in rds if rd.get("global", {}).get("f1_macro") is not None]
                best_val, best_rd = max(scored, key=lambda p: (p[0] is not None, p[0])) if scored else (last_g.get("f1_macro"), len(rds))
                item["best_f1"] = best_val
                item["best_round"] = best_rd
                item["macro_f1"] = best_val if best_val is not None else last_g.get("f1_macro")
                item["f1_macro"] = item["macro_f1"]
                item["auroc"] = last_g.get("auroc")
                item["final_loss"] = last_g.get("val_loss")
                item["val_loss"] = last_g.get("val_loss")
                durs = [rd.get("duration") for rd in rds if rd.get("duration")]
                if durs:
                    item["speed_sec"] = round(sum(durs) / len(durs), 1)
                    item["duration_per_round"] = item["speed_sec"]
        out[sk] = item
    return out


def _is_main_eligible(r):
    """Run yang boleh tampil di kurva/analisis: bukan smoke/uji, data penuh, skema label terbaru."""
    cfg = r.get("config", {})
    if cfg.get("smoke") or cfg.get("tag"):
        return False
    if cfg.get("train_fraction", 1) < 1 or cfg.get("eval_fraction", 1) < 1:
        return False
    return cfg.get("label_schema") == "cinc2020-24"


def build_strategy_comparison_curves(seed=None):
    """Kurva per metode untuk tab Pantau.
    seed=None ("Run terbaru"): (1) run yang SEDANG berjalan, (2) run utama terbaru (lebar 64,
    ANALYSIS_NUM_ROUNDS round), (3) run layak terbaru lainnya.
    seed=<int>: run utama seed itu sesuai pilihan di Bandingkan > Per seed (otomatis = terbaru,
    pin run tertentu, atau "none" = tidak ditampilkan); run berjalan dipakai bila seed-nya sama.
    Run smoke/uji/skema lama tidak pernah dipakai. FedAvg-SGD tampil sebagai garis sendiri;
    run tiap garis dipilih per label analisis sehingga Adam dan SGD tidak tercampur (ablasi FedBB tidak ditampilkan)."""
    runs = rs.list_runs()   # urut started_at
    all_strategies = ["fedavg", "fedavg-sgd", "fedprox", "scaffold", "fedbn", "fedbb", "fedsol"]
    sel = _load_selection() if seed is not None else {}
    curves = {}
    max_round = 1
    seeds_av = set()

    for strat in all_strategies:
        mine = [r for r in runs if r.get("strategy") and _label_of(r) == strat and _finished_rounds(r)
                and _is_main_eligible(r)]
        live = [r for r in mine if r.get("status") == "running"]
        main = [r for r in mine if int(r.get("config", {}).get("base_filters", 64)) == 64
                and int(r.get("config", {}).get("num_rounds") or 0) == ANALYSIS_NUM_ROUNDS]
        seeds_av.update(r.get("config", {}).get("seed") for r in main if r.get("config", {}).get("seed") is not None)
        mode = "latest"
        if seed is None:
            best_run = (live or main or mine or [None])[-1]
        else:
            live_s = [r for r in live if r.get("config", {}).get("seed") == seed]
            cands = [r for r in main if r.get("config", {}).get("seed") == seed and r.get("status") == "completed"]
            want = sel.get(f"{strat}|{seed}")
            ids = [r["run_id"] for r in cands]
            if live_s:
                best_run, mode = live_s[-1], "live"
            elif want == "none":
                best_run, mode = None, "none"
            elif want in ids:
                best_run, mode = cands[ids.index(want)], "manual"
            else:
                best_run, mode = (cands or [None])[-1], "auto"
        if best_run is None:
            curves[strat] = {"rounds": [], "f1_macro": [], "auroc": [], "val_loss": [], "run_id": None, "mode": mode}
            continue
        rds = _finished_rounds(best_run)
        r_nums, f1_list, auroc_list, loss_list = [], [], [], []
        for rd in rds:
            r_num = rd.get("round", len(r_nums) + 1)
            r_nums.append(r_num)
            max_round = max(max_round, r_num)
            g = rd.get("global", {})
            f1_list.append(g.get("f1_macro"))
            auroc_list.append(g.get("auroc"))
            loss_list.append(g.get("val_loss"))
        curves[strat] = {
            "run_id": best_run.get("run_id"),
            "live": best_run.get("status") == "running",
            "seed": best_run.get("config", {}).get("seed"),
            "mode": mode,
            "rounds": r_nums,
            "f1_macro": f1_list,
            "auroc": auroc_list,
            "val_loss": loss_list,
        }

    return {
        "max_round": max_round,
        "rounds": list(range(1, max_round + 1)),
        "strategies": curves,
        "seed": seed,
        "seeds": sorted(seeds_av),
    }


SERVER_INFO = {
    "id": "vm1",
    "name": "VM 1 — Server (Flower Orchestrator)",
    "ip": "10.34.100.114",
    "role": "Orchestrator & Parameter Aggregator",
    "grpc_port": 8081,
    "dashboard_port": 8501,
    "container": "fl-dashboard",
    "mounts": ["results/", "logs/"],
    "description": "Server agregasi terpusat Flower gRPC & Web UI pemantau eksperimen"
}

KNOWN_CLIENTS = {
    "vm2": {
        "id": "1",
        "name": "VM 2 — PTB-XL",
        "ip": "10.34.100.122",
        "dataset": "ptbxl",
        "dataset_label": "PTB-XL (PhysioNet)",
        "samples": None,  # diisi dari heartbeat (jumlah rekaman di file .pt)
        "challenge": "Feature Shift (Variasi Perangkat EKG)",
        "container": "fl-client-ptbxl",
        "mount": "/data/ptbxl",
        "class_profile": {
            "non_iid_type": "Feature Shift",
            "non_iid_badge": "Feature Shift",
            "non_iid_desc": "Variasi hardware mesin perekam EKG (Schiller / GE), sampling rate 100/500 Hz, serta variasi noise baseline wander & powerline interference."
        }
    },
    "vm3": {
        "id": "2",
        "name": "VM 3 — Chapman-Shaoxing",
        "ip": "10.34.100.123",
        "dataset": "chapman",
        "dataset_label": "Chapman-Ningbo",
        "samples": None,  # diisi dari heartbeat (jumlah rekaman di file .pt)
        "challenge": "Label Skew (Imbalans Aritmia & Ritme)",
        "container": "fl-client-chapman",
        "mount": "/data/chapman",
        "class_profile": {
            "non_iid_type": "Label Skew (Extreme Imbalance)",
            "non_iid_badge": "Label Skew",
            "non_iid_desc": "Distribusi kelas berbeda jauh dari client lain (lihat grafik distribusi kelas yang dihitung dari data)."
        }
    },
    "vm4": {
        "id": "3",
        "name": "VM 4 — G12EC (CinC 2020)",
        "ip": "10.34.100.125",
        "dataset": "g12ec",
        "dataset_label": "G12EC (CinC 2020)",
        "samples": None,  # diisi dari heartbeat (jumlah rekaman di file .pt)
        "challenge": "Duration Skew (Durasi Heterogen 10s-30s)",
        "container": "fl-client-g12ec",
        "mount": "/data/g12ec",
        "class_profile": {
            "non_iid_type": "Duration & Sampling Skew",
            "non_iid_badge": "Duration Skew",
            "non_iid_desc": "Durasi rekaman tidak seragam; rekaman dipotong di tengah atau di-padding nol ke 10 detik setelah normalisasi."
        }
    },
}

def _class_profile(info, hb):
    """Profil kelas dari heartbeat client (dihitung dari file .pt). Tanpa heartbeat -> None (tidak ada angka karangan)."""
    counts = (hb or {}).get("class_counts")
    n = (hb or {}).get("n_records")
    if not counts or not n:
        return None
    from src.preprocessing.dataset import CLASS_NAMES
    base = info.get("class_profile", {}) or {}
    rows = sorted(({"code": c, "name": CLASS_NAMES.get(c, c), "count": int(v), "pct": round(100.0 * v / n, 1)}
                   for c, v in counts.items() if v), key=lambda r: -r["count"])
    return {"total_samples": int(n), "non_iid_type": base.get("non_iid_type", ""),
            "non_iid_desc": base.get("non_iid_desc", ""), "top_classes": rows, "minority_classes": []}


class ClientTracker:
    heartbeats = {}  # key -> dict(last_seen=float, status=str, detail=str, ...)
    client_logs = {"vm2": "", "vm3": "", "vm4": ""}

    @classmethod
    def register_heartbeat(cls, data, client_ip=None):
        cid = str(data.get("client_id", "")).strip()
        dataset = str(data.get("dataset", "")).strip().lower()
        key = None
        for k, v in KNOWN_CLIENTS.items():
            if str(v["id"]) == cid:
                key = k
                break
            if dataset and (v["dataset"] in dataset or dataset in v["dataset"]):
                key = k
                break
            if client_ip and v["ip"] == client_ip:
                key = k
                break
        if key:
            # Hanya terima log dari klien versi baru (log sesi berjalan). Klien lama mengirim isi client.log basi.
            if data.get("log_version", 1) >= 2 and "logs" in data and data["logs"]:
                cls.client_logs[key] = str(data["logs"])
            was_registered = key in cls.heartbeats and (time.time() - cls.heartbeats[key]["last_seen"] < 8.0)
            if not was_registered:
                print(f"💓 [HEARTBEAT] Klien {KNOWN_CLIENTS[key]['name']} (ID: {cid}) TERHUBUNG dari {client_ip}!", flush=True)
            cls.heartbeats[key] = {
                "last_seen": time.time(),
                "status": data.get("status", "online"),
                "detail": data.get("detail", "Online"),
                "current_round": data.get("current_round", 0),
                "epoch": data.get("epoch", 0),
                "total_epochs": data.get("total_epochs", pm.config.get("local_epochs", 1)),
                "batch": data.get("batch", 0),
                "total_batches": data.get("total_batches", 0),
                "learning_rate": data.get("learning_rate", pm.config.get("learning_rate", 0.001)),
                "measured_duration": data.get("measured_duration", 0),
                "elapsed_in_round": data.get("elapsed_in_round", 0),
                "class_counts": data.get("class_counts"),
                "n_records": data.get("n_records"),
                "ram_percent": data.get("ram_percent"),
                "ram_gb": data.get("ram_gb"),
                "ram_total_gb": data.get("ram_total_gb"),
                "cpu_percent": data.get("cpu_percent"),
            }

    @classmethod
    def get_client_log(cls, key):
        """Kembalikan log klien; tandai jika klien sudah offline (log basi)."""
        log = cls.client_logs.get(key, "")
        if not log:
            return ""
        hb = cls.heartbeats.get(key)
        if hb is None or (time.time() - hb["last_seen"]) >= 8.0:
            cls.client_logs[key] = ""  # klien offline: buang log basi
            return ""
        return log

    @classmethod
    def get_established_connections(cls):
        """Mendeteksi IP klien yang aktif terhubung via gRPC Flower Server (port 8080)"""
        active_ips = set()
        try:
            res = subprocess.run(
                ["ss", "-Htn", "sport", "=", ":8080"],
                capture_output=True,
                text=True,
                timeout=0.8
            )
            for line in res.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 4 and parts[0] == "ESTAB":
                    peer = parts[3]
                    ip = peer.rsplit(":", 1)[0].strip("[]")
                    active_ips.add(ip)
        except Exception:
            pass
        return active_ips

    @classmethod
    def get_all_status(cls, is_server_active=True):
        now = time.time()
        active_tcp_ips = cls.get_established_connections()
        result = {}
        connected_count = 0

        for key, info in KNOWN_CLIENTS.items():
            ip = info["ip"]
            hb = cls.heartbeats.get(key)
            is_recent_heartbeat = hb is not None and (now - hb["last_seen"] < 8.0)
            is_active_tcp = ip in active_tcp_ips

            if is_recent_heartbeat:
                raw_status = hb.get("status", "online")
                detail = hb.get("detail", "Online")
                if is_server_active:
                    status = "training" if raw_status == "training" else "online"
                else:
                    status = "online"
                    detail = "Online (Standby)"
                connected_count += 1
            elif is_active_tcp:
                status = "online"
                detail = "Terhubung ke FL Server"
                connected_count += 1
            else:
                status = "offline"
                detail = "Offline"

            # Telemetri RAM & CPU: hanya dari heartbeat client (nilai nyata). Jika tidak ada -> None.
            ram_pct = hb.get("ram_percent") if hb else None
            cpu_pct = hb.get("cpu_percent") if hb else None
            ram_total = (hb.get("ram_total_gb") if hb else None) or 8.0
            ram_gb_val = hb.get("ram_gb") if hb else None

            result[key] = {
                "id": info["id"],
                "name": info["name"],
                "ip": ip,
                "dataset": info["dataset"],
                "dataset_label": info.get("dataset_label", info["name"]),
                "samples": (hb.get("n_records") if hb else None) or info.get("samples"),
                "challenge": info.get("challenge", ""),
                "container": info.get("container", ""),
                "mount": info.get("mount", ""),
                "class_profile": _class_profile(info, hb),
                "ram_percent": round(float(ram_pct), 1) if ram_pct is not None else None,
                "ram_gb": ram_gb_val,
                "ram_total_gb": ram_total,
                "cpu_percent": cpu_pct,
                "status": status,
                "status_label": detail,
                "current_round": hb.get("current_round", 0) if hb else 0,
                "epoch": hb.get("epoch", 0) if hb else 0,
                "total_epochs": hb.get("total_epochs", pm.config.get("local_epochs", 1)) if hb else pm.config.get("local_epochs", 1),
                "batch": hb.get("batch", 0) if hb else 0,
                "total_batches": hb.get("total_batches", 0) if hb else 0,
                "learning_rate": hb.get("learning_rate", pm.config.get("learning_rate", 0.001)) if hb else pm.config.get("learning_rate", 0.001),
                "last_seen": hb["last_seen"] if hb else None,
                "measured_duration": (hb.get("measured_duration", 0) if (hb and is_server_active) else 0),
                "elapsed_in_round": (hb.get("elapsed_in_round", 0) if (hb and is_server_active) else 0)
            }

        return result, connected_count

# Global Process State Manager
class ProcessManager:
    server_process = None
    start_time = None
    round_timestamps = {}  # {round_num: timestamp}
    config = {
        "strategy": "fedbn",
        "num_rounds": 30,
        "local_epochs": 1,
        "learning_rate": 0.001,
        "learning_rate_sgd": 0.03,
        "batch_size": 128,
        "model_arch": "resnet1d",
        "base_filters": 64,
        "proximal_mu": 0.01,
        "seed": 42,
        "active_clients": ["vm2", "vm3", "vm4"]
    }

pm = ProcessManager()


def _launch_experiment(params):
    """Mulai src.server dengan params (payload form). Dipakai tombol Mulai dan antrean."""
    names = _strategy_list(params.get("strategy", pm.config.get("strategy", "fedbn")))
    bad = [s for s in names if s != "all" and s not in STRATEGY_INFO]
    if bad:
        return 400, {"status": "error", "message": f"Strategi tidak terdaftar: {bad}. Pilihan: {list(STRATEGY_INFO)}"}
    # Parameter FedBB selalu dari payload ini; tanpa kunci = bawaan (PNB aktif, alpha 0,5), tidak pernah
    # "menempel" dari run sebelumnya di pm.config (mis. item antrean lama atau panggilan API).
    params = dict(params or {})
    params.setdefault("fedbb_use_pnb", True)
    params.setdefault("fedbb_alpha", 0.5)
    pm.config.update(params)
    if not params.get("seeds"):
        pm.config.pop("seeds", None)
    # Ulangan seed: "seeds" eksplisit, atau "repeats" = N seed berurutan mulai dari "seed".
    try:
        if params.get("seeds"):
            raw = params["seeds"]
            raw = raw.split(",") if isinstance(raw, str) else raw
            seeds = [int(x) for x in raw if str(x).strip()][:10] or [int(pm.config.get("seed", 42))]
        else:
            base_seed = int(pm.config.get("seed", 42))
            seeds = [base_seed + i for i in range(max(1, min(10, int(params.get("repeats") or 1))))]
    except (TypeError, ValueError):
        seeds = [int(pm.config.get("seed", 42))]
    pm.config["seeds"] = seeds
    pm.config["seed"] = seeds[0]

    # 1. Hentikan SEMUA proses Flower server sebelumnya (baik dari UI maupun terminal CLI)
    try:
        subprocess.run(["pkill", "-9", "-f", "src.server"], timeout=1)
        time.sleep(0.5)
    except Exception:
        pass
    if pm.server_process and pm.server_process.poll() is None:
        try:
            pm.server_process.kill()
        except Exception:
            pass

    # 2. Hapus file timing ronde dan bersihkan log
    timing_file = BASE_DIR / "logs" / "round_timing.json"
    if timing_file.exists():
        try:
            timing_file.unlink()
        except Exception:
            pass

    with open(SERVER_LOG_FILE, "w", encoding="utf-8") as f:
        f.write(f"[{params.get('strategy', 'fedbn').upper()}] Memulai Flower Server Orchestrator (Ronde 1 - {pm.config['num_rounds']})...\n")

    # 3. Reset data tracking pada UI
    ClientTracker.client_logs = {"vm2": "", "vm3": "", "vm4": ""}
    for k in ClientTracker.heartbeats:
        ClientTracker.heartbeats[k]["current_round"] = 0
        ClientTracker.heartbeats[k]["epoch"] = 0
        ClientTracker.heartbeats[k]["batch"] = 0
        ClientTracker.heartbeats[k]["measured_duration"] = 0
        ClientTracker.heartbeats[k]["elapsed_in_round"] = 0

    log_output = open(SERVER_LOG_FILE, "a", encoding="utf-8")

    # Deteksi otomatis Python interpreter (prioritaskan venv jika ada)
    venv_python = BASE_DIR / "venv" / "bin" / "python3"
    python_bin = str(venv_python) if venv_python.exists() else sys.executable

    # Ambil format strategi (bisa string tunggal, list array urutan, atau csv)
    strat_val = pm.config.get("strategy", "fedbn")
    if isinstance(strat_val, list):
        strat_str = ",".join(strat_val)
    else:
        strat_str = str(strat_val)

    cmd = [
        python_bin, "-m", "src.server",
        "--strategy", strat_str,
        "--rounds", str(pm.config["num_rounds"]),
        "--min_clients", "3"
    ]

    env = os.environ.copy()
    if venv_python.exists():
        env["PATH"] = f"{BASE_DIR}/venv/bin:" + env.get("PATH", "")
        env["VIRTUAL_ENV"] = str(BASE_DIR / "venv")

    env["PYTHONPATH"] = str(BASE_DIR)
    env["RESULTS_DIR"] = str(rs.RESULTS_DIR)
    env["STRATEGY"] = str(pm.config["strategy"])
    env["NUM_ROUNDS"] = str(pm.config["num_rounds"])
    env["LOCAL_EPOCHS"] = str(pm.config["local_epochs"])
    env["LEARNING_RATE"] = str(pm.config["learning_rate"])
    env["LEARNING_RATE_SGD"] = str(pm.config.get("learning_rate_sgd", 0.03))   # dipakai bila optimizer SGD (selalu untuk SCAFFOLD)
    env["BATCH_SIZE"] = str(pm.config["batch_size"])
    env["PROXIMAL_MU"] = str(pm.config.get("proximal_mu", 0.01))
    env["FEDBB_ALPHA"] = str(pm.config.get("fedbb_alpha", 0.5))
    env["FEDSOL_MU"] = str(pm.config.get("fedsol_mu", 0.01))
    env["FEDSOL_RHO"] = str(pm.config.get("fedsol_rho", 0.05))
    env["FEDBB_USE_PNB"] = "1" if pm.config.get("fedbb_use_pnb", True) in (True, 1, "1", "true") else "0"
    env["LOCAL_OPTIMIZER"] = str(pm.config.get("optimizer", "adam"))
    env["MODEL_WIDTH"] = str(int(pm.config.get("base_filters", 64)))   # lebar ResNet1D
    env["SEED"] = str(pm.config.get("seed", 42))        # seed model/urutan batch
    env["SEEDS"] = ",".join(str(x) for x in pm.config.get("seeds") or [pm.config.get("seed", 42)])
    env["DATA_SPLIT_SEED"] = "42"                        # split data tetap untuk semua run

    pm.start_time = time.time()
    pm.round_timestamps = {}

    # Jalankan Flower Server di background
    pm.server_process = subprocess.Popen(
        cmd,
        cwd=str(BASE_DIR),
        env=env,
        stdout=log_output,
        stderr=subprocess.STDOUT
    )
    return 200, {"status": "started", "pid": pm.server_process.pid, "config": pm.config}


# ============ ANTREAN RUN ============
# results/run_queue.json: {"items": [...], "paused": bool, "current": item|null, "history": [...]}
# Item = {"id", "params" (payload form Mulai), "added_at"}. Worker memulai item pertama saat server
# Flower sedang idle. Run dari antrean yang terputus karena dasbor di-restart dikembalikan ke depan
# antrean dan antrean dijeda, supaya tidak ada run yang hilang diam-diam.
QUEUE_FILE = rs.RESULTS_DIR / "run_queue.json"
QUEUE_GRACE_S = float(os.environ.get("QUEUE_GRACE_S", 20))   # jeda setelah run selesai agar client siap lagi
_queue_lock = threading.Lock()


def _queue_load():
    try:
        q = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))
    except Exception:
        q = {}
    q.setdefault("items", [])
    q.setdefault("paused", False)
    q.setdefault("current", None)
    q.setdefault("history", [])
    return q


def _queue_save(q):
    QUEUE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = QUEUE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(q, indent=2), encoding="utf-8")
    os.replace(tmp, QUEUE_FILE)


def _clean_params(p):
    p = dict(p or {})
    p.pop("id", None)
    return p


def _flower_busy():
    """True bila ada proses src.server (dari dasbor atau CLI) masih hidup."""
    if pm.server_process and pm.server_process.poll() is None:
        return True
    try:
        res = subprocess.run(["pgrep", "-f", "src\\.server"], capture_output=True, text=True, timeout=1)
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


def _queue_finish_current(q, note):
    cur = q.get("current")
    if cur:
        cur["finished_at"] = time.time()
        cur["result"] = note
        q["history"] = ([cur] + q["history"])[:20]
        q["current"] = None


def _queue_worker():
    # Saat dasbor baru menyala: run antrean yang sedang jalan ikut mati -> kembalikan ke depan, jeda.
    with _queue_lock:
        q = _queue_load()
        if q.get("current"):
            cur = q["current"]
            q["items"].insert(0, {"id": cur["id"], "params": cur["params"], "added_at": cur.get("added_at", time.time())})
            q["current"] = None
            q["paused"] = True
            q["notice"] = "Dasbor di-restart saat run antrean berjalan; item dikembalikan ke depan dan antrean dijeda."
            _queue_save(q)
    idle_since = None
    while True:
        time.sleep(3)
        try:
            busy = _flower_busy()
            with _queue_lock:
                q = _queue_load()
                if q.get("current") and not busy:
                    rc = pm.server_process.poll() if pm.server_process else None
                    _queue_finish_current(q, "selesai" if rc in (0, None) else f"keluar dengan kode {rc}")
                    _queue_save(q)
                if busy:
                    idle_since = None
                    continue
                idle_since = idle_since or time.time()
                if q["paused"] or not q["items"] or time.time() - idle_since < QUEUE_GRACE_S:
                    continue
                item = q["items"].pop(0)
                code, res = _launch_experiment(_clean_params(item["params"]))
                if code == 200:
                    item["started_at"] = time.time()
                    q["current"] = item
                    q.pop("notice", None)
                else:
                    item["result"] = "gagal dimulai: " + str(res.get("message"))
                    item["finished_at"] = time.time()
                    q["history"] = ([item] + q["history"])[:20]
                    q["paused"] = True
                    q["notice"] = "Item antrean gagal dimulai; antrean dijeda."
                _queue_save(q)
                idle_since = None
        except Exception as e:  # worker tidak boleh mati
            print(f"[queue] error: {e}", flush=True)


def _queue_action(d):
    """Aksi antrean: add, update, remove, move, pause, resume, clear, clear_history."""
    act = d.get("action")
    with _queue_lock:
        q = _queue_load()
        ids = [it["id"] for it in q["items"]]
        iid = d.get("id")
        if act == "add":
            item = {"id": f"q{int(time.time() * 1000)}", "params": _clean_params(d.get("params")), "added_at": time.time()}
            pos = d.get("position")
            if isinstance(pos, int) and 0 <= pos <= len(q["items"]):
                q["items"].insert(pos, item)
            else:
                q["items"].append(item)
        elif act == "update" and iid in ids:
            q["items"][ids.index(iid)]["params"] = _clean_params(d.get("params"))
        elif act == "remove" and iid in ids:
            q["items"].pop(ids.index(iid))
        elif act == "move" and iid in ids:
            i = ids.index(iid)
            j = max(0, min(len(ids) - 1, i + int(d.get("delta", 0))))
            q["items"].insert(j, q["items"].pop(i))
        elif act == "pause":
            q["paused"] = True
        elif act == "resume":
            q["paused"] = False
            q.pop("notice", None)
        elif act == "clear":
            q["items"] = []
        elif act == "clear_history":
            q["history"] = []
        else:
            return 400, {"status": "error", "message": f"aksi tidak dikenal atau id tidak ada: {act} {iid}"}
        _queue_save(q)
        return 200, {"status": "ok", "queue": q}


def _queue_pause(reason, finish_note=None):
    with _queue_lock:
        q = _queue_load()
        if finish_note and q.get("current"):
            _queue_finish_current(q, finish_note)
        if q["items"] and not q["paused"]:
            q["paused"] = True
            q["notice"] = reason
        _queue_save(q)


class CardioPulseHTTPHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC_DIR, **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def _json(self, payload, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def do_POST(self):
        if self.path == "/api/experiment/start":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            params = json.loads(body.decode("utf-8")) if body else {}

            code, res = _launch_experiment(params)
            if code == 200:
                with _queue_lock:   # run manual menggantikan run antrean yang mungkin sedang jalan
                    q = _queue_load()
                    if q.get("current"):
                        _queue_finish_current(q, "digantikan run manual")
                        _queue_save(q)
            self._json(res, code)
            return

        elif self.path == "/api/experiment/stop":
            _queue_pause("Antrean dijeda karena run dihentikan manual.", "dihentikan manual")
            try:
                subprocess.run(["pkill", "-9", "-f", "src.server"], timeout=1)
            except Exception:
                pass
            if pm.server_process and pm.server_process.poll() is None:
                try:
                    pm.server_process.terminate()
                    pm.server_process.wait(timeout=2)
                except Exception:
                    pm.server_process.kill()
            pm.server_process = None
            pm.start_time = None
            pm.round_timestamps = {}
            try:   # proses sudah mati: run yang masih "running" ditandai interrupted agar status tidak macet
                rs.mark_stale_running()
            except Exception:
                pass
            with open(SERVER_LOG_FILE, "a", encoding="utf-8") as f:
                f.write("\n[SERVER] Proses pelatihan dihentikan oleh pengguna dari Web UI.\n")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "stopped"}).encode("utf-8"))
            return

        elif self.path == "/api/experiment/reset":
            _queue_pause("Antrean dijeda karena sesi di-reset.", "dihentikan (reset)")
            # Hentikan semua proses Flower server (baik yang via UI maupun manual CLI)
            if pm.server_process and pm.server_process.poll() is None:
                try:
                    pm.server_process.terminate()
                    pm.server_process.wait(timeout=2)
                except Exception:
                    pm.server_process.kill()
            pm.server_process = None
            pm.start_time = None
            pm.round_timestamps = {}

            try:
                subprocess.run(["pkill", "-9", "-f", "src.server"], timeout=1)
            except Exception:
                pass

            # Bersihkan file log dan timing
            try:
                with open(SERVER_LOG_FILE, "w", encoding="utf-8") as f:
                    f.write("Sesi di-reset. Siap memulai eksperimen baru.\n")
            except Exception:
                pass

            timing_file = BASE_DIR / "logs" / "round_timing.json"
            if timing_file.exists():
                try:
                    timing_file.unlink()
                except Exception:
                    pass

            # Hasil run di results/runs TIDAK pernah dihapus oleh reset (hanya state live & log).

            # Reset status dan log pada ClientTracker
            ClientTracker.client_logs = {"vm2": "", "vm3": "", "vm4": ""}
            for k in ClientTracker.heartbeats:
                ClientTracker.heartbeats[k]["status"] = "online"
                ClientTracker.heartbeats[k]["detail"] = "Online (Standby)"
                ClientTracker.heartbeats[k]["current_round"] = 0
                ClientTracker.heartbeats[k]["epoch"] = 0
                ClientTracker.heartbeats[k]["batch"] = 0
                ClientTracker.heartbeats[k]["measured_duration"] = 0
                ClientTracker.heartbeats[k]["elapsed_in_round"] = 0

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "reset", "message": "Sesi live & log di-reset. Hasil run tersimpan permanen di results/runs"}).encode("utf-8"))
            return

        elif self.path == "/api/client/heartbeat":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            if body:
                try:
                    payload = json.loads(body.decode("utf-8"))
                    client_ip = self.client_address[0] if self.client_address else None
                    ClientTracker.register_heartbeat(payload, client_ip=client_ip)
                except Exception:
                    pass
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")
            return
        elif self.path == "/api/analysis/select":
            # {"label": "scaffold", "seed": 42, "run_id": "<id>" | "none" | null}; null = kembali otomatis (terbaru)
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8") or "{}")
                key = f"{d['label']}|{d['seed']}"
            except Exception:
                self._json({"status": "error", "message": "butuh label dan seed"}, 400)
                return
            sel = _load_selection()
            if d.get("run_id"):
                sel[key] = str(d["run_id"])
            else:
                sel.pop(key, None)
            _save_selection(sel)
            self._json({"status": "ok", "selection": sel})
            return
        elif self.path == "/api/queue":
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8") or "{}")
            except Exception:
                self._json({"status": "error", "message": "JSON tidak valid"}, 400)
                return
            code, res = _queue_action(d)
            self._json(res, code)
            return

        self.send_error(404, "Endpoint not found")

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.path = "/index.html"
            return super().do_GET()

        elif self.path == "/api/topology":
            topology_payload = {
                "cluster": {
                    "network_cidr": "10.34.100.0/24",
                    "protocol": "Flower gRPC (Port 8081) + Web UI HTTP (Port 8501)",
                    "total_nodes": 4,
                    "total_samples": (sum(hb.get("n_records") or 0 for hb in ClientTracker.heartbeats.values()) or None),
                    "orchestration": "100% Berbasis Docker (Ansible Automation)",
                    "privacy_mode": "Cross-Silo Zero Data Leakage (Hanya Bobot & Metrik)"
                },
                "server": SERVER_INFO,
                "clients": list(KNOWN_CLIENTS.values())
            }
            self._json(topology_payload)
            return

        elif self.path == "/api/export":
            runs = rs.list_runs()
            bench = build_benchmark(False, None)
            logs_content = ""
            if os.path.exists(SERVER_LOG_FILE):
                try:
                    with open(SERVER_LOG_FILE, "r", encoding="utf-8", errors="ignore") as f:
                        logs_content = f.read()[-30000:]
                except Exception:
                    pass
            payload = {
                "project": "ECG-FL Orchestrator (CardioPulse FL)",
                "export_time": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "total_runs": len(runs),
                "runs": runs,
                "benchmark": bench,
                "recent_logs": logs_content
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Disposition", 'attachment; filename="ecg_fl_experiment_export.json"')
            self.end_headers()
            self.wfile.write(json.dumps(payload, indent=2).encode("utf-8"))
            return

        elif self.path == "/api/status" or self.path.startswith("/api/status?"):
            try:
                _cs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("curve_seed", [""])[0]
                curve_seed = int(_cs) if _cs.strip() else None
            except ValueError:
                curve_seed = None
            def is_flower_server_active():
                if pm.server_process and pm.server_process.poll() is None:
                    return True
                try:
                    with socket.create_connection(("127.0.0.1", 8080), timeout=0.15):
                        return True
                except Exception:
                    pass
                try:
                    res = subprocess.run(["pgrep", "-f", "(src\\.server|server\\.py|run_benchmark)"], capture_output=True, text=True, timeout=0.5)
                    if res.returncode == 0 and res.stdout.strip():
                        return True
                except Exception:
                    pass
                now = time.time()
                active_hb = any((now - hb.get("last_seen", 0) < 15.0 and hb.get("status") in ["training", "evaluating"]) for hb in ClientTracker.heartbeats.values())
                if active_hb:
                    return True
                return False

            is_running = is_flower_server_active()
            clients_status, connected_count = ClientTracker.get_all_status(is_server_active=is_running)

            # Baca round_timing.json untuk waktu nyata tiap ronde
            timing_file = BASE_DIR / "logs" / "round_timing.json"
            timing_data = {}
            completed_durations = []
            if timing_file.exists():
                try:
                    with open(timing_file, "r") as f:
                        timing_data = json.load(f)
                        for r_k, r_v in timing_data.items():
                            if isinstance(r_v, dict) and "duration" in r_v and r_v["duration"] > 0:
                                completed_durations.append(float(r_v["duration"]))
                except Exception:
                    pass

            # Ekstrak current_round dari berbagai sumber (timing_file, heartbeat klien, results_store, dan server log)
            current_round = 0
            timing_round = run_round = 0
            all_strat_keys = list(STRATEGY_INFO.keys())
            completed_strats = set()
            active_strat = None
            strat_rounds = {}
            total_rounds = pm.config.get("num_rounds", 30)

            if timing_data:
                try:
                    valid_rounds = [int(k) for k in timing_data.keys() if str(k).isdigit()]
                    if valid_rounds:
                        timing_round = max(valid_rounds)   # file ini di-reset tiap sesi strategi
                except Exception:
                    pass

            # Periksa sesi aktif dari results_store
            active_run = None
            try:
                # Run berstatus "running" padahal proses server sudah mati (mis. VM/dasbor di-restart di tengah run)
                # harus dibereskan SEBELUM dibaca; kalau tidak, run hantu itu membuat is_running=True selamanya
                # dan tombol Mulai terkunci.
                if not is_running:
                    rs.mark_stale_running()
                runs = rs.list_runs()
                cand = ([r for r in runs if r.get("status") == "running"] or runs)[-1] if runs else None
                if cand:
                    active_run = cand
                    if cand.get("status") == "running":
                        is_running = True
                        if not active_strat:
                            active_strat = cand.get("strategy")
                        if cand.get("config", {}).get("num_rounds"):
                            total_rounds = cand["config"]["num_rounds"]
                    if cand.get("rounds"):
                        for rd in cand["rounds"]:
                            r_num = rd.get("round", 0)
                            if r_num > 0 and cand.get("status") == "running":
                                run_round = max(run_round, r_num)
                            if not completed_durations:
                                if rd.get("duration"):
                                    completed_durations.append(float(rd["duration"]))
                                elif rd.get("clients"):
                                    cdurs = [c.get("train_duration") or c.get("duration") for c in rd["clients"].values() if c.get("train_duration") or c.get("duration")]
                                    if cdurs:
                                        completed_durations.append(max(cdurs))
            except Exception:
                pass

            # Deteksi dari SERVER_LOG_FILE secara presisi untuk SEMUA strategi
            if os.path.exists(SERVER_LOG_FILE):
                try:
                    with open(SERVER_LOG_FILE, "r", encoding="utf-8", errors="ignore") as lf:
                        current_logged_strat = None
                        for line in lf:
                            line_upper = line.upper()
                            for sk in all_strat_keys:
                                if f"MEMULAI SESI FL: {sk.upper()}" in line_upper or f"STRATEGI '{sk.upper()}'" in line_upper:
                                    if current_logged_strat != sk or f"MEMULAI SESI FL: {sk.upper()}" in line_upper:
                                        strat_rounds[sk] = 0   # sesi baru -> hitung ulang dari 0
                                    current_logged_strat = sk
                                    active_strat = sk
                                if f"SELESAI SESI EKSPERIMEN: {sk.upper()}" in line_upper:
                                    completed_strats.add(sk)
                            if "Memulai Sesi FL:" in line and "(" in line and "Rounds)" in line:
                                try:
                                    r_total = int(line.split("(")[1].split()[0])
                                    total_rounds = r_total
                                except Exception:
                                    pass
                            for marker in ["[SERVER] Ronde ", "[ROUND ", "Ronde "]:
                                if marker in line:
                                    part = line.split(marker)[1].split()[0].split("|")[0].split("/")[0].strip("]:,")
                                    if part.isdigit():
                                        r_val = int(part)
                                        if current_logged_strat:
                                             strat_rounds[current_logged_strat] = max(strat_rounds.get(current_logged_strat, 0), r_val)
                                        break
                except Exception:
                    pass

            # Sinkronkan ronde & durasi dari heartbeat klien aktif
            client_rounds = []
            client_durations = []
            client_elapsed = 0.0
            for hb in ClientTracker.heartbeats.values():
                if (time.time() - hb.get("last_seen", 0)) < 10.0:
                    cr = hb.get("current_round", 0)
                    if cr > 0:
                        client_rounds.append(cr)
                    md = hb.get("measured_duration", 0)
                    if md > 0:
                        client_durations.append(float(md))
                    el = hb.get("elapsed_in_round", 0)
                    if el > client_elapsed:
                        client_elapsed = float(el)

            # Prioritas sumber round (jangan max dari semua sumber: log & heartbeat bisa berisi round metode SEBELUMNYA
            # pada batch "semua metode", sehingga tampilan macet di 30/30 saat metode berikutnya sudah berjalan)
            log_round = strat_rounds.get(active_strat, 0) if active_strat else 0
            if run_round or timing_round:
                current_round = max(run_round, timing_round)
            elif log_round:
                current_round = log_round
            elif client_rounds:
                current_round = max(client_rounds)

            if not completed_durations and client_durations:
                completed_durations.append(max(client_durations))

            if not active_strat:
                strat_raw = str(pm.config.get("strategy", "fedbn")).lower()
                first_s = strat_raw.split(",")[0].strip()
                if first_s in all_strat_keys:
                    active_strat = first_s

            # Metrik NYATA dari results/runs (hasil evaluasi model sungguhan di tiap klien)
            if not is_running:
                rs.mark_stale_running()
            metrics_history = build_metrics_history(active_strat)

            # Kalkulasi Estimasi Waktu Selesai (ETA) berdasarkan durasi NYATA
            elapsed_sec = int(time.time() - pm.start_time) if (is_running and pm.start_time) else int(client_elapsed)

            def format_duration(seconds: int) -> str:
                if seconds <= 0:
                    return "Selesai"
                h = seconds // 3600
                m = (seconds % 3600) // 60
                s = seconds % 60
                if h >= 24:
                    return f"{h // 24} hari {h % 24}j"
                if h > 0:
                    return f"{h}j {m}m"
                elif m > 0:
                    return f"{m}m {s}s"
                else:
                    return f"{s}s"

            current_round_start = timing_data.get(str(current_round), {}).get("start") if timing_data else None
            if not current_round_start and active_run and active_run.get("rounds"):
                for rd in reversed(active_run["rounds"]):
                    if rd.get("round") == current_round and rd.get("start"):
                        current_round_start = rd["start"]
                        break

            remaining_rounds = max(0, total_rounds - current_round)

            if len(completed_durations) >= 1:
                # 1 ronde atau lebih sudah selesai dan terukur secara nyata
                avg_sec_per_round = sum(completed_durations) / len(completed_durations)
                elapsed_in_current = (time.time() - current_round_start) if current_round_start else client_elapsed
                elapsed_in_current = max(0.0, elapsed_in_current)
                time_left_current = max(0.0, avg_sec_per_round - elapsed_in_current)
                # current_round = round yang SEDANG berjalan: sisa = sisa waktu round ini + round setelahnya
                eta_seconds = int(remaining_rounds * avg_sec_per_round + time_left_current)

                speed_formatted = f"{avg_sec_per_round:.1f} s/rd"
                if not is_running and remaining_rounds <= 0:
                    eta_formatted = "Pelatihan Selesai"
                else:
                    eta_formatted = f"~{format_duration(max(eta_seconds, 1))} ({remaining_rounds + 1} rd tersisa)"
            elif is_running and current_round > 0:
                # Sedang mengukur waktu ronde berjalan
                avg_sec_per_round = 0.0
                eta_seconds = 0
                elapsed_now = int(client_elapsed or (time.time() - current_round_start if current_round_start else (time.time() - pm.start_time if pm.start_time else 0)))
                speed_formatted = "Mengukur..."
                eta_formatted = f"Mengukur Ronde {current_round}... ({elapsed_now}s)"
            elif is_running:
                avg_sec_per_round = 0.0
                eta_seconds = 0
                speed_formatted = "Inisialisasi..."
                eta_formatted = "Menunggu ronde 1..."
            else:
                avg_sec_per_round = 0.0
                eta_seconds = 0
                speed_formatted = "--"
                eta_formatted = "Pelatihan Selesai" if (current_round >= total_rounds and total_rounds > 0) else "Siap dimulai"

            if is_running and not pm.start_time and active_run and active_run.get("status") == "running" and active_run.get("started_at"):
                elapsed_sec = int(time.time() - active_run["started_at"])   # dasbor di-restart / run dari run_all.sh
            elapsed_formatted = (format_duration(elapsed_sec) if elapsed_sec > 0 else "baru mulai") if is_running else "--"

            # ETA seluruh batch ("semua metode berurutan" / daftar metode): sisa metode x round x rata-rata detik/round
            batch = _strategy_list(pm.config.get("strategy"))
            if batch == ["all"]:
                batch = list(STRATEGY_INFO)
            # Sesi batch = seed x metode (urutan seed-dulu, sama dengan src/server.py)
            b_seeds = pm.config.get("seeds") or [pm.config.get("seed", 42)]
            sessions = [(sd, m) for sd in b_seeds for m in batch]
            active_seed = (active_run or {}).get("config", {}).get("seed") if is_running else None
            if active_seed not in b_seeds:
                active_seed = b_seeds[0]
            sess_idx = sessions.index((active_seed, active_strat)) if (active_seed, active_strat) in sessions else None
            sessions_left = (len(sessions) - sess_idx - 1) if (is_running and sess_idx is not None) else 0
            batch_eta_seconds = None
            batch_eta_formatted = ""
            if is_running and sessions_left > 0 and avg_sec_per_round > 0:
                batch_eta_seconds = int(eta_seconds + sessions_left * total_rounds * avg_sec_per_round)
                what = f"{sessions_left + 1} metode" if len(b_seeds) == 1 else f"{sessions_left + 1} run lagi ({len(batch)} metode x {len(b_seeds)} seed)"
                batch_eta_formatted = f"~{format_duration(batch_eta_seconds)} untuk {what}"

            # Benchmark dibangun dari hasil run NYATA di results/runs (bukan data sintetis)
            benchmark_data = build_benchmark(is_running, active_strat)

            # Penentuan fase eksekusi real-time (Broadcasting, Local Training, Server Aggregating, Standby)
            now = time.time()
            if is_running:
                is_any_training = any(hb.get("status") in ["training", "evaluating"] for hb in ClientTracker.heartbeats.values())
                if is_any_training:
                    phase = "Local Training on Clients"
                    phase_idx = 2
                elif current_round > 0 and (now - (current_round_start or now) > 8.0):
                    phase = "Server Aggregating"
                    phase_idx = 3
                else:
                    phase = "Broadcasting Global Weights"
                    phase_idx = 1
            else:
                phase = "Standby"
                phase_idx = 0

            # Kalkulasi persentase ronde lokal berjalan (batch % across active clients)
            local_batch_pct = 0
            training_batches = [(hb.get("batch", 0), hb.get("total_batches", 0)) for hb in ClientTracker.heartbeats.values() if hb.get("total_batches", 0) > 0]
            if training_batches:
                tot_b = sum(b[0] for b in training_batches)
                tot_max = sum(b[1] for b in training_batches)
                if tot_max > 0:
                    local_batch_pct = min(100, int((tot_b / tot_max) * 100))
            elif is_running:
                local_batch_pct = 20 if phase_idx == 1 else (90 if phase_idx == 3 else 0)

            _SRV_TELE = _telemetry.snapshot()   # RAM/CPU server nyata (dari /proc host)
            status_payload = {
                "status": "running" if is_running else "idle",
                "is_running": is_running,
                "backend_status": "busy" if is_running else "online",
                "server_status": "running" if is_running else "idle",
                "server_time": time.strftime("%H:%M:%S WIB"),
                "server_timestamp": time.time(),
                "phase": phase,
                "phase_index": phase_idx,
                "local_batch_pct": local_batch_pct,
                "queue": _queue_load(),
                "server_node": {
                    "id": SERVER_INFO["id"],
                    "name": SERVER_INFO["name"],
                    "ip": SERVER_INFO["ip"],
                    "role": SERVER_INFO["role"],
                    "grpc_port": SERVER_INFO["grpc_port"],
                    "dashboard_port": SERVER_INFO["dashboard_port"],
                    "container": SERVER_INFO["container"],
                    "mounts": SERVER_INFO["mounts"],
                    "ram_percent": _SRV_TELE["ram_percent"],
                    "ram_gb": _SRV_TELE["ram_gb"],
                    "ram_total_gb": _SRV_TELE["ram_total_gb"],
                    "cpu_percent": _SRV_TELE["cpu_percent"],
                    "status": "training" if is_running else "online",
                    "status_label": f"Pelatihan Aktif ({active_strat.upper() if active_strat else 'FL'})" if is_running else "Online (Standby)",
                    "current_round": current_round,
                    "total_rounds": total_rounds,
                    "active_strategy": active_strat or pm.config.get("strategy", "fedbn")
                },
                "current_round": current_round,
                "total_rounds": total_rounds,
                "strategy": active_strat or pm.config.get("strategy", "fedbn"),
                "clients": clients_status,
                "connected_count": connected_count,
                "connected_clients": connected_count,
                "total_clients": len(KNOWN_CLIENTS),
                "metrics": metrics_history,
                "benchmark": benchmark_data,
                "strategy_comparison": build_strategy_comparison_curves(curve_seed),
                "eta_seconds": eta_seconds,
                "eta_formatted": eta_formatted,
                "batch_eta_seconds": batch_eta_seconds,
                "batch_eta_formatted": batch_eta_formatted,
                "batch_methods": batch,
                "batch_index": (sess_idx + 1) if sess_idx is not None else None,
                "batch_total": len(sessions),
                "batch_seeds": b_seeds,
                "batch_seed": active_seed,
                "elapsed_seconds": elapsed_sec,
                "elapsed_formatted": elapsed_formatted,
                "speed_formatted": speed_formatted,
                "avg_round_duration": round(avg_sec_per_round, 1) if avg_sec_per_round > 0 else None,
            }

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(status_payload).encode("utf-8"))
            return

        elif self.path.startswith("/api/logs"):
            parsed_url = urllib.parse.urlparse(self.path)
            query_params = urllib.parse.parse_qs(parsed_url.query)
            source = query_params.get("source", ["server"])[0].lower()

            server_log = "Menunggu sesi training dimulai..."
            if os.path.exists(SERVER_LOG_FILE):
                try:
                    with open(SERVER_LOG_FILE, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                        server_log = "".join(lines[-80:])
                except Exception as e:
                    server_log = f"Error membaca log server: {e}"

            if source == "server":
                logs = server_log
            elif source in ClientTracker.client_logs:
                client_log = ClientTracker.get_client_log(source)
                if client_log:
                    logs = client_log
                else:
                    client_name = KNOWN_CLIENTS.get(source, {}).get("name", source.upper())
                    logs = f"Menunggu log dari {client_name}...\n(Klien belum aktif atau belum mengirim data)"
            elif source == "all":
                combined = []
                combined.append("=== [SERVER ORCHESTRATOR LOGS] ===")
                combined.append(server_log.strip())
                for ckey, cinfo in KNOWN_CLIENTS.items():
                    clog = ClientTracker.get_client_log(ckey)
                    combined.append(f"\n=== [{cinfo['name']} LOGS] ===")
                    if clog:
                        combined.append(clog.strip())
                    else:
                        combined.append("Belum ada log diterima dari klien ini.")
                logs = "\n".join(combined)
            else:
                logs = server_log

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"logs": logs, "source": source}).encode("utf-8"))
            return

        elif self.path.startswith("/api/download-model"):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            tag = (q.get("tag") or ["best"])[0]
            run_id = (q.get("run") or q.get("run_id") or [None])[0]
            strategy = (q.get("strategy") or [None])[0]
            if not run_id:
                cands = [r for r in rs.list_runs()
                         if (not strategy or r.get("strategy") == strategy) and tag in r.get("models", {})]
                run_id = cands[-1]["run_id"] if cands else None
            path = rs.model_path(run_id, tag) if run_id else None
            if not path:
                self.send_error(404, "Belum ada model hasil training yang tersimpan (jalankan eksperimen sampai ada ronde selesai).")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", f'attachment; filename="{run_id}_{tag}.pt"')
            self.send_header("Content-Length", str(os.path.getsize(path)))
            self.end_headers()
            with open(path, "rb") as f:
                self.wfile.write(f.read())
            return

        elif self.path.startswith("/api/download-metrics"):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            run_id = (q.get("run") or q.get("run_id") or [None])[0]
            if not run_id:
                runs = rs.list_runs()
                run_id = runs[-1]["run_id"] if runs else None
            if not run_id:
                self.send_error(404, "Run ID tidak ditemukan")
                return
            run_dir = rs.RUNS_DIR / run_id
            metrics_path = run_dir / rs.METRICS_FILE
            if not metrics_path.exists():
                self.send_error(404, "File metrics.json tidak ditemukan untuk run ini")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Disposition", f'attachment; filename="{run_id}_metrics.json"')
            self.send_header("Content-Length", str(os.path.getsize(metrics_path)))
            self.end_headers()
            with open(metrics_path, "rb") as f:
                self.wfile.write(f.read())
            return

        elif self.path == "/api/queue":
            self._json(_queue_load())
            return
        elif self.path == "/api/metrics":
            strat = _first_strategy(pm.config.get("strategy"))
            hist = build_metrics_history(strat)
            self._json(hist)
            return

        elif self.path == "/api/strategies":
            self._json({"strategies": STRATEGY_INFO})
            return

        elif self.path == "/api/runs":
            runs = []
            for r in rs.list_runs():
                done = [rd for rd in r.get("rounds", []) if "global" in rd]
                last = done[-1]["global"] if done else {}
                scored = [(rd["global"].get("f1_macro"), rd["round"]) for rd in done if rd["global"].get("f1_macro") is not None]
                best_f1, best_round = max(scored) if scored else (None, None)
                run_dir = rs.RUNS_DIR / r["run_id"]
                has_best = (run_dir / "best.pt").exists()
                has_final = (run_dir / "final.pt").exists()
                runs.append({
                    "run_id": r["run_id"],
                    "strategy": r["strategy"],
                    "status": r.get("status"),
                    "started_at": r.get("started_at"),
                    "finished_at": r.get("finished_at"),
                    "rounds_done": len(done),
                    "config": r.get("config"),
                    "models": r.get("models"),
                    "best_f1": best_f1,
                    "best_round": best_round,
                    "final_loss": last.get("val_loss"),
                    "final_f1": last.get("f1_macro"),
                    "final_auroc": last.get("auroc"),
                    "has_best_model": has_best,
                    "has_final_model": has_final,
                })
            # Urutkan dari yang terbaru (descending)
            runs.sort(key=lambda x: x.get("started_at") or 0, reverse=True)
            self._json({"runs": runs, "total_runs": len(runs)})
            return

        elif self.path.startswith("/api/runs/"):
            run = rs.load_run(self.path[len("/api/runs/"):].split("?")[0])
            if not run:
                self.send_error(404, "Run tidak ditemukan")
                return
            self._json(run)
            return

        elif self.path == "/api/analysis" or self.path.startswith("/api/analysis?"):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            def _ints(key):
                vals = [v for x in q.get(key, []) for v in x.split(",") if v.strip()]
                try:
                    return [int(v) for v in vals] or None
                except ValueError:
                    return None
            one = lambda key: (_ints(key) or [None])[0]
            msel = [v for x in q.get("methods", []) for v in x.split(",") if v.strip()] or None
            self._json(build_analysis(seeds=_ints("seeds"), rounds=one("rounds"), width=one("width"),
                                      methods_sel=msel, complete=q.get("complete", ["1"])[0] != "0"))
            return
        elif self.path == "/api/benchmark":
            running = bool(pm.server_process and pm.server_process.poll() is None)
            self._json({
                "status": "ok",
                "active_strategy": pm.config.get("strategy", "fedbn"),
                "benchmark": build_benchmark(running, _first_strategy(pm.config.get("strategy"))),
                "strategies": STRATEGY_INFO,
            })
            return

        # Static file routing
        if self.path.startswith("/static/") or self.path == "/" or self.path == "/index.html":
            if self.path in ("/", "/index.html"):
                full_path = os.path.join(STATIC_DIR, "index.html")
            else:
                rel_path = self.path[len("/static/"):].split("?")[0]
                full_path = os.path.join(STATIC_DIR, rel_path)

            if os.path.exists(full_path) and os.path.isfile(full_path):
                self.send_response(200)
                content_type, _ = mimetypes.guess_type(full_path)
                self.send_header("Content-Type", content_type or "application/octet-stream")
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Expires", "0")
                self.end_headers()
                with open(full_path, "rb") as f:
                    self.wfile.write(f.read())
                return

        return super().do_GET()


def run():
    print(f"🏥 CardioPulse FL Minimalist Dashboard Server active on http://{HOST}:{PORT}")
    server_address = (HOST, PORT)
    httpd = ThreadingHTTPServer(server_address, CardioPulseHTTPHandler)
    threading.Thread(target=_queue_worker, daemon=True, name="run-queue").start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        if pm.server_process and pm.server_process.poll() is None:
            pm.server_process.terminate()
        httpd.server_close()


if __name__ == "__main__":
    run()
