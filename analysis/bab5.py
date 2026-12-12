"""Tabel Bab 5 dari run utama. Dipanggil oleh analysis/summarize.py (lihat docstring di sana).

Semua angka dari results/runs/*/metrics.json dan results/baselines/*.json; tidak ada angka tetap.
Round terbaik tiap run dipilih dari Macro-F1 VALIDASI global; metrik UJI dilaporkan pada round itu.
Rata-rata ± SD = antar seed (SD sampel, ddof=1). Selisih berpasangan: uji t berpasangan per seed, IK95% dari t.
"""
import json
import math
from pathlib import Path

import numpy as np

import common as cm

METRICS = [("f1", "test_f1_macro", "Macro-F1 uji"), ("auroc", "test_auroc", "Macro-AUROC uji"),
           ("f1_tuned", "test_f1_macro_tuned", "Macro-F1 uji (threshold per kelas)")]


def _nan(x):
    return float("nan") if x is None else float(x)


def _pm(m, sd):
    return cm.fmt_ms(m, sd)


def _ci_text(d, lo, hi):
    return "-" if math.isnan(d) else f"{cm.fmt_id(d, signed=True)} ({cm.fmt_id(lo, signed=True)} s.d. {cm.fmt_id(hi, signed=True)})"


def _per_run(run):
    """Angka satu run pada round terbaik + waktu & komunikasi rata-rata per round."""
    b = cm.best_round(run)
    g = b["global"]
    rds = run.get("rounds", [])
    durs = [r["duration"] for r in rds if r.get("duration") is not None]
    up = [r["upload_mib_total"] for r in rds if r.get("upload_mib_total") is not None]
    down = [r["download_mib_total"] for r in rds if r.get("download_mib_total") is not None]
    up_c, down_c = [], []
    for r in rds:
        cl = r.get("clients") or {}
        u = [c.get("upload_mib") for c in cl.values() if c.get("upload_mib") is not None]
        if u:
            up_c.append(sum(u) / len(u))
        elif r.get("upload_mib_total") is not None and cl:
            up_c.append(r["upload_mib_total"] / len(cl))
        dl = r.get("download_mib_per_client")
        if dl:
            down_c.append(sum(dl) / len(dl))
        elif r.get("download_mib_total") is not None and cl:
            down_c.append(r["download_mib_total"] / len(cl))
    return {
        "run_id": run["run_id"], "best_round": b["round"],
        "f1": _nan(g.get("test_f1_macro")), "auroc": _nan(g.get("test_auroc")),
        "f1_tuned": _nan(g.get("test_f1_macro_tuned")),
        "clients": {d: {"f1": _nan(c.get("test_f1_macro")), "auroc": _nan(c.get("test_auroc")),
                        "per_class": c.get("test_per_class_f1") or {}}
                    for d, c in (b.get("clients") or {}).items()},
        "curve": {int(r["round"]): (r.get("global") or {}).get("f1_macro") for r in rds},
        "sec_round": float(np.mean(durs)) if durs else float("nan"),
        "sec_total": float(np.sum(durs)) if durs else float("nan"), "n_dur": len(durs),
        "up": float(np.mean(up)) if up else float("nan"), "down": float(np.mean(down)) if down else float("nan"),
        "up_c": float(np.mean(up_c)) if up_c else float("nan"), "down_c": float(np.mean(down_c)) if down_c else float("nan"),
    }


def _load_baselines(bdir):
    """{'central'|'lokal': {seed: {f1, auroc, f1_tuned, clients}}} dari file lebar 64 seed 67-69."""
    out = {"central": {}, "lokal": {}}
    bdir = Path(bdir)
    if not bdir.exists():
        return out

    def read(name):
        f = bdir / name
        if not f.exists():
            return None
        d = json.loads(f.read_text(encoding="utf-8"))
        if int(d.get("args", {}).get("base_filters", 64)) != cm.MAIN_WIDTH:
            return None
        return d["best"]

    for s in cm.MAIN_SEEDS:
        b = read(f"central-seed{s}.json")
        if b:
            out["central"][s] = {"f1": _nan(b.get("test_f1_macro")), "auroc": _nan(b.get("test_auroc")),
                                 "f1_tuned": _nan(b.get("test_f1_tuned")),
                                 "clients": {c: {"f1": _nan(v.get("f1_macro")), "auroc": _nan(v.get("auroc"))}
                                             for c, v in (b.get("per_client_test") or {}).items()}}
        loc = {c: read(f"local-{c}-seed{s}.json") for c in cm.CLIENTS}
        if all(loc.values()):
            pc = {c: loc[c]["per_client_test"][c] for c in cm.CLIENTS}
            w = [pc[c].get("n_test") for c in cm.CLIENTS]
            w = w if all(w) else [1] * len(cm.CLIENTS)   # file lama tanpa n_test: rata-rata sederhana

            def avg(k):
                v = [_nan(pc[c].get(k)) for c in cm.CLIENTS]
                return float(np.average(v, weights=w)) if not any(math.isnan(x) for x in v) else float("nan")
            out["lokal"][s] = {"f1": avg("f1_macro"), "auroc": avg("auroc"), "f1_tuned": avg("f1_tuned"),
                               "weighted_by_n_test": len(set(w)) > 1 or w[0] != 1,
                               "clients": {c: {"f1": _nan(pc[c].get("f1_macro")), "auroc": _nan(pc[c].get("auroc"))}
                                           for c in cm.CLIENTS}}
    return out


def write_bab5_tables(runs_dir, out_dir, baselines_dir):
    out_dir = Path(out_dir)
    by, sel = cm.load_main_runs(runs_dir)
    if not by:
        print("Belum ada run utama yang selesai; tabel Bab 5 tidak dibuat.")
        return {}
    R = {m: {s: _per_run(r) for s, r in seeds.items()} for m, seeds in by.items()}
    methods = [m for m in cm.METHODS if m in R]
    print("Run terpilih" + (f" ({len(sel)} sel diatur di analysis_selection.json)" if sel else "") + ":")
    for m in methods:
        print(f"  {cm.METHOD_LABEL[m]:11s} " + ", ".join(f"{s}:{v['run_id']}" for s, v in R[m].items()))
    kurang = [f"{cm.METHOD_LABEL[m]} ({len(R.get(m, {}))}/3 seed)" for m in cm.METHODS if len(R.get(m, {})) < 3]
    if kurang:
        print("⚠️ Belum lengkap: " + ", ".join(kurang))
    B = _load_baselines(baselines_dir)
    files = {}

    # ---------- Tabel 5.1 ----------
    rows = []
    for m in methods:
        ref = cm.reference_of(m)
        r = {"metode": m, "label": cm.METHOD_LABEL[m], "n_seed": len(R[m]), "seed": ";".join(map(str, R[m])),
             "round_terbaik": ";".join(str(v["best_round"]) for v in R[m].values()),
             "pembanding": "" if m == "fedavg" else ref}
        for key, _, _ in METRICS:
            r[f"{key}_mean"], r[f"{key}_sd"], _ = cm.mean_sd([v[key] for v in R[m].values()])
            if m != "fedavg" and ref in R:
                n, d, lo, hi, p = cm.paired({s: v[key] for s, v in R[m].items()}, {s: v[key] for s, v in R[ref].items()})
            else:
                n, d, lo, hi, p = 0, float("nan"), float("nan"), float("nan"), float("nan")
            r.update({f"{key}_n_pasangan": n, f"{key}_selisih": d, f"{key}_ik95_bawah": lo,
                      f"{key}_ik95_atas": hi, f"{key}_p": p})
        rows.append(r)
    for name, lab in (("central", "Pelatihan terpusat"), ("lokal", "Pelatihan lokal (rata-rata 3 client)")):
        if B[name]:
            r = {"metode": name, "label": lab, "n_seed": len(B[name]), "seed": ";".join(map(str, B[name])),
                 "round_terbaik": "", "pembanding": ""}
            for key, _, _ in METRICS:
                r[f"{key}_mean"], r[f"{key}_sd"], _ = cm.mean_sd([v[key] for v in B[name].values()])
            rows.append(r)
    cols = ["metode", "label", "n_seed", "seed", "round_terbaik", "pembanding"]
    for key, _, _ in METRICS:
        cols += [f"{key}_mean", f"{key}_sd", f"{key}_n_pasangan", f"{key}_selisih", f"{key}_ik95_bawah",
                 f"{key}_ik95_atas", f"{key}_p"]
    text = {}
    for key, _, _ in METRICS:
        text[f"{key}_teks"] = (lambda r, k=key: _pm(r.get(f"{k}_mean"), r.get(f"{k}_sd")))
        text[f"{key}_selisih_teks"] = (lambda r, k=key: _ci_text(_nan(r.get(f"{k}_selisih")), _nan(r.get(f"{k}_ik95_bawah")),
                                                                 _nan(r.get(f"{k}_ik95_atas"))))
        text[f"{key}_p_teks"] = (lambda r, k=key: cm.fmt_id(_nan(r.get(f"{k}_p"))))
    files["5_1"] = cm.write_csv(out_dir / "tabel_5_1_global.csv", rows, cols, text)
    print("\nTabel 5.1 (rata-rata ± SD antar seed; selisih vs pembanding, IK95%, p):")
    for r in rows:
        print(f"  {r['label']:36s} F1 {text['f1_teks'](r):17s} AUROC {text['auroc_teks'](r):17s} "
              f"F1-thr {text['f1_tuned_teks'](r):17s}" +
              (f" | vs {cm.METHOD_LABEL[r['pembanding']]}: {text['f1_selisih_teks'](r)}, p={text['f1_p_teks'](r)}"
               if r.get("pembanding") else ""))
    if B["lokal"] and not all(v.get("weighted_by_n_test") for v in B["lokal"].values()):
        print("  (catatan: sebagian baseline lokal tanpa n_test, dirata-rata sederhana)")

    # ---------- Tabel 5.2 ----------
    rows = []
    for m in methods:
        for c in cm.CLIENTS:
            f1 = cm.mean_sd([v["clients"].get(c, {}).get("f1") for v in R[m].values()])
            au = cm.mean_sd([v["clients"].get(c, {}).get("auroc") for v in R[m].values()])
            rows.append({"metode": m, "label": cm.METHOD_LABEL[m], "client": c, "n_seed": f1[2],
                         "f1_mean": f1[0], "f1_sd": f1[1], "auroc_mean": au[0], "auroc_sd": au[1]})
    for name, lab in (("central", "Pelatihan terpusat"), ("lokal", "Pelatihan lokal")):
        for c in cm.CLIENTS:
            if B[name]:
                f1 = cm.mean_sd([v["clients"].get(c, {}).get("f1") for v in B[name].values()])
                au = cm.mean_sd([v["clients"].get(c, {}).get("auroc") for v in B[name].values()])
                rows.append({"metode": name, "label": lab, "client": c, "n_seed": f1[2],
                             "f1_mean": f1[0], "f1_sd": f1[1], "auroc_mean": au[0], "auroc_sd": au[1]})
    files["5_2"] = cm.write_csv(out_dir / "tabel_5_2_per_client.csv", rows,
                                ["metode", "label", "client", "n_seed", "f1_mean", "f1_sd", "auroc_mean", "auroc_sd"],
                                {"f1_teks": lambda r: _pm(r["f1_mean"], r["f1_sd"]),
                                 "auroc_teks": lambda r: _pm(r["auroc_mean"], r["auroc_sd"])})
    print("\nTabel 5.2 Macro-F1 uji per client (rata-rata ± SD):")
    for m in [r for r in dict.fromkeys((r["metode"], r["label"]) for r in rows)]:
        cells = [r for r in rows if r["metode"] == m[0]]
        print(f"  {m[1]:22s} " + " | ".join(f"{cm.CLIENT_LABEL[r['client']]} {_pm(r['f1_mean'], r['f1_sd'])}" for r in cells))

    # ---------- Tabel 5.3 ----------
    rows = []
    for m in methods:
        curve = _mean_curve(R[m])
        if not curve:
            continue
        rr = sorted(curve)
        best_r = max(rr, key=lambda k: curve[k])
        best_v = curve[best_r]
        r90 = next((k for k in rr if curve[k] >= 0.9 * best_v), None)
        rows.append({"metode": m, "label": cm.METHOD_LABEL[m], "n_seed": len(R[m]),
                     "f1_val_round_1": curve.get(1, float("nan")), "f1_val_round_30": curve.get(cm.MAIN_ROUNDS, float("nan")),
                     "round_terbaik": best_r, "f1_val_terbaik": best_v, "round_90persen": r90})
    cols = ["metode", "label", "n_seed", "f1_val_round_1", "f1_val_round_30", "round_terbaik", "f1_val_terbaik", "round_90persen"]
    files["5_3"] = cm.write_csv(out_dir / "tabel_5_3_kurva.csv", rows, cols,
                                {f"{k}_teks": (lambda r, k=k: cm.fmt_id(r[k])) for k in ("f1_val_round_1", "f1_val_round_30", "f1_val_terbaik")})
    print("\nTabel 5.3 kurva Macro-F1 validasi (rata-rata 3 seed):")
    for r in rows:
        print(f"  {r['label']:11s} r1 {cm.fmt_id(r['f1_val_round_1'])} | r30 {cm.fmt_id(r['f1_val_round_30'])} | "
              f"terbaik {cm.fmt_id(r['f1_val_terbaik'])} di round {r['round_terbaik']} | 90% di round {r['round_90persen']}")

    # ---------- Tabel 5.5 ----------
    rows = []
    for m in methods:
        sr = cm.mean_sd([v["sec_round"] for v in R[m].values()])
        st = cm.mean_sd([v["sec_total"] for v in R[m].values()])
        r = {"metode": m, "label": cm.METHOD_LABEL[m], "n_seed": sr[2],
             "n_round_terukur": ";".join(str(v["n_dur"]) for v in R[m].values()),
             "detik_per_round_mean": sr[0], "detik_per_round_sd": sr[1], "detik_total_mean": st[0], "detik_total_sd": st[1]}
        for refm, tag in (("fedavg", "fedavg"), ("fedavg-sgd", "fedavg_sgd")):
            if refm in R and (refm == "fedavg" or m == "scaffold") and m != refm:
                ref = cm.mean_sd([v["sec_round"] for v in R[refm].values()])[0]
                r[f"selisih_detik_per_round_vs_{tag}"] = sr[0] - ref
                r[f"rasio_vs_{tag}"] = sr[0] / ref if ref else float("nan")
        rows.append(r)
    cols = ["metode", "label", "n_seed", "n_round_terukur", "detik_per_round_mean", "detik_per_round_sd", "detik_total_mean",
            "detik_total_sd", "selisih_detik_per_round_vs_fedavg", "rasio_vs_fedavg",
            "selisih_detik_per_round_vs_fedavg_sgd", "rasio_vs_fedavg_sgd"]
    files["5_5"] = cm.write_csv(out_dir / "tabel_5_5_waktu.csv", rows, cols, {
        "detik_per_round_teks": lambda r: cm.fmt_ms(r["detik_per_round_mean"], r["detik_per_round_sd"], 1),
        "menit_total_teks": lambda r: cm.fmt_ms(r["detik_total_mean"] / 60, r["detik_total_sd"] / 60, 1),
        "rasio_vs_fedavg_teks": lambda r: cm.fmt_id(r.get("rasio_vs_fedavg"), 2),
        "rasio_vs_fedavg_sgd_teks": lambda r: cm.fmt_id(r.get("rasio_vs_fedavg_sgd"), 2)})
    print("\nTabel 5.5 waktu per round:")
    for r in rows:
        print(f"  {r['label']:11s} {cm.fmt_ms(r['detik_per_round_mean'], r['detik_per_round_sd'], 1)} detik/round, "
              f"total {cm.fmt_id(r['detik_total_mean'] / 60, 1)} menit"
              + (f", rasio vs FedAvg {cm.fmt_id(r.get('rasio_vs_fedavg'), 2)}" if r.get("rasio_vs_fedavg") is not None else "")
              + (f", vs FedAvg-SGD {cm.fmt_id(r.get('rasio_vs_fedavg_sgd'), 2)}" if r.get("rasio_vs_fedavg_sgd") is not None else ""))

    # ---------- Tabel 5.6 ----------
    rows = []
    ref_up = cm.mean_sd([v["up"] for v in R["fedavg"].values()])[0] if "fedavg" in R else float("nan")
    ref_down = cm.mean_sd([v["down"] for v in R["fedavg"].values()])[0] if "fedavg" in R else float("nan")
    for m in methods:
        up = cm.mean_sd([v["up"] for v in R[m].values()])[0]
        down = cm.mean_sd([v["down"] for v in R[m].values()])[0]
        rows.append({"metode": m, "label": cm.METHOD_LABEL[m],
                     "unggah_mib_per_round": up, "unduh_mib_per_round": down,
                     "unggah_mib_per_client": cm.mean_sd([v["up_c"] for v in R[m].values()])[0],
                     "unduh_mib_per_client": cm.mean_sd([v["down_c"] for v in R[m].values()])[0],
                     "rasio_unggah_vs_fedavg": up / ref_up if ref_up else float("nan"),
                     "rasio_unduh_vs_fedavg": down / ref_down if ref_down else float("nan")})
    cols = ["metode", "label", "unggah_mib_per_round", "unduh_mib_per_round", "unggah_mib_per_client",
            "unduh_mib_per_client", "rasio_unggah_vs_fedavg", "rasio_unduh_vs_fedavg"]
    files["5_6"] = cm.write_csv(out_dir / "tabel_5_6_komunikasi.csv", rows, cols,
                                {f"{k}_teks": (lambda r, k=k: cm.fmt_id(r[k], 2)) for k in cols[2:]})
    print("\nTabel 5.6 komunikasi per round (total 3 client, MiB):")
    for r in rows:
        print(f"  {r['label']:11s} unggah {cm.fmt_id(r['unggah_mib_per_round'], 2)} | unduh {cm.fmt_id(r['unduh_mib_per_round'], 2)} "
              f"| rasio vs FedAvg {cm.fmt_id(r['rasio_unggah_vs_fedavg'], 2)} / {cm.fmt_id(r['rasio_unduh_vs_fedavg'], 2)}")

    # ---------- F1 per kelas ----------
    from src.preprocessing.dataset import DIAGNOSTIC_CLASSES as C
    per = {}
    for m in methods:
        per[m] = {}
        for k in C:
            seed_vals = []
            for v in R[m].values():
                cv = [v["clients"][c]["per_class"].get(k) for c in v["clients"]]
                cv = [x for x in cv if x is not None]
                if cv:
                    seed_vals.append(sum(cv) / len(cv))   # rata-rata antar client ...
            per[m][k] = (cm.mean_sd(seed_vals)[0], len(seed_vals))   # ... lalu antar seed
    rows = []
    for m in methods:
        diffs = {}
        for k in C:
            f, n = per[m][k]
            d = f - per["fedavg"][k][0] if "fedavg" in per and m != "fedavg" else float("nan")
            if not math.isnan(d):
                diffs[k] = d
            rows.append({"metode": m, "label": cm.METHOD_LABEL[m], "kelas": k, "n_seed": n, "f1_uji": f,
                         "selisih_vs_fedavg": d, "tanda": ""})
        up_ = sorted(diffs, key=lambda k: -diffs[k])[:5]
        down_ = sorted(diffs, key=lambda k: diffs[k])[:5]
        for r in rows:
            if r["metode"] == m and r["kelas"] in up_ and diffs[r["kelas"]] > 0:
                r["tanda"] = f"naik-{up_.index(r['kelas']) + 1}"
            elif r["metode"] == m and r["kelas"] in down_ and diffs[r["kelas"]] < 0:
                r["tanda"] = f"turun-{down_.index(r['kelas']) + 1}"
    files["kelas"] = cm.write_csv(out_dir / "f1_per_kelas.csv", rows,
                                  ["metode", "label", "kelas", "n_seed", "f1_uji", "selisih_vs_fedavg", "tanda"],
                                  {"f1_uji_teks": lambda r: cm.fmt_id(r["f1_uji"]),
                                   "selisih_teks": lambda r: cm.fmt_id(r["selisih_vs_fedavg"], signed=True)})
    print("\nF1 per kelas: 5 kelas paling naik / turun vs FedAvg:")
    for m in methods:
        if m == "fedavg":
            continue
        mr = [r for r in rows if r["metode"] == m and r["tanda"]]
        naik = [f"{r['kelas']} {cm.fmt_id(r['selisih_vs_fedavg'], signed=True)}" for r in sorted(mr, key=lambda r: r["tanda"]) if r["tanda"].startswith("naik")]
        turun = [f"{r['kelas']} {cm.fmt_id(r['selisih_vs_fedavg'], signed=True)}" for r in sorted(mr, key=lambda r: r["tanda"]) if r["tanda"].startswith("turun")]
        print(f"  {cm.METHOD_LABEL[m]:11s} naik: {', '.join(naik) or '-'} | turun: {', '.join(turun) or '-'}")

    print("\nFile: " + ", ".join(p.name for p in files.values()))
    return files


def _mean_curve(seed_runs):
    """Kurva rata-rata antar seed per round (hanya round yang ada di semua seed)."""
    curves = [v["curve"] for v in seed_runs.values()]
    common_r = set.intersection(*[{k for k, x in c.items() if x is not None} for c in curves]) if curves else set()
    return {k: float(np.mean([c[k] for c in curves])) for k in sorted(common_r)}
