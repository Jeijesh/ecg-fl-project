"""Split per pasien (70/15/15) yang disimpan ke file JSON.

File split hanya berisi nama rekaman (record_id), bukan data pasien, sehingga aman
dibagikan. Semua metode FL dan semua seed model memakai split yang persis sama.
"""

import json
import os

import numpy as np

DEFAULT_SPLIT_DIR = os.environ.get("SPLIT_DIR", "splits")


def patient_split(patient_ids, fractions=(0.70, 0.15, 0.15), seed=42):
    """Bagi indeks sampel per pasien: satu pasien hanya ada di satu bagian."""
    uniq = np.array(sorted(set(patient_ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_tr = int(round(n * fractions[0]))
    n_va = int(round(n * fractions[1]))
    tr = set(str(p) for p in uniq[:n_tr])
    va = set(str(p) for p in uniq[n_tr:n_tr + n_va])
    idx = {"train": [], "val": [], "test": []}
    for i, p in enumerate(patient_ids):
        key = "train" if p in tr else ("val" if p in va else "test")
        idx[key].append(i)
    return idx


def split_path(dataset_name, out_dir=None, seed=42):
    return os.path.join(out_dir or DEFAULT_SPLIT_DIR, f"{dataset_name}_split_seed{seed}.json")


def load_or_create_split(dataset_name, record_ids, patient_ids, out_dir=None, seed=42):
    """Pakai split yang sudah tersimpan; jika belum ada, buat lalu simpan (berbasis record_id).
    Mengembalikan {"train": [indeks], "val": [indeks], "test": [indeks]} terhadap urutan record_ids."""
    path = split_path(dataset_name, out_dir, seed)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        pos = {r: i for i, r in enumerate(record_ids)}
        missing = [r for v in saved.values() for r in v if r not in pos]
        if missing:
            raise ValueError(
                f"Split '{path}' memuat {len(missing)} rekaman yang tidak ada di dataset saat ini "
                f"(contoh: {missing[:3]}). Hapus file split bila preprocessing diulang dengan data berbeda."
            )
        idx = {k: [pos[r] for r in v] for k, v in saved.items()}
        n_known = sum(len(v) for v in idx.values())
        if n_known != len(record_ids):
            raise ValueError(
                f"Split '{path}' mencakup {n_known} rekaman, dataset punya {len(record_ids)}. "
                f"Hapus file split lalu buat ulang."
            )
        return idx

    idx = patient_split(patient_ids, seed=seed)
    # Cek tidak ada pasien yang bocor antarbagian
    sets = {k: {patient_ids[i] for i in v} for k, v in idx.items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) \
        and not (sets["val"] & sets["test"]), "Pasien bocor antarbagian"

    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({k: [record_ids[i] for i in v] for k, v in idx.items()}, f)
        print(f"💾 File split disimpan: {path}", flush=True)
    except OSError as e:
        print(f"⚠️ File split tidak dapat disimpan ({e}); split tetap deterministik dari seed={seed}.", flush=True)
    return idx
