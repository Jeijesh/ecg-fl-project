#!/usr/bin/env python3
"""
Flower Client Entrypoint for Multi-Dataset ECG FL Benchmark
Integrates ResNet1D, Local BatchNorm preservation for FedBN,
PNB Loss for FedBB, and Orthogonal Optimizer for FedSOL.
"""

import os
import sys
from pathlib import Path

# Pastikan root direktori selalu ada di Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import copy
import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.resnet1d import ResNet1D, NUM_CLASSES, DEFAULT_BASE_FILTERS, is_batchnorm_param
from src.strategies.fedbb import PNBLoss
from src.strategies.fedsol import FedSOLOptimizer

import threading
import urllib.request
import json
import time
import collections


def set_seed(seed: int = 42):
    """Set random seed secara global untuk reproduktibilitas eksperimen."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cpu_supports_bf16() -> bool:
    """True bila CPU punya instruksi bf16 (AMX / AVX512-BF16); tanpa itu bf16 justru lebih lambat."""
    try:
        flags = open("/proc/cpuinfo").read()
        return any(f in flags for f in ("amx_bf16", "avx512_bf16"))
    except Exception:
        return False


def _effective_cpu_count() -> int:
    """Jumlah core yang benar-benar tersedia (affinity + kuota cgroup/Docker), bisa di-override TORCH_THREADS."""
    env = os.environ.get("TORCH_THREADS")
    if env and env.isdigit() and int(env) > 0:
        return int(env)
    try:
        n = len(os.sched_getaffinity(0))
    except Exception:
        n = os.cpu_count() or 1
    for path in ("/sys/fs/cgroup/cpu.max",):
        try:
            quota, period = open(path).read().split()[:2]
            if quota != "max":
                n = min(n, max(1, int(int(quota) / int(period))))
        except Exception:
            pass
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0:
            n = min(n, max(1, q // p))
    except Exception:
        pass
    return max(1, n)



class _TensorSplit:
    """Subset tensor (signals, labels) yang kompatibel dengan FastTensorLoader."""
    def __init__(self, signals, labels):
        self.signals = signals
        self.labels = labels

    def __len__(self):
        return len(self.signals)


class FastTensorLoader:
    """Loader batch langsung dari tensor di RAM (tanpa collate/worker overhead per-sampel)."""
    def __init__(self, dataset, batch_size: int, shuffle: bool = True, drop_last: bool = False):
        self.dataset = dataset
        self.signals = dataset.signals
        self.labels = dataset.labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    max_batches = 0   # >0: hanya untuk smoke test (uji alur cepat)

    def __len__(self):
        n = len(self.signals)
        k = n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size
        return min(k, self.max_batches) if self.max_batches > 0 else k

    def __iter__(self):
        n = len(self.signals)
        idx = torch.randperm(n) if self.shuffle else torch.arange(n)
        for i in range(len(self)):
            b = idx[i * self.batch_size:(i + 1) * self.batch_size]
            yield self.signals[b], self.labels[b]

class HeartbeatThread(threading.Thread):
    def __init__(self, client, server_address: str, interval: float = 2.0):
        super().__init__(daemon=True)
        self.client = client
        server_host = server_address.split(":")[0] if ":" in server_address else server_address
        self.url = f"http://{server_host}:8501/api/client/heartbeat"
        self.interval = interval
        self.running = True
        self.has_logged_success = False

    def run(self):
        print(f"💓 [HEARTBEAT] Memulai pelaporan status ke Dashboard -> {self.url}", flush=True)
        consecutive_errors = 0
        while self.running:
            try:
                # Hanya gunakan log sesi berjalan (in-memory) agar tidak ada log basi dari file lama
                recent_logs = []
                if hasattr(self.client, "log_history") and self.client.log_history:
                    recent_logs = [line if line.endswith("\n") else line + "\n" for line in list(self.client.log_history)[-30:]]

                from src.telemetry import snapshot
                tele = snapshot()
                payload = {
                    "log_version": 2,
                    "ram_percent": tele["ram_percent"],
                    "ram_gb": tele["ram_gb"],
                    "ram_total_gb": tele["ram_total_gb"],
                    "cpu_percent": tele["cpu_percent"],
                    "client_id": self.client.client_id,
                    "dataset": self.client.dataset_name,
                    "status": getattr(self.client, "current_status", "online"),
                    "detail": getattr(self.client, "current_detail", "Online"),
                    "current_round": getattr(self.client, "current_round", 0),
                    "epoch": getattr(self.client, "current_epoch", 0),
                    "total_epochs": getattr(self.client, "total_epochs", 1),
                    "batch": getattr(self.client, "current_batch", 0),
                    "total_batches": getattr(self.client, "total_batches", 0),
                    "learning_rate": getattr(self.client, "current_lr", getattr(self.client, "lr", 0.001)),
                    "measured_duration": getattr(self.client, "last_round_duration", 0),
                    "elapsed_in_round": round(time.time() - getattr(self.client, "current_round_start_time", time.time()), 1) if getattr(self.client, "current_status", "") == "training" else 0,
                    "class_counts": getattr(self.client, "class_counts", None),
                    "n_records": getattr(self.client, "n_records", None),
                    "logs": "".join(recent_logs)
                }
                data = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(
                    self.url,
                    data=data,
                    headers={"Content-Type": "application/json"},
                    method="POST"
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    if not self.has_logged_success:
                        print(f"✅ [HEARTBEAT] Terhubung ke Dashboard Web UI ({self.url})!", flush=True)
                        self.has_logged_success = True
                consecutive_errors = 0
            except Exception as e:
                consecutive_errors += 1
                if consecutive_errors == 1 or consecutive_errors % 30 == 0:
                    print(f"⚠️ [HEARTBEAT] Gagal kirim heartbeat ke Dashboard ({self.url}): {e}", flush=True)
            time.sleep(self.interval)


class ECGFlowerClient(fl.client.NumPyClient):
    def __init__(self, client_id: str, dataset_name: str, strategy: str, batch_size: int = 128, epochs: int = 1, lr: float = 0.001):
        self.client_id = client_id
        self.dataset_name = dataset_name
        self.strategy = strategy.lower()
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr

        # Status tracking untuk Dashboard & estimasi waktu nyata
        self.current_status = "online"
        self.current_detail = "Online (Standby)"
        self.use_bf16 = False
        self.current_round = 0
        self.current_epoch = 0
        self.current_batch = 0
        self.current_round_start_time = 0.0
        self.last_round_duration = 0.0
        self.log_history = collections.deque(maxlen=40)
        self.log_history.append(f"🏥 Klien {self.dataset_name.upper()} (ID: {self.client_id}) aktif & siap.")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.base_filters = DEFAULT_BASE_FILTERS
        self.model = ResNet1D(in_channels=12, num_classes=NUM_CLASSES, base_filters=self.base_filters).to(self.device)
        self.global_model = copy.deepcopy(self.model)

        # Setup Loss function
        if self.strategy == "fedbb":
            self.criterion = PNBLoss()
        else:
            self.criterion = nn.BCEWithLogitsLoss()

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        if self.strategy == "fedsol":
            self.fedsol_opt = FedSOLOptimizer(self.model, self.global_model, lr=self.lr)

        # Setup data loader
        self.data_dir = os.environ.get("DATA_DIR", f"data/{self.dataset_name}")
        self._init_dataloader()

    def reset_state(self):
        """Reset state internal klien (strategi, model lokal, optimizer) antar sesi strategi."""
        set_seed(int(os.environ.get("SEED", 42)))
        self.strategy = "auto"
        self._opt_name = None
        self.current_round = 0
        self.current_epoch = 0
        self.current_batch = 0
        self.current_round_start_time = 0.0
        self.last_round_duration = 0.0
        self.current_status = "online"
        self.current_detail = "Online (Standby)"
        # Reset model lokal ke bobot awal yang baru dan bersih
        self.model = ResNet1D(in_channels=12, num_classes=NUM_CLASSES, base_filters=self.base_filters).to(self.device)
        self.global_model = copy.deepcopy(self.model)
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        if hasattr(self, "fedsol_opt"):
            delattr(self, "fedsol_opt")
        self.client_c_dict = None
        self.server_c = None
        self.delta_c = None
        if getattr(self, "train_frac", 1.0) != 1.0 or getattr(self, "eval_frac", 1.0) != 1.0:
            self.train_frac, self.eval_frac = 1.0, 1.0
            self._make_loaders()

    def _build_model(self, width: int):
        """Bangun ulang model dengan lebar baru; semua state yang bergantung pada bentuk bobot ikut di-reset."""
        print(f"🧱 Lebar ResNet1D: {self.base_filters} -> {width}", flush=True)
        self.base_filters = width
        self.model = ResNet1D(in_channels=12, num_classes=NUM_CLASSES, base_filters=width).to(self.device)
        self.global_model = copy.deepcopy(self.model)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self._opt_name = None
        if hasattr(self, "fedsol_opt"):
            delattr(self, "fedsol_opt")
        self.client_c_dict = None
        self.server_c = None
        self.delta_c = None

    @staticmethod
    def _subset(part, frac, min_n=1):
        """Subset acak TETAP (seed 1234, tidak bergantung seed model) agar semua lebar/metode memakai sampel sama."""
        n = len(part)
        if frac >= 1.0 or n == 0:
            return part
        k = min(n, max(min_n, int(round(n * frac))))
        idx = torch.randperm(n, generator=torch.Generator().manual_seed(1234))[:k].sort().values
        return _TensorSplit(part.signals[idx].contiguous(), part.labels[idx].contiguous())

    def _make_loaders(self):
        tr = self._subset(self.train_set, self.train_frac, min_n=self.batch_size)   # minimal 1 batch penuh
        va = self._subset(self.val_set, self.eval_frac)
        te = self._subset(self.test_set, self.eval_frac)
        self.train_loader = FastTensorLoader(tr, batch_size=self.batch_size, shuffle=True, drop_last=True)
        self.eval_loader = FastTensorLoader(va, batch_size=max(self.batch_size, 128), shuffle=False)
        self.test_loader = FastTensorLoader(te, batch_size=max(self.batch_size, 128), shuffle=False)

    def _init_dataloader(self):
        from src.preprocessing.dataset import ECGDataset
        real_dataset = ECGDataset(data_dir=self.data_dir, dataset_name=self.dataset_name)

        if len(real_dataset) == 0:
            error_msg = (
                f"\n❌ [ZERO FABRICATION POLICY] File dataset pra-proses '{self.dataset_name}_preprocessed.pt' tidak ditemukan!\n"
                f"   Training hanya memakai tensor hasil preprocessing (tidak membaca .hea/.dat langsung).\n"
                f"   Jalankan: python3 download_data.py --dataset {self.dataset_name}\n"
                f"   lalu:     python3 preprocess_data.py --dataset {self.dataset_name}\n"
            )
            print(error_msg)
            raise FileNotFoundError(error_msg)

        print(f"✅ Memuat {len(real_dataset)} rekaman sinyal EKG asli dari '{self.data_dir}'.")
        # Optimasi RAM: baca & praproses SEKALI ke tensor di RAM, lalu semua epoch/ronde berjalan dari memori
        if not getattr(real_dataset, "use_preprocessed", False):
            real_dataset.cache_in_ram = False  # cache per-worker tidak berguna & boros
            real_dataset.preload_to_ram(num_workers=min(4, os.cpu_count() or 1))
        # Pastikan tensor float32 kontigu
        real_dataset.signals = torch.as_tensor(real_dataset.signals, dtype=torch.float32).contiguous()
        real_dataset.labels = torch.as_tensor(real_dataset.labels, dtype=torch.float32).contiguous()
        n_threads = _effective_cpu_count()
        torch.set_num_threads(n_threads)
        print(f"🧵 PyTorch threads: {n_threads} (cpu_count host={os.cpu_count()})", flush=True)

        # Split per pasien 70/15/15 (disimpan ke file; identik antar strategi & antar SEED model)
        from src.splits import load_or_create_split
        data_split_seed = int(os.environ.get("DATA_SPLIT_SEED", 42))
        idx = load_or_create_split(self.dataset_name, real_dataset.record_ids,
                                   real_dataset.patient_ids, seed=data_split_seed)
        sig, lab = real_dataset.signals, real_dataset.labels

        def _take(key):
            t = torch.as_tensor(idx[key], dtype=torch.long)
            return _TensorSplit(sig[t].contiguous(), lab[t].contiguous())

        self.train_set, self.val_set, self.test_set = _take("train"), _take("val"), _take("test")
        print(f"✂️ Split per pasien: train={len(self.train_set)} | val={len(self.val_set)} "
              f"| test={len(self.test_set)} (data_split_seed={data_split_seed})", flush=True)
        for name, part in (("train", self.train_set), ("val", self.val_set), ("test", self.test_set)):
            print(f"   positif per kelas [{name}]: {part.labels.sum(dim=0).int().tolist()}", flush=True)

        # Hitung skor keseimbangan kelas lokal untuk CBR (FedBB Subbab 2.4.2)
        counts = self.train_set.labels.sum(dim=0)
        self.balance_score = float(1.0 / (1.0 + counts.std() / (counts.mean() + 1e-8)))
        # Distribusi kelas NYATA dari file .pt (dikirim ke dasbor lewat heartbeat)
        from src.preprocessing.dataset import DIAGNOSTIC_CLASSES
        tot = real_dataset.labels.sum(dim=0).int().tolist()
        self.class_counts = {c: int(n) for c, n in zip(DIAGNOSTIC_CLASSES, tot)}
        self.n_records = int(len(real_dataset.labels))
        print(f"⚖️ Skor keseimbangan kelas ({self.dataset_name}): {self.balance_score:.4f}", flush=True)

        self.train_frac, self.eval_frac = 1.0, 1.0
        self._make_loaders()

    def get_parameters(self, config):
        """Ambil parameter model untuk dikirim ke server"""
        if self.strategy == "fedbn":
            # FedBN: jangan kirim parameter BatchNorm1d
            return [val.cpu().numpy() for name, val in self.model.state_dict().items() if not is_batchnorm_param(name)]
        if self.strategy == "scaffold" and getattr(self, "delta_c", None) is not None:
            # SCAFFOLD: kirim [W_local, Delta_c_local]
            w_arrays = [val.cpu().numpy() for _, val in self.model.state_dict().items()]
            dc_arrays = [dc.cpu().numpy() for dc in self.delta_c]
            return w_arrays + dc_arrays
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        """Pasang parameter global dari server ke model lokal"""
        state_dict = self.model.state_dict()
        non_bn_keys = [k for k in state_dict.keys() if not is_batchnorm_param(k)]
        num_keys = len(state_dict.keys())
        if len(parameters) == len(non_bn_keys):
            # Server mengirim parameter parsial tanpa BN (Skema FedBN)
            for k, param in zip(non_bn_keys, parameters):
                state_dict[k] = torch.from_numpy(np.ascontiguousarray(param)).to(self.device)
        else:
            # Server mengirim parameter lengkap (FedAvg / FedBB / FedSOL / FedProx / SCAFFOLD)
            for k, param in zip(state_dict.keys(), parameters[:num_keys]):
                state_dict[k] = torch.from_numpy(np.ascontiguousarray(param)).to(self.device)

            # Jika SCAFFOLD, parameter ke-2M berisi server control variate c
            if len(parameters) == 2 * num_keys:
                self.server_c = [
                    torch.from_numpy(np.ascontiguousarray(c)).to(self.device)
                    for c in parameters[num_keys:]
                ]
        self.model.load_state_dict(state_dict)

    def fit(self, parameters, config):
        # Otomatis baca instruksi strategi dan hyperparameter dari Server Pusat
        server_strategy = config.get("strategy", self.strategy).lower()
        server_round = config.get("current_round", 1)
        epochs = config.get("local_epochs", self.epochs)

        # Jika ronde 1, bersihkan riwayat log dan durasi dari eksperimen sebelumnya
        if server_round == 1:
            # Seed run (init model & urutan batch); terpisah dari DATA_SPLIT_SEED yang mengatur split
            set_seed(int(config.get("seed", 42)))
            self.log_history.clear()
            self.last_round_duration = 0.0
            self.log_history.append(f"=== [MEMULAI SESI BARU: RONDE 1] Strategi: {server_strategy.upper()} ===")
            print(f"\n=== [MEMULAI SESI BARU: RONDE 1] Strategi: {server_strategy.upper()} ===", flush=True)

        width = int(config.get("base_filters", DEFAULT_BASE_FILTERS))
        if width != self.base_filters:
            self._build_model(width)

        t_round_start = time.time()
        self.current_round_start_time = t_round_start
        self.strategy = server_strategy
        self.current_round = server_round
        self.total_epochs = epochs
        self.current_lr = float(config.get("lr", self.lr))

        # Sinkronkan batch size jika server meminta ukuran berbeda
        server_batch_size = int(config.get("batch_size", self.batch_size))
        if server_batch_size != self.batch_size and hasattr(self, "train_set"):
            print(f"🔄 Menyesuaikan batch size klien: {self.batch_size} -> {server_batch_size}", flush=True)
            self.batch_size = server_batch_size
            self._make_loaders()

        # Fraksi data (uji cepat): subset tetap dari train / val+test. 1.0 = data penuh (run utama).
        tf = float(config.get("train_fraction", 1.0) or 1.0)
        ef = float(config.get("eval_fraction", 1.0) or 1.0)
        if (tf, ef) != (self.train_frac, self.eval_frac):
            self.train_frac, self.eval_frac = tf, ef
            self._make_loaders()
            print(f"✂️ Fraksi data: train {tf:g} -> {len(self.train_loader.dataset)} rekaman | "
                  f"val/test {ef:g} -> {len(self.eval_loader.dataset)}/{len(self.test_loader.dataset)}", flush=True)

        # Smoke test: batasi jumlah batch per loader (0 = nonaktif, perilaku normal)
        smoke = int(config.get("smoke_max_batches", 0) or 0)
        for ld in (self.train_loader, self.eval_loader, self.test_loader):
            ld.max_batches = smoke
        if smoke:
            print(f"🧪 SMOKE MODE: maksimum {smoke} batch per loader (hasil bukan untuk analisis)", flush=True)

        # bf16 autocast (opsional, dari server). Hanya aktif jika CPU mendukung; selain itu tetap fp32.
        want_bf16 = bool(config.get("bf16", False))
        self.use_bf16 = want_bf16 and _cpu_supports_bf16()
        if want_bf16 and not self.use_bf16:
            print("⚠️ bf16 diminta tetapi CPU tidak mendukung AMX/AVX512-BF16; tetap fp32.", flush=True)
        elif self.use_bf16:
            print("⚡ bf16 autocast aktif untuk pelatihan.", flush=True)

        # Optimizer lokal dipilih dari konfigurasi server ("adam" atau "sgd" tanpa momentum)
        opt_name = str(config.get("optimizer", "adam")).lower()
        if server_round == 1 or getattr(self, "_opt_name", None) != opt_name:
            if opt_name == "sgd":
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.current_lr, momentum=0.0)
            else:
                self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.current_lr)
            self._opt_name = opt_name

        # Sinkronkan lr ke optimizer
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.current_lr

        self.total_batches = len(self.train_loader)
        self.current_epoch = 1
        self.current_batch = 0
        self.current_status = "training"
        self.current_detail = f"Ronde {server_round} (Memulai)"
        print(f"\n📢 [ROUND {server_round}] Instruksi dari Server: Menjalankan Strategi '{self.strategy.upper()}' ({epochs} epoch, lr={self.current_lr}, batch_size={self.batch_size})")
        self.log_history.append(f"📢 [ROUND {server_round}] Strategi '{self.strategy.upper()}' ({epochs} epoch, lr={self.current_lr})")

        # Sesuaikan Loss Function & Optimizer sesuai perintah Server
        if self.strategy == "fedbb" and config.get("use_pnb", True):
            pos_counts = self.train_set.labels.sum(dim=0).to(self.device)
            total_train = len(self.train_set.labels)
            neg_counts = total_train - pos_counts
            pos_weight = torch.clamp(neg_counts / (pos_counts + 1e-5), min=0.1, max=50.0)
            self.criterion = PNBLoss(pos_weight=pos_weight)
        else:
            self.criterion = nn.BCEWithLogitsLoss()

        self.set_parameters(parameters)
        if self.strategy in ("fedsol", "fedprox", "scaffold"):
            self.global_model.load_state_dict(self.model.state_dict())
            if self.strategy == "fedsol":
                mu = float(config.get("fedsol_mu", 0.01))
                rho = float(config.get("fedsol_rho", 0.05))
                if not hasattr(self, "fedsol_opt"):
                    self.fedsol_opt = FedSOLOptimizer(self.model, self.global_model, lr=self.current_lr, mu=mu, rho=rho)
                else:
                    self.fedsol_opt.mu = mu
                    self.fedsol_opt.rho = rho
                    for param_group in self.fedsol_opt.base_optimizer.param_groups:
                        param_group["lr"] = self.current_lr

        # Setup SCAFFOLD control variates (update memakai Option II, tanpa lintasan tambahan)
        if self.strategy == "scaffold":
            all_keys = list(self.model.state_dict().keys())
            if not getattr(self, "client_c_dict", None):
                self.client_c_dict = {k: torch.zeros_like(v) for k, v in self.model.state_dict().items()}
            if not getattr(self, "server_c", None):
                self.server_c = [torch.zeros_like(v) for v in self.model.state_dict().values()]
            c_s_dict = {k: c for k, c in zip(all_keys, self.server_c)}
            c_i_dict = self.client_c_dict

        self.model.train()
        n_steps = 0
        total_loss = 0.0
        total_batches = len(self.train_loader)
        loss_acc = torch.zeros((), device=self.device)

        for epoch in range(epochs):
            epoch_acc = torch.zeros((), device=self.device)
            for batch_idx, (x, y) in enumerate(self.train_loader):
                x, y = x.to(self.device), y.to(self.device)

                if self.strategy == "fedsol":
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=self.use_bf16):
                        loss = self.fedsol_opt.step(x, y, self.criterion)
                else:
                    self.optimizer.zero_grad()
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=self.use_bf16):
                        logits = self.model(x)
                    loss = self.criterion(logits.float(), y)

                    # Penalti proksimal untuk FedProx: (mu/2) * ||w - w^t||^2
                    if self.strategy == "fedprox":
                        prox_mu = float(config.get("proximal_mu", 0.01))
                        prox_loss = torch.zeros((), device=self.device)
                        for p, p_g in zip(self.model.parameters(), self.global_model.parameters()):
                            prox_loss = prox_loss + ((p - p_g.detach()) ** 2).sum()
                        loss = loss + (prox_mu / 2.0) * prox_loss

                    loss.backward()

                    # Koreksi gradien untuk SCAFFOLD: g_i <- g_i - c_i + c
                    if self.strategy == "scaffold":
                        with torch.no_grad():
                            for name, p in self.model.named_parameters():
                                if p.grad is not None and name in c_s_dict and name in c_i_dict:
                                    p.grad.add_(c_s_dict[name] - c_i_dict[name])

                    self.optimizer.step()
                n_steps += 1

                # Akumulasi di device (hindari sinkronisasi .item() tiap batch)
                loss_acc += loss.detach()
                epoch_acc += loss.detach()

                # Cetak progress setiap 25 batch agar terlihat aktif di terminal
                if (batch_idx + 1) % 25 == 0 or (batch_idx + 1) == total_batches:
                    avg_b_loss = epoch_acc.item() / (batch_idx + 1)
                    pct = ((batch_idx + 1) / total_batches) * 100
                    elapsed_so_far = round(time.time() - t_round_start, 1)
                    self.current_epoch = epoch + 1
                    self.current_batch = batch_idx + 1
                    self.current_detail = f"Ronde {server_round} (Ep {epoch+1}/{epochs} - {pct:.0f}% | {elapsed_so_far}s)"
                    msg = f"   [Epoch {epoch+1}/{epochs}] Batch {batch_idx+1}/{total_batches} ({pct:.1f}%) | Batch Loss: {loss.item():.4f} (Avg: {avg_b_loss:.4f}) | Waktu: {elapsed_so_far}s"
                    self.log_history.append(msg)
                    print(msg, flush=True)

        # Update control variates SCAFFOLD Option II (Karimireddy dkk., 2020):
        #   c_i^+ = c_i - c + (x - y_i) / (K * lr),  Delta c_i = c_i^+ - c_i
        if self.strategy == "scaffold":
            lr, K = self.current_lr, max(1, n_steps)
            g_params = dict(self.global_model.named_parameters())   # x = bobot global awal round
            l_params = dict(self.model.named_parameters())          # y_i = bobot lokal akhir
            new_c_dict = {}
            delta_c_list = []
            with torch.no_grad():
                for name, v in self.model.state_dict().items():
                    c_i = c_i_dict[name]
                    if name in l_params:  # hanya parameter terlatih, buffer BN dilewati
                        c_new = c_i - c_s_dict[name] + (g_params[name] - l_params[name]) / (K * lr)
                        new_c_dict[name] = c_new
                        delta_c_list.append(c_new - c_i)
                    else:
                        new_c_dict[name] = c_i
                        delta_c_list.append(torch.zeros_like(v))
            self.client_c_dict = new_c_dict
            self.delta_c = delta_c_list

        num_examples = len(self.train_loader.dataset)
        total_loss = loss_acc.item()
        avg_loss = total_loss / (epochs * len(self.train_loader))
        round_duration = round(time.time() - t_round_start, 2)
        self.last_round_duration = round_duration
        self.current_status = "online"
        self.current_detail = f"Selesai Ronde {server_round} ({round_duration}s) - Standby"
        print(f"⏱️ [ROUND {server_round}] Pelatihan lokal selesai dalam {round_duration} detik ({round_duration/60:.2f} menit). Siap kirim ke server.", flush=True)

        metrics = {
            "loss": float(avg_loss),
            "client_id": self.client_id,
            "dataset": self.dataset_name,
            "strategy": self.strategy,
            "balance_score": float(getattr(self, "balance_score", 1.0)),
            "round_duration": float(round_duration),
            "bf16_active": int(bool(getattr(self, "use_bf16", False))),
        }
        return self.get_parameters(config={}), num_examples, metrics

    def _predict(self, loader):
        """Loss BCE standar (sebanding antar strategi) + label & probabilitas untuk satu loader."""
        crit = nn.BCEWithLogitsLoss(reduction="sum")
        loss_sum, n_elems, probs, trues = 0.0, 0, [], []
        with torch.inference_mode():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model(x)
                loss_sum += crit(logits, y).item()
                n_elems += y.numel()
                probs.append(torch.sigmoid(logits).cpu())
                trues.append(y.cpu())
        return loss_sum / max(1, n_elems), torch.cat(trues).numpy(), torch.cat(probs).numpy()

    def evaluate(self, parameters, config):
        """Evaluasi model global pada data VALIDASI (memilih round) dan UJI (dilaporkan) lokal.
        Data uji tidak dipakai untuk keputusan apa pun, jadi menghitungnya tiap round tidak bocor."""
        from src.preprocessing.dataset import DIAGNOSTIC_CLASSES as C
        from src.metrics import multilabel_metrics

        self.current_status = "online"
        self.current_detail = "Evaluasi Model Global"
        self.set_parameters(parameters)
        self.model.eval()
        v_loss, v_true, v_prob = self._predict(self.eval_loader)
        t_loss, t_true, t_prob = self._predict(self.test_loader)
        m = multilabel_metrics(v_true, v_prob, C)    # validasi (memilih round)
        mt = multilabel_metrics(t_true, t_prob, C)   # uji (dilaporkan), termasuk test_f1_c_<kelas>
        m.update({f"test_{k}": v for k, v in mt.items()})
        m.update({"val_loss": float(v_loss), "test_loss": float(t_loss),
                  "num_test": int(len(self.test_loader.dataset)),
                  "dataset": self.dataset_name, "client_id": self.client_id})

        # Threshold per kelas: dipilih dari VALIDASI, diterapkan ke UJI (tanpa run tambahan)
        from sklearn.metrics import f1_score
        grid = np.arange(0.05, 0.96, 0.05)
        thr = np.full(v_prob.shape[1], 0.5)
        for j in range(v_prob.shape[1]):
            if v_true[:, j].sum() > 0:
                scores = [f1_score(v_true[:, j], v_prob[:, j] >= t, zero_division=0) for t in grid]
                thr[j] = grid[int(np.argmax(scores))]
        t_pred = (t_prob >= thr).astype(np.int8)
        sup = np.where(t_true.sum(axis=0) > 0)[0]
        if len(sup):
            m["test_f1_macro_tuned"] = float(np.mean(
                [f1_score(t_true[:, j], t_pred[:, j], zero_division=0) for j in sup]))

        msg = (f"📊 [EVAL ronde {config.get('current_round', self.current_round)}] "
               f"val_loss={v_loss:.4f} | val F1-macro={m['f1_macro']:.4f} | val AUROC={m['auroc']:.4f} || "
               f"test F1-macro={m['test_f1_macro']:.4f} | test AUROC={m['test_auroc']:.4f}")
        self.log_history.append(msg)
        print(msg, flush=True)
        self.current_status = "online"
        self.current_detail = "Online (Standby)"
        return float(v_loss), len(self.eval_loader.dataset), m


def main():
    set_seed(int(os.environ.get("SEED", 42)))

    parser = argparse.ArgumentParser(description="Flower ECG FL Client")
    parser.add_argument("--server", type=str, default=os.environ.get("SERVER_ADDRESS", "10.34.100.114:8081"))
    parser.add_argument("--client_id", type=str, default=os.environ.get("CLIENT_ID", "1"))
    parser.add_argument("--dataset", type=str, default=os.environ.get("DATASET_NAME", "ptbxl"))
    parser.add_argument("--strategy", type=str, default=os.environ.get("STRATEGY", "auto"), help="Strategi FL (otomatis dikontrol oleh server jika 'auto')")
    parser.add_argument("--batch_size", type=int, default=int(os.environ.get("BATCH_SIZE", 128)))
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("LOCAL_EPOCHS", 1)))
    args = parser.parse_args()

    print(f"\n=======================================================", flush=True)
    print(f"🏥 Starting ECG Client: {args.dataset.upper()} (ID: {args.client_id})", flush=True)
    print(f"🔗 Target Server: {args.server} | Strategy: {args.strategy.upper()}", flush=True)
    print(f"=======================================================\n", flush=True)

    client = ECGFlowerClient(
        client_id=args.client_id,
        dataset_name=args.dataset,
        strategy=args.strategy,
        batch_size=args.batch_size,
        epochs=args.epochs
    )

    # Mulai thread heartbeat background ke Dashboard Web UI (port 8501)
    heartbeat = HeartbeatThread(client, args.server)
    heartbeat.start()

    # Auto-reconnect loop: Klien tetap standby jika server menjalankan eksperimen berurutan (FedBN -> FedBB -> FedSOL)
    import time
    while True:
        try:
            print("⏳ Menghubungkan ke Flower Server...", flush=True)
            fl.client.start_numpy_client(server_address=args.server, client=client)
            client.reset_state()
            print("🏁 Sesi eksperimen selesai. Model lokal di-reset ke 'auto'. Standby menunggu ronde/strategi berikutnya...", flush=True)
            time.sleep(3)
        except KeyboardInterrupt:
            print("\n🛑 Klien dihentikan oleh pengguna.")
            break
        except Exception as e:
            client.reset_state()
            print(f"⚠️ Terputus dari server ({e}). Mencoba menyambung kembali dalam 5 detik...", flush=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
