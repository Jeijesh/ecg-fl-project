#!/usr/bin/env python3
"""
Flower Server Entrypoint for Multi-Dataset ECG FL Benchmark
Strategi diambil dari src/strategies/registry.py (FedAvg, FedBN, FedBB, FedSOL, dst).
Setiap sesi training direkam permanen ke results/runs/<strategi>-<waktu>/ (append-only).
"""

import os
import sys
from pathlib import Path

# Pastikan root direktori selalu ada di Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import signal
import time
import json

import flwr as fl
import numpy as np
import torch
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from src.models.resnet1d import ResNet1D, NUM_CLASSES, DEFAULT_BASE_FILTERS, get_model_parameters
from src.strategies.registry import build_strategy, strategy_names, is_registered
from src.results_store import RunRecorder


TIMING_FILE = os.path.join(os.getcwd(), "logs", "round_timing.json")


def reset_live_timing():
    """Timing LIVE (untuk ETA di dashboard) hanya berlaku per sesi strategi.
    Data permanen ada di results/runs/*/metrics.json, bukan di file ini."""
    try:
        os.makedirs(os.path.dirname(TIMING_FILE), exist_ok=True)
        with open(TIMING_FILE, "w") as f:
            json.dump({}, f)
    except Exception:
        pass


def record_round_start(server_round: int):
    """Mencatat timestamp saat ronde federasi dimulai (live)"""
    try:
        os.makedirs(os.path.dirname(TIMING_FILE), exist_ok=True)
        data = {}
        if os.path.exists(TIMING_FILE):
            with open(TIMING_FILE, "r") as f:
                data = json.load(f)
        now = time.time()
        prev_rnd = str(server_round - 1)
        if prev_rnd in data and "start" in data[prev_rnd] and "duration" not in data[prev_rnd]:
            data[prev_rnd]["end"] = now
            data[prev_rnd]["duration"] = round(now - data[prev_rnd]["start"], 2)

        data[str(server_round)] = {"start": now}
        with open(TIMING_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def record_round_end(server_round: int):
    """Menghitung durasi nyata saat ronde selesai diagregasi (live)"""
    try:
        if os.path.exists(TIMING_FILE):
            with open(TIMING_FILE, "r") as f:
                data = json.load(f)
            rnd_key = str(server_round)
            now = time.time()
            if rnd_key in data and "start" in data[rnd_key]:
                dur = round(now - data[rnd_key]["start"], 2)
                data[rnd_key]["end"] = now
                data[rnd_key]["duration"] = dur
                with open(TIMING_FILE, "w") as f:
                    json.dump(data, f, indent=2)
                print(f"⏱️ [SERVER] Ronde {server_round} selesai dalam {dur} detik ({dur/60:.2f} menit).")
    except Exception:
        pass


DEFAULT_LR_SGD = 0.03   # sama dengan run_all.sh dan dasbor


def sgd_lr() -> float:
    """lr untuk SGD (SCAFFOLD, FedAvg-SGD). Tidak pernah jatuh ke lr Adam 0,001:
    proses dasbor lama yang belum meneruskan LEARNING_RATE_SGD membuat SCAFFOLD
    berlatih dengan lr 0,001 dan nyaris tidak belajar (F1 makro ~0,01 setelah 23 round)."""
    v = os.environ.get("LEARNING_RATE_SGD", "").strip()
    return float(v) if v else DEFAULT_LR_SGD


def get_strategy(strategy_name: str, recorder: RunRecorder, num_rounds: int, min_fit_clients: int,
                 min_available_clients: int, initial_params, state_keys):
    strategy_name = strategy_name.lower()

    local_epochs = int(os.environ.get("LOCAL_EPOCHS", 1))
    batch_size = int(os.environ.get("BATCH_SIZE", 128))
    lr = float(os.environ.get("LEARNING_RATE", 0.001))

    def fit_config(server_round: int):
        record_round_start(server_round)
        recorder.start_round(server_round)
        cfg = {
            "current_round": server_round,
            "strategy": strategy_name,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
            "lr": lr,
            "seed": int(os.environ.get("SEED", 42)),
            "base_filters": int(os.environ.get("MODEL_WIDTH", DEFAULT_BASE_FILTERS)),
            "optimizer": os.environ.get("LOCAL_OPTIMIZER", "adam").lower(),   # "adam" atau "sgd"
        }
        if os.environ.get("USE_BF16", "0") == "1":
            cfg["bf16"] = True
        tf = float(os.environ.get("TRAIN_FRACTION", 1) or 1)
        ef = float(os.environ.get("EVAL_FRACTION", 1) or 1)
        if tf < 1:
            cfg["train_fraction"] = tf
        if ef < 1:
            cfg["eval_fraction"] = ef
        smoke = int(os.environ.get("SMOKE_MAX_BATCHES", 0) or 0)
        if smoke > 0:
            cfg["smoke_max_batches"] = smoke   # hanya untuk uji alur; run ditandai smoke dan tidak dianalisis
        if strategy_name == "scaffold":
            cfg["optimizer"] = "sgd"   # SCAFFOLD (Karimireddy dkk., 2020) memakai SGD tanpa momentum
        if cfg["optimizer"] == "sgd":
            cfg["lr"] = sgd_lr()   # lr Adam terlalu kecil untuk SGD
        if strategy_name == "fedprox":
            cfg["proximal_mu"] = float(os.environ.get("PROXIMAL_MU", 0.01))
        elif strategy_name == "fedbb":
            cfg["alpha"] = float(os.environ.get("FEDBB_ALPHA", 0.5))
            cfg["use_pnb"] = os.environ.get("FEDBB_USE_PNB", "1") == "1"
        elif strategy_name == "fedsol":
            cfg["fedsol_mu"] = float(os.environ.get("FEDSOL_MU", 0.01))
            cfg["fedsol_rho"] = float(os.environ.get("FEDSOL_RHO", 0.05))
        return cfg

    common_args = {
        "fraction_fit": 1.0,
        "fraction_evaluate": 1.0,
        "min_fit_clients": min_fit_clients,
        "min_evaluate_clients": min_fit_clients,
        "min_available_clients": min_available_clients,
        "initial_parameters": initial_params,
        "on_fit_config_fn": fit_config,
    }

    print(f"🧠 Initializing strategy: {strategy_name.upper()}")
    strategy = build_strategy(strategy_name, **common_args)

    latest = {"params": None}

    orig_aggregate_fit = strategy.aggregate_fit
    def recorded_aggregate_fit(server_round, results, failures):
        params, metrics = orig_aggregate_fit(server_round, results, failures)
        clients = []
        for _, fit_res in results:
            m = fit_res.metrics or {}
            up_bytes = sum(a.nbytes for a in parameters_to_ndarrays(fit_res.parameters))
            clients.append({
                "dataset": str(m.get("dataset", "unknown")),
                "num_examples": fit_res.num_examples,
                "train_loss": m.get("loss"),
                "duration": m.get("round_duration"),
                "bf16_active": m.get("bf16_active"),
                "upload_mib": up_bytes / 2**20,   # client -> server (1 MiB = 1.048.576 byte)
            })
        recorder.record_fit(server_round, clients, num_failures=len(failures))
        if params is not None:
            latest["params"] = params
        record_round_end(server_round)
        return params, metrics
    strategy.aggregate_fit = recorded_aggregate_fit

    orig_aggregate_evaluate = strategy.aggregate_evaluate
    def recorded_aggregate_evaluate(server_round, results, failures):
        loss, metrics = orig_aggregate_evaluate(server_round, results, failures)
        if not results:
            return loss, metrics
        clients = []
        for _, ev in results:
            m = ev.metrics or {}
            clients.append({
                "dataset": str(m.get("dataset", "unknown")),
                "num_examples": ev.num_examples,
                "val_loss": ev.loss,
                "f1_macro": m.get("f1_macro"),
                "f1_micro": m.get("f1_micro"),
                "auroc": m.get("auroc"),
                "per_class": {k[len("f1_c_"):]: v for k, v in m.items() if k.startswith("f1_c_")},
                "num_test": m.get("num_test"),
                "test_loss": m.get("test_loss"),
                "test_f1_macro": m.get("test_f1_macro"),
                "test_f1_micro": m.get("test_f1_micro"),
                "test_auroc": m.get("test_auroc"),
                "test_f1_macro_tuned": m.get("test_f1_macro_tuned"),
                "test_per_class": {k[len("test_f1_c_"):]: v for k, v in m.items() if k.startswith("test_f1_c_")},
            })
        g = recorder.record_eval(server_round, clients, num_failures=len(failures))
        f1 = g.get("f1_macro")
        print(f"📊 [SERVER] Ronde {server_round} | val_loss={g.get('val_loss')} | "
              f"val F1-macro={f1} | val AUROC={g.get('auroc')} | "
              f"test F1-macro={g.get('test_f1_macro')} | test AUROC={g.get('test_auroc')}", flush=True)

        # Simpan model global (bobot hasil agregasi ronde ini)
        if latest["params"] is not None:
            try:
                arrays = parameters_to_ndarrays(latest["params"])
                state = {k: torch.from_numpy(np.ascontiguousarray(a)) for k, a in zip(state_keys, arrays[:len(state_keys)])}
                partial = (len(arrays) < len(state_keys)) or (strategy_name == "fedbn")
                recorder.save_model("final", state, server_round, f1, excludes_batchnorm=partial)
                if recorder.is_best(f1):
                    recorder.save_model("best", state, server_round, f1, excludes_batchnorm=partial)
            except Exception as e:
                print(f"⚠️ [SERVER] Gagal menyimpan model ronde {server_round}: {e}", flush=True)
        return loss, metrics
    strategy.aggregate_evaluate = recorded_aggregate_evaluate

    # Volume komunikasi server -> client (unduh), dihitung dari nbytes parameter yang dikirim
    orig_configure_fit = strategy.configure_fit
    def recorded_configure_fit(server_round, parameters, client_manager):
        pairs = orig_configure_fit(server_round, parameters, client_manager)
        per_client = [sum(a.nbytes for a in parameters_to_ndarrays(ins.parameters)) / 2**20
                      for _, ins in pairs]
        recorder.record_download(server_round, per_client)
        return pairs
    strategy.configure_fit = recorded_configure_fit

    return strategy


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt()


def run_single_strategy(strategy_name: str, num_rounds: int, server_address: str, min_clients: int):
    if not is_registered(strategy_name):
        raise SystemExit(f"❌ Strategi '{strategy_name}' tidak terdaftar. Pilihan: {', '.join(strategy_names())}")

    print(f"\n==================================================================")
    print(f"🏥 Memulai Sesi FL: {strategy_name.upper()} ({num_rounds} Rounds)")
    print(f"==================================================================")

    reset_live_timing()

    seed = int(os.environ.get("SEED", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = ResNet1D(in_channels=12, num_classes=NUM_CLASSES,
                     base_filters=int(os.environ.get("MODEL_WIDTH", DEFAULT_BASE_FILTERS)))
    exclude_bn = (strategy_name.lower() == "fedbn")
    state_dict = get_model_parameters(model, exclude_bn=exclude_bn)
    state_keys = list(state_dict.keys())
    initial_ndarrays = [val.cpu().numpy() for val in state_dict.values()]
    initial_params = ndarrays_to_parameters(initial_ndarrays)

    optimizer_used = "sgd" if strategy_name.lower() == "scaffold" else os.environ.get("LOCAL_OPTIMIZER", "adam").lower()
    lr_used = sgd_lr() if optimizer_used == "sgd" else float(os.environ.get("LEARNING_RATE", 0.001))
    config = {
        "num_rounds": num_rounds,
        "min_clients": min_clients,
        "local_epochs": int(os.environ.get("LOCAL_EPOCHS", 1)),
        "batch_size": int(os.environ.get("BATCH_SIZE", 128)),
        "learning_rate": lr_used,
        "split": "patient 70/15/15",
        "seed": seed,
        "data_split_seed": int(os.environ.get("DATA_SPLIT_SEED", 42)),
        "optimizer": optimizer_used,
        "model": "resnet1d",
        "base_filters": int(os.environ.get("MODEL_WIDTH", DEFAULT_BASE_FILTERS)),
        "num_classes": NUM_CLASSES,
        "label_schema": __import__("src.preprocessing.dataset", fromlist=["LABEL_SCHEMA"]).LABEL_SCHEMA,
    }
    for k, env in (("train_fraction", "TRAIN_FRACTION"), ("eval_fraction", "EVAL_FRACTION")):
        if float(os.environ.get(env, 1) or 1) < 1:
            config[k] = float(os.environ[env])   # run dengan sebagian data: dikecualikan dari analisis utama
    if os.environ.get("RUN_TAG"):
        config["tag"] = os.environ["RUN_TAG"]   # run uji (mis. width-test): tidak masuk analisis utama
    if os.environ.get("USE_BF16", "0") == "1":
        config["bf16_requested"] = True   # yang benar-benar aktif dicatat per client (bf16_active) tiap round
    if int(os.environ.get("SMOKE_MAX_BATCHES", 0) or 0) > 0:
        config["smoke"] = True
        config["smoke_max_batches"] = int(os.environ["SMOKE_MAX_BATCHES"])
    if strategy_name.lower() == "fedprox":
        config["proximal_mu"] = float(os.environ.get("PROXIMAL_MU", 0.01))
    elif strategy_name.lower() == "fedbb":
        config["alpha"] = float(os.environ.get("FEDBB_ALPHA", 0.5))
        config["use_pnb"] = os.environ.get("FEDBB_USE_PNB", "1") == "1"
    elif strategy_name.lower() == "fedsol":
        config["fedsol_mu"] = float(os.environ.get("FEDSOL_MU", 0.01))
        config["fedsol_rho"] = float(os.environ.get("FEDSOL_RHO", 0.05))
    recorder = RunRecorder(strategy_name.lower(), config)
    print(f"💾 Hasil run disimpan permanen di: {recorder.dir}", flush=True)

    strategy = get_strategy(
        strategy_name=strategy_name,
        recorder=recorder,
        num_rounds=num_rounds,
        min_fit_clients=min_clients,
        min_available_clients=min_clients,
        initial_params=initial_params,
        state_keys=state_keys,
    )

    status = "failed"
    try:
        fl.server.start_server(
            server_address=server_address,
            config=fl.server.ServerConfig(num_rounds=num_rounds),
            strategy=strategy
        )
        done = sum(1 for rd in recorder._rounds.values() if "global" in rd)
        status = "completed" if done >= num_rounds else "incomplete"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        recorder.finish(status)
        print(f"🗂️ Run {recorder.run_id}: status={status}", flush=True)
    print(f"✅ Selesai Sesi Eksperimen: {strategy_name.upper()}!\n")


def main():
    signal.signal(signal.SIGTERM, _raise_interrupt)

    parser = argparse.ArgumentParser(description="Flower ECG FL Server")
    parser.add_argument("--strategy", type=str, default=os.environ.get("STRATEGY", "fedbn"))
    parser.add_argument("--rounds", type=int, default=int(os.environ.get("NUM_ROUNDS", 30)))
    parser.add_argument("--host", type=str, default=os.environ.get("SERVER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=str, default=os.environ.get("SERVER_PORT", "8080"))
    parser.add_argument("--min_clients", type=int, default=int(os.environ.get("MIN_FIT_CLIENTS", 3)))
    parser.add_argument("--proximal_mu", type=float, default=None)
    parser.add_argument("--fedbb_alpha", type=float, default=None)
    parser.add_argument("--fedsol_mu", type=float, default=None)
    args = parser.parse_args()

    if args.proximal_mu is not None:
        os.environ["PROXIMAL_MU"] = str(args.proximal_mu)
    if args.fedbb_alpha is not None:
        os.environ["FEDBB_ALPHA"] = str(args.fedbb_alpha)
    if args.fedsol_mu is not None:
        os.environ["FEDSOL_MU"] = str(args.fedsol_mu)

    server_address = f"{args.host}:{args.port}"

    # Dukungan urutan kustom: misal "fedbb,fedsol,fedbn" atau "all" (semua strategi terdaftar)
    if "," in args.strategy:
        strategies = [s.strip().lower() for s in args.strategy.split(",") if s.strip()]
    elif args.strategy.lower() == "all":
        strategies = strategy_names()
    else:
        strategies = None

    if not strategies:
        strategies = [args.strategy.strip().lower()]

    # Ulangan dengan seed berbeda: SEEDS="42,43,44" -> semua metode seed 42, lalu seed 43, dst.
    # (urutan seed-dulu agar set seed lengkap untuk semua metode terkumpul lebih awal)
    seeds = [int(x) for x in os.environ.get("SEEDS", "").split(",") if x.strip()] or [int(os.environ.get("SEED", 42))]
    sessions = [(sd, st) for sd in seeds for st in strategies]
    strat_names = " -> ".join([s.upper() for s in strategies])
    if len(sessions) > 1:
        print(f"\n🚀 [BENCHMARK MULTI-STRATEGI] Menjalankan {len(sessions)} sesi: {strat_names} "
              f"x seed {', '.join(map(str, seeds))} (masing-masing {args.rounds} round)")
    for idx, (sd, st) in enumerate(sessions):
        os.environ["SEED"] = str(sd)   # dibaca run_single_strategy dan fit_config
        if len(sessions) > 1:
            print(f"\n▶️ Sesi {idx + 1}/{len(sessions)}: {st.upper()} · seed {sd}", flush=True)
        run_single_strategy(st, args.rounds, server_address, args.min_clients)
        if idx < len(sessions) - 1:
            nsd, nst = sessions[idx + 1]
            print(f"\n⏸️ Menunggu 6 detik untuk pelepasan socket gRPC sebelum memulai {nst.upper()} · seed {nsd}...", flush=True)
            time.sleep(6)
    if len(sessions) > 1:
        print(f"🎉 SELURUH EKSPERIMEN ({strat_names} x {len(seeds)} seed) SELESAI!\n")

if __name__ == "__main__":
    main()
