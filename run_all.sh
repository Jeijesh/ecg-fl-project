#!/usr/bin/env bash
# Menjalankan seluruh run utama berurutan dari VM server, DI DALAM container dasbor
# (port Flower di container 8080 -> host 8081; tidak menyentuh port 8080 milik proyek lain).
#
# Pemakaian (di VM1, dalam tmux agar tidak mati saat SSH putus):
#   tmux new -s fl
#   cd /opt/ecg-fl-project && bash run_all.sh
#
# Prasyarat: container `fl-dashboard` jalan, ketiga client aktif (mode auto), dan tidak ada run
# yang sedang berjalan dari dasbor. Jangan memulai run dari dasbor selama skrip ini berjalan.
set -uo pipefail
cd "$(dirname "$0")"
CONTAINER=${CONTAINER:-fl-dashboard}
mkdir -p logs

NUM_ROUNDS=${NUM_ROUNDS:-30}
LEARNING_RATE_SGD=${LEARNING_RATE_SGD:-0.03}   # lr SGD (SCAFFOLD, FedAvg-SGD); tidak dipilih lewat validasi
SEEDS=${SEEDS:-"42 43 44"}
MODEL_WIDTH=${MODEL_WIDTH:-64}                 # lebar ResNet1D (base_filters): 64/48/32/24/16

run() {  # run <optimizer> <strategi> <log>
  docker exec \
    -e NUM_ROUNDS="$NUM_ROUNDS" -e LOCAL_EPOCHS=1 -e BATCH_SIZE=128 \
    -e LEARNING_RATE=0.001 -e LEARNING_RATE_SGD="$LEARNING_RATE_SGD" \
    -e PROXIMAL_MU=0.01 -e FEDBB_ALPHA=0.5 -e FEDBB_USE_PNB=1 -e FEDSOL_RHO=0.05 \
    -e DATA_SPLIT_SEED=42 -e MODEL_WIDTH="$MODEL_WIDTH" -e SEED="$SEED" -e LOCAL_OPTIMIZER="$1" \
    "$CONTAINER" python3 -m src.server --strategy "$2" --rounds "$NUM_ROUNDS" --min_clients 3 \
    2>&1 | tee -a "logs/$3"
}

for SEED in $SEEDS; do
  # Lima metode Adam + SCAFFOLD (SCAFFOLD otomatis SGD dan memakai LEARNING_RATE_SGD)
  run adam fedavg,fedprox,fedbn,fedbb,fedsol,scaffold "run_all_seed${SEED}_adam.log"
  sleep 10
  # Pasangan adil untuk SCAFFOLD: FedAvg dengan SGD
  run sgd fedavg "run_all_seed${SEED}_sgd.log"
  sleep 10
done
echo "Selesai. Ringkas hasil: docker exec $CONTAINER python3 analysis/summarize.py results/runs"
