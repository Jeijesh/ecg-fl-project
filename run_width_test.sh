#!/usr/bin/env bash
# USANG: lebar model sudah ditetapkan base_filters=64. Disimpan hanya untuk mereproduksi uji lebar lama.
# Skrip ini menyalakan server Flower sendiri, jadi akan BENTROK dengan run utama yang sedang berjalan.
# Hanya jalan bila diminta eksplisit: USANG_OK=1 bash run_width_test.sh
if [ "${USANG_OK:-0}" != "1" ]; then
  echo "run_width_test.sh USANG (lebar sudah ditetapkan 64). Jalankan dengan USANG_OK=1 bila benar-benar perlu." >&2
  exit 1
fi
# Uji lebar ResNet1D lewat FL sungguhan: FedAvg (Adam), NUM_ROUNDS round, tiap lebar x tiap seed.
# Run ditandai RUN_TAG=width-test sehingga TIDAK masuk analisis utama (summarize.py / dasbor).
#
# Pemakaian (di VM1, dalam tmux; tidak boleh ada run lain dari dasbor selama berjalan):
#   tmux new -s width
#   cd /opt/ecg-fl-project && bash run_width_test.sh
#   # opsi: SEEDS="42 43 44" WIDTHS="64 32" NUM_ROUNDS=5 bash run_width_test.sh
#   # cepat (1/20 data latih, 1/4 val/test): TRAIN_FRACTION=0.05 EVAL_FRACTION=0.25 bash run_width_test.sh
# Lalu:  docker exec fl-dashboard python3 analysis/compare_width_fl.py results/runs
set -uo pipefail
cd "$(dirname "$0")"
CONTAINER=${CONTAINER:-fl-dashboard}
NUM_ROUNDS=${NUM_ROUNDS:-5}
SEEDS=${SEEDS:-"42 43 44 45 46"}
WIDTHS=${WIDTHS:-"64 48 32 16"}
TRAIN_FRACTION=${TRAIN_FRACTION:-1}   # mis. 0.05 = 1/20 data latih (subset tetap, sama untuk semua lebar)
EVAL_FRACTION=${EVAL_FRACTION:-1}     # fraksi data val/test; terlalu kecil -> kelas langka hilang, hasil berisik
mkdir -p logs

# Urutan per seed (semua lebar untuk seed 42 dulu), agar hasil parsial sudah bisa dibandingkan berpasangan.
for SEED in $SEEDS; do
  for W in $WIDTHS; do
    echo "=== width-test: lebar $W, seed $SEED, $NUM_ROUNDS round ===" | tee -a logs/width_test.log
    docker exec \
      -e NUM_ROUNDS="$NUM_ROUNDS" -e LOCAL_EPOCHS=1 -e BATCH_SIZE=128 -e LEARNING_RATE=0.001 \
      -e DATA_SPLIT_SEED=42 -e SEED="$SEED" -e LOCAL_OPTIMIZER=adam -e MODEL_WIDTH="$W" \
      -e RUN_TAG=width-test -e SMOKE_MAX_BATCHES=0 \
      -e TRAIN_FRACTION="$TRAIN_FRACTION" -e EVAL_FRACTION="$EVAL_FRACTION" \
      "$CONTAINER" python3 -m src.server --strategy fedavg --rounds "$NUM_ROUNDS" --min_clients 3 \
      2>&1 | tee -a logs/width_test.log
    sleep 10
  done
done
echo "Selesai. Bandingkan: docker exec $CONTAINER python3 analysis/compare_width_fl.py results/runs"
