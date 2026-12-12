#!/usr/bin/env bash
# Baseline terpusat (central) dan lokal (local, tiap client) untuk seed 67, 68, 69, lebar 64, 30 epoch.
# Bukan bagian dari FL: tidak menyentuh server/client Flower, aman dijalankan di Colab atau mesin lain.
#
# Pemakaian (dari root repo):
#   bash run_baselines.sh
#   SEEDS="67" bash run_baselines.sh                       # hanya satu seed
#   SYNC_DIR=/content/drive/MyDrive/ecg-fl/baselines bash run_baselines.sh   # salin hasil tiap run selesai
#
# Butuh: data/<client>_preprocessed.pt dan splits/<client>_split_seed42.json (salinan dari VM, JANGAN dibuat ulang).
# Bisa dijalankan ulang: run yang file hasilnya sudah ada dilewati (hapus filenya untuk mengulang).
set -euo pipefail
cd "$(dirname "$0")"

SEEDS=${SEEDS:-"67 68 69"}
EPOCHS=${EPOCHS:-30}
BASE_FILTERS=${BASE_FILTERS:-64}
DATA_DIR=${DATA_DIR:-data}
export SPLIT_DIR=${SPLIT_DIR:-splits}
SYNC_DIR=${SYNC_DIR:-}
PYTHON=${PYTHON:-python3}
CLIENTS="ptbxl chapman g12ec"

for c in $CLIENTS; do
  [ -f "$DATA_DIR/${c}_preprocessed.pt" ] || { echo "❌ Tidak ada $DATA_DIR/${c}_preprocessed.pt" >&2; exit 1; }
  # Tanpa file split, src.splits akan MEMBUAT split baru -> hasil tidak sebanding dengan run FL.
  [ -f "$SPLIT_DIR/${c}_split_seed42.json" ] || { echo "❌ Tidak ada $SPLIT_DIR/${c}_split_seed42.json (salin dari VM)" >&2; exit 1; }
done

suffix=""
[ "$BASE_FILTERS" != "64" ] && suffix="-w$BASE_FILTERS"
mkdir -p results/baselines

run() {   # $1 = mode, $2 = client (kosong untuk central), $3 = seed
  local tag=$1; [ -n "$2" ] && tag="local-$2"
  local out="results/baselines/${tag}${suffix}-seed$3.json"
  if [ -f "$out" ]; then echo "⏭️  $out sudah ada, dilewati"; return; fi
  echo "=== $tag seed $3 ($EPOCHS epoch, lebar $BASE_FILTERS) ==="
  local extra=(); [ -n "$2" ] && extra=(--client "$2")
  "$PYTHON" -m src.baselines --mode "$1" ${extra[@]+"${extra[@]}"} --seed "$3" --split_seed 42 \
    --epochs "$EPOCHS" --base_filters "$BASE_FILTERS" --data_dir "$DATA_DIR"
  if [ -n "$SYNC_DIR" ]; then mkdir -p "$SYNC_DIR" && cp "$out" "$SYNC_DIR/" && echo "☁️  disalin ke $SYNC_DIR"; fi
}

for s in $SEEDS; do
  run central "" "$s"
  for c in $CLIENTS; do run local "$c" "$s"; done
done
echo "Selesai. Hasil: results/baselines/"
