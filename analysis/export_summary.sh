#!/usr/bin/env bash
# Kumpulkan semua hasil untuk skripsi ke results/summary/ (folder ini ikut Git), lalu tampilkan perintah push.
#
# Pemakaian (dari root repo, di mesin yang punya results/runs lengkap dan Python dengan numpy, scipy,
# matplotlib, torch; mis. laptop setelah menyalin metrics.json dari VM1):
#   bash analysis/export_summary.sh [results/runs]
#
# Langkah:
#   1. salin metrics.json tiap RUN UTAMA ke results/summary/runs/<run_id>.json (isi folder itu dibuat ulang)
#      + analysis_selection.json dan results/baselines/*.json bila ada
#   2. python analysis/summarize.py     -> tabel Bab 5 + ringkasan.txt
#   3. python analysis/make_figures.py  -> gambar 5.1, 5.2, B1-B10
#   4. python analysis/statistik_data.py --combine (bila results/summary/statistik/*.json sudah lengkap)
#   5. python analysis/ablasi_fedbb.py  -> results/summary/ablasi/ (tabel, gambar, salinan run varian)
#   6. tampilkan perintah git (TIDAK push otomatis)
# Hanya membaca results/runs; yang ditulis hanya results/summary/. Aman dijalankan berulang kali.
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS_DIR=${1:-results/runs}
PYTHON=${PYTHON:-python3}
OUT=results/summary
[ -d "$RUNS_DIR" ] || { echo "❌ $RUNS_DIR tidak ada" >&2; exit 1; }
mkdir -p "$OUT"

echo "== 1. Salin metrics.json run utama =="
rm -rf "$OUT/runs" && mkdir -p "$OUT/runs"
"$PYTHON" - "$RUNS_DIR" "$OUT/runs" <<'EOF'
import shutil, sys
from pathlib import Path
sys.path.insert(0, "analysis")
import common as cm
by, _ = cm.load_main_runs(sys.argv[1])
n = 0
for m, seeds in by.items():
    for s, r in seeds.items():
        shutil.copy2(Path(r["_dir"]) / "metrics.json", Path(sys.argv[2]) / f"{r['run_id']}.json")
        n += 1
print(f"   {n} run utama disalin ke {sys.argv[2]}")
EOF
SEL="$(dirname "$RUNS_DIR")/analysis_selection.json"
[ -f "$SEL" ] && cp "$SEL" "$OUT/" && echo "   analysis_selection.json disalin"
BASE="$(dirname "$RUNS_DIR")/baselines"
if ls "$BASE"/*.json >/dev/null 2>&1; then
  rm -rf "$OUT/baselines" && mkdir -p "$OUT/baselines" && cp "$BASE"/*.json "$OUT/baselines/"
  echo "   $(ls "$OUT/baselines" | wc -l | tr -d ' ') file baseline disalin"
else
  echo "   (belum ada results/baselines/*.json; baris baseline di Tabel 5.1 kosong)"
fi

echo; echo "== 2. Tabel Bab 5 =="
SUMMARY_OUT="$OUT" "$PYTHON" analysis/summarize.py "$RUNS_DIR"

echo; echo "== 3. Gambar =="
SUMMARY_OUT="$OUT" "$PYTHON" analysis/make_figures.py "$RUNS_DIR"

echo; echo "== 4. Statistik data =="
if [ -f "$OUT/statistik/ptbxl.json" ] && [ -f "$OUT/statistik/chapman.json" ] && [ -f "$OUT/statistik/g12ec.json" ]; then
  "$PYTHON" analysis/statistik_data.py --combine --out_dir "$OUT"
else
  echo "   dilewati: $OUT/statistik/{ptbxl,chapman,g12ec}.json belum lengkap (jalankan statistik_data.py di VM/Colab)"
fi

echo; echo "== 5. Ablasi FedBB =="
SUMMARY_OUT="$OUT" "$PYTHON" analysis/ablasi_fedbb.py "$RUNS_DIR"

echo; echo "== 6. Selesai. Periksa isinya, lalu kirim ke GitHub: =="
cat <<EOF
   git status --short $OUT
   git add $OUT
   git commit -m "hasil: ringkasan skripsi (tabel, gambar, metrics run utama)"
   git push origin main
EOF
