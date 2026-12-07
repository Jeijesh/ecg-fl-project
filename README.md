# ECG-FL: Perbandingan Metode Federated Learning pada EKG 12-Lead Multi-Dataset

Kode skripsi yang membandingkan enam metode federated learning (FedAvg, FedProx, SCAFFOLD, FedBN,
FedBB, FedSOL) pada klasifikasi aritmia EKG 12-lead multi-label (24 kelas; pasangan ekuivalen CinC digabung) dengan tiga client
(PTB-XL, Chapman-Shaoxing, G12EC) dan model ResNet1D, di atas Flower.

## Kebutuhan

- Python 3.10+ dan paket di `requirements.txt`
- Docker (satu image untuk dashboard/server, client, dan tool data) dan Ansible untuk deployment
- Topologi: 1 server (dashboard + Flower) dan 3 client; lihat `ansible/README.md`

## Data

Sumber: PTB-XL v1.0.3, Chapman-Shaoxing (ecg-arrhythmia v1.0.0), CinC 2020 v1.0.2 (training/georgia).

```bash
python3 download_data.py --dataset <ptbxl|chapman|g12ec>
python3 preprocess_data.py --dataset <ptbxl|chapman|g12ec>   # -> data/<nama>_preprocessed.pt
```

File `.pt` menyimpan `record_ids` dan `patient_ids` dengan urutan deterministik (diurutkan menurut
nama rekaman). File `.pt` lama tanpa kedua kunci ini ditolak; jalankan ulang preprocessing.
G12EC tidak punya ID pasien di header, sehingga dibagi per rekaman (keterbatasan).

## Split

Split per pasien 70/15/15 (latih/validasi/uji), dibuat sekali dan disimpan di `splits/`
(`<dataset>_split_seed42.json`, hanya berisi nama rekaman). Seed split dikendalikan
`DATA_SPLIT_SEED` (tetap 42); seed model `SEED` (misalnya 42, 43, 44) tidak mengubah split.
Folder `splits/` di-mount ke container client (`SPLIT_DIR=/app/splits`).

## Menjalankan satu run

```bash
docker compose up -d --build dashboard                       # server + dashboard (http://localhost:8501)
SERVER_ADDRESS=<ip-server>:8081 docker compose --profile clients up -d
```

Variabel lingkungan server (diteruskan dasbor): `SEED`, `LOCAL_EPOCHS=1`, `NUM_ROUNDS=40`,
`LEARNING_RATE`, `BATCH_SIZE`, `LOCAL_OPTIMIZER` (`adam`|`sgd`; SCAFFOLD selalu SGD),
`PROXIMAL_MU`, `FEDBB_ALPHA`, `FEDBB_USE_PNB` (`1`|`0`), `FEDSOL_MU`, `FEDSOL_RHO`.
Pasangan SCAFFOLD yang adil adalah FedAvg dengan `LOCAL_OPTIMIZER=sgd` dan lr yang sama.

Setiap round, client mengevaluasi model global pada data validasi dan uji. Round terbaik dipilih
dari Macro-F1 validasi; yang dilaporkan adalah metrik uji pada round itu. Hasil tiap run ada di
`results/runs/<strategi>-<waktu>/metrics.json` (termasuk `seed`, `data_split_seed`, `optimizer`,
volume komunikasi `upload_mib_total` / `download_mib_total` dalam MiB = 1.048.576 byte).

## Baseline

```bash
python -m src.baselines --mode central --seed 42
python -m src.baselines --mode local --client g12ec --seed 42   # ptbxl | chapman | g12ec
```

Hasil di `results/baselines/`. Samakan `--lr` dan `--batch_size` dengan run FL.

## Ringkasan hasil

```bash
python analysis/summarize.py results/runs
```

Menampilkan rata-rata ± SD antar seed (data uji), per client, volume komunikasi, serta t-test
berpasangan per seed dengan CI 95% selisih rata-rata terhadap FedAvg (dan SCAFFOLD vs FedAvg-SGD).
Salin `metrics.json` tiap run ke `results/summary/` bila ingin dibagikan (`.gitignore` sudah
mengizinkan folder itu).

## Pemetaan kode ke skripsi

| File | Isi |
| --- | --- |
| `preprocess_data.py`, `src/preprocessing/` | Pra-pemrosesan, label 24 kelas, ID pasien |
| `src/splits.py` | Split per pasien 70/15/15 |
| `src/client.py`, `src/server.py` | Client/server Flower, evaluasi validasi + uji |
| `src/strategies/fedbb.py` | FedBB (PNB loss + CBR) |
| `src/strategies/fedsol.py` | FedSOL (perturbasi searah gradien proksimal) |
| `src/strategies/scaffold.py` | Server SCAFFOLD (client: Option II, SGD) |
| `src/baselines.py` | Baseline terpusat dan lokal |
| `analysis/summarize.py` | Agregasi antar-seed dan uji statistik |
