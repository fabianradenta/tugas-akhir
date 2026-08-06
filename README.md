# Selective Tiling Berbasis Gate Classifier untuk Deteksi Objek Berukuran Kecil pada Citra Drone

*Source code* Tugas Akhir **“Strategi *Selective Tiling* Berbasis *Gate Classifier* untuk Deteksi Sampah Berukuran Kecil pada Citra Drone di *Edge Device*”** oleh Fabian Radenta Bangun, 13522105, Teknik Informatika ITB.

## Overview

Repo ini berisi implementasi strategi *selective tiling* untuk mengurangi beban komputasi pada deteksi objek berukuran kecil di citra drone.

Citra drone beresolusi tinggi dipotong menjadi beberapa *tile*. Setiap *tile* kemudian diperiksa oleh *gate classifier* ringan berbasis MobileNetV2 untuk menyaring tile yang kosong. Hanya tile yang dianggap memiliki objek yang diteruskan ke *object detector* YOLO11n. Hasil deteksi dari seluruh tile kemudian digabungkan menggunakan NMS.

Eksperimen menggunakan dataset UAVVaste dengan sampah sebagai studi kasus. Target *deployment* untuk eksperimen ini adalah Raspberry Pi 4.

## Struktur Repo

```text
src/selective_tiling/
  config.py            Konstanta eksperimen dan lokasi data
  data.py              Slicing SAHI, konversi COCO ke YOLO, dan penyiapan data gate
  detector.py          Perbandingan varian YOLO serta pelatihan/evaluasi detektor
  gate.py              Pelatihan dan evaluasi gate classifier (MobileNetV2)
  pipeline.py          Pipeline utama: tile -> gate -> detector -> NMS
  evaluate.py          Evaluasi COCO AP dan sweep threshold
  export_edge.py       Ekspor model untuk edge device
  edge_runtime.py      Menjalankan model hasil ekspor di edge device

scripts/               Entry-point CLI
notebooks/             Notebook Google Colab
weights/               Bobot model hasil pelatihan
```

`pipeline.py` menerima gate dan detektor sebagai fungsi yang di-*inject*, sehingga alur yang sama dapat digunakan untuk model PyTorch maupun model yang sudah diekspor ke ONNX dan LiteRT.

Proses pemotongan citra menggunakan geometri yang sama dengan SAHI agar posisi dan jumlah tile konsisten dengan dataset yang digunakan saat melatih detektor.

## Instalasi

Dibutuhkan Python >= 3.10. Dependensi dipisah menurut kebutuhan, karena
Raspberry Pi tidak perlu memasang PyTorch maupun Ultralytics.

```bash
pip install -e ".[train]"    # pelatihan dan evaluasi, mesin ber-GPU
pip install -e ".[edge]"     # konversi model ke ONNX dan LiteRT
pip install -e ".[pi]"       # menjalankan model di Raspberry Pi
```

Mode *editable* digunakan agar `import selective_tiling` dapat digunakan dari berbagai lokasi.

## Lokasi Data

Semua path data menggunakan satu root yang dapat diubah melalui environment variable `TA_DATA_ROOT`. Default-nya adalah `./data`.

```bash
export TA_DATA_ROOT=/path/ke/data
```

Untuk Colab:

```python
os.environ["TA_DATA_ROOT"] = "/content"
```

Dataset UAVVaste hasil unzip diletakkan di:

```text
$TA_DATA_ROOT/UAVVaste/
├── images/
└── annotations/
    └── annotations.json
```

Dataset UAVVaste dapat diperoleh dari repositori resminya (Kraft dkk., 2021).

## Cara Pakai

Eksperimen dapat dijalankan melalui CLI atau Google Colab. Keduanya menggunakan fungsi yang sama dari `src/`.

### CLI

Perintah berikut dijalankan pada mesin dengan GPU.

```bash
python scripts/prepare_data.py --baseline
python scripts/prepare_data.py --tile-size 1024

python scripts/train_detector.py --model yolo11n
python scripts/train_gate.py --tile-size 1024

python scripts/evaluate.py --tile-size 1024 --sweep-tau

python scripts/run_demo.py --image contoh.jpg --tau 0.4
python scripts/export_edge.py --tile-size 1024
```

Dua perintah terakhir bersifat opsional dan digunakan untuk demo visual serta ekspor model ke *edge device*.

`prepare_data.py` menyimpan hasil preprocessing di `$TA_DATA_ROOT/artifacts/`:

```text
baseline_yolo/       Dataset citra utuh
yolo_<ukuran>/       Dataset hasil tiling untuk detektor
gate_<ukuran>/       Dataset gate classifier
  ├── ada/
  └── kosong/
```

### Google Colab

Eksperimen juga dapat dijalankan melalui:

```text
notebooks/tugas_akhir_clean.ipynb
```

Notebook tersebut meng-*import* `selective_tiling` dan menggunakan fungsi yang sama dengan jalur CLI.

> Perintah dan konfigurasi pada beberapa skrip masih dapat berubah seiring finalisasi eksperimen.

## Catatan Reproduksi

* `ultralytics` dikunci pada versi `8.3.40` karena API metrik AP berdasarkan ukuran objek sensitif terhadap versi.
* Semua eksperimen menggunakan `seed = 42` dan satu *validation split* tetap yang terdiri dari 154 citra.
* Tidak ada *test set* terpisah maupun *cross-validation*, sehingga hasil validasi dapat bersifat optimistik. Keterbatasan ini dibahas pada Bab V laporan.
* *Batch size* detektor berbeda untuk setiap ukuran tile karena keterbatasan memori GPU:

  * 512: batch size 16
  * 1024: batch size 8
  * 2048: batch size 4

### Edge Deployment

Konfigurasi akhir menjalankan YOLO11n menggunakan ONNX Runtime dan gate classifier menggunakan LiteRT. Keduanya menggunakan floating-point 32-bit (FP32).

Jalur kuantisasi INT8 tetap tersedia di `export_edge.py` sebagai bagian dari percobaan. Namun, hasil INT8 tidak digunakan pada konfigurasi akhir karena kuantisasi menyebabkan penurunan *confidence score* detektor.

Menjalankan di Raspberry Pi, tanpa perlu PyTorch maupun Ultralytics:

```bash
pip install -e ".[pi]"

python scripts/run_edge.py \
    --images val_all \
    --detector weights/detector_1024.onnx \
    --gate weights/gate_1024.tflite \
    --tau 0.4
```

Tiap citra diproses dua kali, sekali tanpa penyaringan dan sekali dengan gate, sehingga penghematan waktunya terukur pada perangkat yang sama. Hasil per citra ditulis bertahap agar proses yang terputus tidak kehilangan seluruh hasil.

## Bobot Model

Folder `weights/` memuat bobot yang dipakai pada konfigurasi akhir untuk ukuran *tile* 1024:

```text
detector_1024.onnx         YOLO11n, ONNX Runtime FP32 (10 MB)
gate_1024.tflite           MobileNetV2, LiteRT FP32 (8,4 MB)
detector_1024_int8.tflite  Varian INT8 yang tidak dipakai (2,9 MB)
```

Varian INT8 disertakan hanya sebagai dokumentasi percobaan kuantisasi yang dilaporkan pada Bab IV. Bobot untuk ukuran *tile* 512 dan 2048, serta *checkpoint* PyTorch (`.pt`), tidak disertakan karena ukurannya dan dapat dihasilkan ulang melalui `scripts/train_detector.py` dan `scripts/export_edge.py`.
