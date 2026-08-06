"""Konstanta rancangan untuk seluruh pipeline.

Path diturunkan dari TA_DATA_ROOT (default ``<repo>/data``) supaya kode yang
sama bisa dipakai di mesin lokal maupun Colab tanpa diubah.
"""

from __future__ import annotations

import os
from pathlib import Path

# Path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("TA_DATA_ROOT", PROJECT_ROOT / "data"))

# Hasil unzip UAVVaste: images/ + annotations/annotations.json
UAVVASTE_DIR = DATA_ROOT / "UAVVaste"
UAVVASTE_IMAGES = UAVVASTE_DIR / "images"
UAVVASTE_ANNOTATIONS = UAVVASTE_DIR / "annotations" / "annotations.json"

ARTIFACTS_ROOT = DATA_ROOT / "artifacts"
RUNS_ROOT = DATA_ROOT / "runs"

# Pembagian data dan tiling
# ---------------------------------------------------------------------------
SEED = 42
VAL_RATIO = 0.2  # 618 latih, 154 validasi dari 772 citra

OVERLAP = 0.2         # default SAHI
MIN_AREA_RATIO = 0.1  # anotasi terpotong dibuang di bawah rasio ini

TILE_SIZES = (512, 1024, 2048)
DEFAULT_TILE_SIZE = 1024

# Object detector
# ---------------------------------------------------------------------------
DETECTOR_CANDIDATES = {
    "yolov8n": "yolov8n.pt",
    "yolo11n": "yolo11n.pt",
    "yolov10n": "yolov10n.pt",
}
DETECTOR_CHOICE = "yolo11n"

# Perbandingan varian dijalankan pada citra ter-resize, bukan pada tile.
COMPARE_EPOCHS = 100
COMPARE_IMGSZ = 640
COMPARE_BATCH = 16

DETECTOR_EPOCHS = 50
DETECTOR_PATIENCE = 20
# Batch tidak seragam karena memori GPU. LR tidak ikut disesuaikan, jadi ini
# variabel perancu yang diakui di Bab V.
DETECTOR_BATCH_PER_TILE = {512: 16, 1024: 8, 2048: 4}

DETECTOR_EVAL_CONF = 0.001  # rendah supaya ekor kurva PR tidak terpotong
DETECTOR_CLASS_NAMES = {0: "rubbish"}

# Gate classifier
# ---------------------------------------------------------------------------
GATE_IMG_SIZE = 224
GATE_BATCH = 64
GATE_EPOCHS = 10
GATE_LR = 1e-4
GATE_NUM_WORKERS = 2

# Urutan kelas wajib begini. Skor gate dibaca dari softmax[..., 0], jadi kalau
# tertukar seluruh keputusan penyaringan ikut terbalik.
GATE_CLASS_TO_IDX = {"ada": 0, "kosong": 1}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Selective tiling
# ---------------------------------------------------------------------------
NMS_IOU = 0.5
DEFAULT_TAU = 0.4  # ujung plateau AP-small, lihat kurva trade-off Bab IV
