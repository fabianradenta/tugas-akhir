"""Pemilihan, pelatihan, dan evaluasi object detector.

Perbandingan varian nano dijalankan pada citra utuh ter-resize, sedangkan
detektor yang terpilih dilatih ulang pada data hasil tiling.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
from ultralytics import YOLO

from selective_tiling import config, evaluate


def evaluate_coco(
    weights: Path,
    gt_coco: Path,
    image_dir: Path,
    imgsz: int = config.COMPARE_IMGSZ,
    conf: float = config.DETECTOR_EVAL_CONF,
    iou: float = 0.6,
) -> dict[str, float]:
    """Jalankan detektor pada data validasi lalu hitung AP dengan pycocotools."""
    ground_truth = json.loads(Path(gt_coco).read_text())
    name_to_id = {im["file_name"]: im["id"] for im in ground_truth["images"]}
    category_id = ground_truth["categories"][0]["id"]

    model = YOLO(str(weights))
    results = model.predict(
        str(image_dir), imgsz=imgsz, conf=conf, iou=iou, stream=True, verbose=False
    )

    predictions = []
    for result in results:
        image_id = name_to_id.get(Path(result.path).name)
        if image_id is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            predictions.append(
                {
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],  # COCO minta w dan h
                    "score": float(box.conf[0]),
                }
            )

    if not predictions:
        raise RuntimeError(
            "Detektor tidak menghasilkan deteksi sama sekali. "
            "Periksa bobot model dan direktori citra sebelum melanjutkan."
        )

    return evaluate.evaluate_predictions(predictions, gt_coco)


def load_detector(
    weights: Path,
    imgsz: int = config.DEFAULT_TILE_SIZE,
    conf: float = config.DETECTOR_EVAL_CONF,
) -> Callable[[np.ndarray], list[tuple[float, float, float, float, float]]]:
    """Muat detektor terlatih menjadi fungsi kanvas -> daftar deteksi.

    Deteksi dikembalikan dalam koordinat piksel kanvas, jadi pipeline tinggal
    menggesernya ke koordinat citra utuh.
    """
    model = YOLO(str(weights))

    def detect(canvas: np.ndarray):
        result = model.predict(canvas, imgsz=imgsz, conf=conf, verbose=False)[0]
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append((x1, y1, x2 - x1, y2 - y1, float(box.conf[0])))
        return detections

    return detect


def compare_variants(
    data_yaml: Path,
    gt_coco: Path,
    image_dir: Path,
    variants: dict[str, str] | None = None,
    epochs: int = config.COMPARE_EPOCHS,
) -> dict[str, dict[str, float]]:
    """Latih tiap varian YOLO nano pada konfigurasi identik lalu bandingkan.

    Kriteria pemilihan adalah AP-small, karena itu metrik utama tugas akhir.
    """
    variants = variants or config.DETECTOR_CANDIDATES
    project = Path(config.RUNS_ROOT) / "perbandingan"

    scores = {}
    for name, checkpoint in variants.items():
        print(f">>> Melatih {name} ...")
        model = YOLO(checkpoint)
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=config.COMPARE_IMGSZ,
            batch=config.COMPARE_BATCH,
            seed=config.SEED,
            project=str(project),
            name=name,
            exist_ok=True,
            verbose=False,
        )
        best = project / name / "weights" / "best.pt"
        scores[name] = evaluate_coco(best, gt_coco, image_dir, imgsz=config.COMPARE_IMGSZ)
        print(f"    {name}: {scores[name]}")

    terbaik = max(scores, key=lambda n: scores[n]["AP-small"])
    print(f"\nAP-small tertinggi: {terbaik}")
    return scores


def train(
    data_yaml: Path,
    tile_size: int = config.DEFAULT_TILE_SIZE,
    model_name: str = config.DETECTOR_CHOICE,
    epochs: int = config.DETECTOR_EPOCHS,
    resume: bool = True,
) -> Path:
    """Latih detektor terpilih pada data hasil tiling.

    Kembalikan path bobot terbaik.
    """
    project = Path(config.RUNS_ROOT) / "detektor"
    run_name = f"{model_name}_{tile_size}"
    last = project / run_name / "weights" / "last.pt"

    # Pelatihan di Colab kerap terputus sebelum selesai, jadi kalau ada
    # checkpoint sebelumnya pelatihan disambung, bukan diulang dari awal.
    if resume and last.exists():
        print(f">>> Melanjutkan dari {last}")
        YOLO(str(last)).train(resume=True)
    else:
        print(f">>> Melatih {model_name} pada tile {tile_size}x{tile_size}")
        YOLO(f"{model_name}.pt").train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=tile_size,
            batch=config.DETECTOR_BATCH_PER_TILE[tile_size],
            patience=config.DETECTOR_PATIENCE,
            seed=config.SEED,
            project=str(project),
            name=run_name,
            save_period=5,
            exist_ok=True,
        )

    best = project / run_name / "weights" / "best.pt"
    print(f"Bobot terbaik: {best}")
    return best
