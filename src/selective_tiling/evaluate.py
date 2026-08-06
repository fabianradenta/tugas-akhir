"""Evaluasi akurasi dan penyapuan titik operasi tau.

Rekaman tile dikumpulkan sekali lewat ``pipeline.collect``, lalu ambang tau
diterapkan berulang di sini. Dengan begitu kurva trade-off tidak menuntut
inferensi ulang untuk tiap nilai tau.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
from pathlib import Path

from selective_tiling import config
from selective_tiling.pipeline import Detection, nms

TAU_VALUES = tuple(round(0.1 * i, 1) for i in range(10))

# COCOeval mengembalikan stats sebagai larik tanpa nama. Pemetaan indeksnya
# dicatat di sini supaya tidak perlu dihafal dan tidak salah baca.
COCO_STATS = {
    "mAP": 0,
    "AP-small": 3,
    "AP-medium": 4,
    "AP-large": 5,
    "AR-small": 9,
}


def evaluate_predictions(predictions: list[dict], gt_coco: Path) -> dict[str, float]:
    """Hitung AP dan AR sederet prediksi terhadap anotasi acuan."""
    # pycocotools hanya dibutuhkan di sini, sedangkan penyaringan tau dan
    # pemilihan titik operasi di bawah murni perhitungan biasa.
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not predictions:
        raise ValueError("Tidak ada prediksi untuk dievaluasi.")

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(predictions, handle)
        pred_path = handle.name

    try:
        with contextlib.redirect_stdout(io.StringIO()):  # COCO dan summarize berisik
            coco_gt = COCO(str(gt_coco))
            evaluation = COCOeval(coco_gt, coco_gt.loadRes(pred_path), iouType="bbox")
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
    finally:
        Path(pred_path).unlink(missing_ok=True)

    # float() supaya nilainya tidak terbawa sebagai np.float64 ke CSV dan cetakan.
    return {name: round(float(evaluation.stats[i]), 3) for name, i in COCO_STATS.items()}


def predictions_at_tau(
    records_by_image: dict[str, list],
    name_to_id: dict[str, int],
    category_id: int,
    tau: float,
    nms_iou: float = config.NMS_IOU,
) -> tuple[list[dict], int, int]:
    """Terapkan ambang tau pada rekaman tile lalu gabungkan dengan NMS.

    Kembalikan (prediksi COCO, jumlah tile diproses, jumlah tile total).
    """
    predictions: list[dict] = []
    n_processed = n_total = 0

    for file_name, records in records_by_image.items():
        image_id = name_to_id.get(file_name)
        kept: list[Detection] = []

        for record in records:
            n_total += 1
            if record.gate_score < tau:
                continue
            n_processed += 1
            kept.extend(record.detections)

        if image_id is None:
            continue
        for x, y, w, h, score in nms(kept, nms_iou):
            predictions.append(
                {
                    "image_id": int(image_id),
                    "category_id": int(category_id),
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "score": float(score),
                }
            )

    return predictions, n_processed, n_total


def sweep_tau(
    records_by_image: dict[str, list],
    gt_coco: Path,
    taus: tuple[float, ...] = TAU_VALUES,
    nms_iou: float = config.NMS_IOU,
) -> list[dict]:
    """Susun kurva trade-off untuk sederet nilai tau.

    tau = 0,0 setara tiling penuh, karena tidak ada tile yang dibuang.
    """
    ground_truth = json.loads(Path(gt_coco).read_text())
    name_to_id = {im["file_name"]: im["id"] for im in ground_truth["images"]}
    category_id = ground_truth["categories"][0]["id"]

    rows = []
    header = f"{'tau':>5} | {'tile (%)':>8} | {'AP-small':>8} | {'AP-all':>7} | {'AR-small':>8}"
    print(header)
    print("-" * len(header))

    for tau in taus:
        predictions, n_processed, n_total = predictions_at_tau(
            records_by_image, name_to_id, category_id, tau, nms_iou
        )
        if not predictions:
            print(f"{tau:>5.1f} | tidak ada deteksi yang lolos, tau dilewati")
            continue

        metrics = evaluate_predictions(predictions, gt_coco)
        row = {
            "tau": tau,
            "tile_diproses_persen": round(100 * n_processed / n_total, 1),
            **metrics,
        }
        rows.append(row)
        print(
            f"{tau:>5.1f} | {row['tile_diproses_persen']:>7.1f}% | "
            f"{metrics['AP-small']:>8.3f} | {metrics['mAP']:>7.3f} | "
            f"{metrics['AR-small']:>8.3f}"
        )

    return rows


def pick_operating_point(rows: list[dict], tolerance: float = 0.005) -> dict:
    """Pilih tau terhemat yang AP-small-nya masih setara puncak.

    Kurva AP-small mendatar pada rentang tau rendah, jadi titik operasi diambil
    di ujung plateau. Toleransi kecil dipakai supaya selisih yang masih dalam
    rentang variasi wajar tidak dianggap penurunan.
    """
    if not rows:
        raise ValueError("Tidak ada baris hasil untuk dipilih.")

    puncak = max(row["AP-small"] for row in rows)

    # pycocotools mengembalikan -1 bila tidak ada objek kecil pada data acuan.
    # Tanpa penjagaan ini seluruh baris tampak setara dan titik operasi terpilih
    # akan terlihat meyakinkan padahal tidak bermakna.
    if puncak < 0:
        raise ValueError(
            "AP-small bernilai -1 pada seluruh nilai tau, artinya data acuan tidak "
            "memuat objek berukuran kecil menurut kriteria COCO. Titik operasi tidak "
            "dapat dipilih. Periksa apakah data validasi yang dipakai sudah benar."
        )

    layak = [row for row in rows if row["AP-small"] >= puncak - tolerance]
    return min(layak, key=lambda row: row["tile_diproses_persen"])


def save_rows(rows: list[dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path
