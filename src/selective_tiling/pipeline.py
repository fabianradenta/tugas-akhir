"""Strategi selective tiling: potong, saring dengan gate, deteksi, gabungkan.

Gate classifier dan object detector disuntikkan sebagai callable, jadi alur di
sini sama saja dipakai dengan model PyTorch di Colab maupun ONNX dan LiteRT di
Raspberry Pi. Yang dijaga tetap sama hanyalah geometri tile dan penggabungan
deteksinya.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from selective_tiling import config

# (x, y, lebar, tinggi, skor) memakai koordinat piksel, sudut kiri atas.
Detection = tuple[float, float, float, float, float]

# Nilai abu-abu letterbox bawaan YOLO.
PAD_VALUE = 114

# Tile yang lebih tipis dari ini muncul di tepi citra dan tidak layak dideteksi.
MIN_TILE_PIXELS = 10


def tile_boxes(
    height: int,
    width: int,
    tile_size: int = config.DEFAULT_TILE_SIZE,
    overlap_ratio: float = config.OVERLAP,
) -> list[tuple[int, int, int, int]]:
    """Hitung kotak tile (x0, y0, x1, y1) untuk satu citra.

    Ini replikasi calc_slice_bboxes milik SAHI, termasuk cara menggeser tile
    tepi ke dalam. Jangan dirapikan, karena jumlah dan posisi tile harus sama
    persis dengan data yang dipakai melatih detektor. Implementasi awal tugas
    akhir sempat memakai rumus sendiri dan meleset 1 sampai 3 piksel per tile.
    """
    overlap = int(overlap_ratio * tile_size)
    boxes = []
    y_min = y_max = 0
    while y_max < height:
        x_min = x_max = 0
        y_max = y_min + tile_size
        while x_max < width:
            x_max = x_min + tile_size
            if y_max > height or x_max > width:
                xmax, ymax = min(width, x_max), min(height, y_max)
                xmin, ymin = max(0, xmax - tile_size), max(0, ymax - tile_size)
                boxes.append((xmin, ymin, xmax, ymax))
            else:
                boxes.append((x_min, y_min, x_max, y_max))
            x_min = x_max - overlap
        y_min = y_max - overlap
    return boxes


def letterbox(tile: np.ndarray, size: int, pad_value: int = PAD_VALUE) -> np.ndarray:
    """Tempel tile ke kanvas persegi tanpa mengubah rasio aspek.

    Tile di tepi citra bisa lebih pendek di satu sisi. Kalau di-resize, objek
    ikut gepeng dan detektor meleset, jadi sisanya diisi warna netral.
    """
    h, w = tile.shape[:2]
    if (h, w) == (size, size):
        return tile
    canvas = np.full((size, size, 3), pad_value, dtype=tile.dtype)
    canvas[:h, :w] = tile
    return canvas


def nms(detections: Sequence[Detection], iou_threshold: float = config.NMS_IOU) -> list[Detection]:
    """Buang deteksi ganda pada objek yang sama.

    Diperlukan karena tile saling tumpang tindih, sehingga satu objek di area
    perbatasan bisa terdeteksi lebih dari sekali.
    """
    if not detections:
        return []

    d = np.asarray(detections, dtype=float)
    x1, y1 = d[:, 0], d[:, 1]
    x2, y2 = d[:, 0] + d[:, 2], d[:, 1] + d[:, 3]
    areas = d[:, 2] * d[:, 3]
    order = d[:, 4].argsort()[::-1]

    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_threshold]

    return [tuple(row) for row in d[keep]]


def to_global(detections: Sequence[Detection], x0: int, y0: int) -> list[Detection]:
    """Geser deteksi dari koordinat tile ke koordinat citra utuh."""
    return [(x + x0, y + y0, w, h, score) for x, y, w, h, score in detections]


@dataclass
class TileRecord:
    """Satu tile beserta skor gate dan deteksi mentahnya.

    Deteksi disimpan walaupun gate menolak tile, supaya satu kali proses cukup
    untuk mengevaluasi banyak nilai tau sekaligus.
    """

    x0: int
    y0: int
    width: int
    height: int
    gate_score: float
    detections: list[Detection] = field(default_factory=list)


@dataclass
class ImageResult:
    detections: list[Detection]
    n_tiles: int
    n_processed: int
    records: list[TileRecord] = field(default_factory=list)

    @property
    def processed_ratio(self) -> float:
        return self.n_processed / self.n_tiles if self.n_tiles else 0.0


class SelectiveTiling:
    """Alur lengkap dari citra utuh sampai deteksi akhir.

    ``gate`` menerima satu tile dan mengembalikan P(ada). ``detector`` menerima
    kanvas tile dan mengembalikan deteksi dalam koordinat piksel kanvas.
    """

    def __init__(
        self,
        gate: Callable[[np.ndarray], float],
        detector: Callable[[np.ndarray], list[Detection]],
        tile_size: int = config.DEFAULT_TILE_SIZE,
        overlap_ratio: float = config.OVERLAP,
        tau: float = config.DEFAULT_TAU,
        nms_iou: float = config.NMS_IOU,
    ) -> None:
        self.gate = gate
        self.detector = detector
        self.tile_size = tile_size
        self.overlap_ratio = overlap_ratio
        self.tau = tau
        self.nms_iou = nms_iou

    def _iter_tiles(self, image: np.ndarray):
        for x0, y0, x1, y1 in tile_boxes(
            image.shape[0], image.shape[1], self.tile_size, self.overlap_ratio
        ):
            tile = image[y0:y1, x0:x1]
            if min(tile.shape[:2]) < MIN_TILE_PIXELS:
                continue
            yield x0, y0, tile

    def run(self, image: np.ndarray, tau: float | None = None) -> ImageResult:
        """Jalankan strategi sungguhan, detektor dilewati untuk tile yang ditolak.

        Ini yang mencerminkan penghematan waktu nyata di edge device.
        """
        tau = self.tau if tau is None else tau
        detections: list[Detection] = []
        records, n_tiles, n_processed = [], 0, 0

        for x0, y0, tile in self._iter_tiles(image):
            n_tiles += 1
            score = self.gate(tile)
            record = TileRecord(x0, y0, tile.shape[1], tile.shape[0], score)

            if score >= tau:
                n_processed += 1
                local = self.detector(letterbox(tile, self.tile_size))
                record.detections = to_global(local, x0, y0)
                detections.extend(record.detections)

            records.append(record)

        return ImageResult(
            detections=nms(detections, self.nms_iou),
            n_tiles=n_tiles,
            n_processed=n_processed,
            records=records,
        )

    def collect(self, image: np.ndarray) -> list[TileRecord]:
        """Jalankan gate dan detektor pada seluruh tile tanpa menyaring.

        Dipakai saat menyapu nilai tau. Deteksi tiap tile direkam sekali, lalu
        ambang bisa diterapkan berkali-kali tanpa mengulang inferensi.
        """
        records = []
        for x0, y0, tile in self._iter_tiles(image):
            local = self.detector(letterbox(tile, self.tile_size))
            records.append(
                TileRecord(
                    x0=x0,
                    y0=y0,
                    width=tile.shape[1],
                    height=tile.shape[0],
                    gate_score=self.gate(tile),
                    detections=to_global(local, x0, y0),
                )
            )
        return records
