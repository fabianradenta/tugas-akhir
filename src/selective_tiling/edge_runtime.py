"""Menjalankan model hasil ekspor di edge device.

Modul ini hanya bergantung pada numpy, OpenCV, ONNX Runtime, dan LiteRT, jadi
Raspberry Pi tidak perlu memasang PyTorch maupun Ultralytics. Keluarannya
mengikuti kontrak yang sama dengan ``gate.load_scorer`` dan
``detector.load_detector``, sehingga ``pipeline.SelectiveTiling`` tidak
membedakan keduanya.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from selective_tiling import config
from selective_tiling.pipeline import Detection

MEAN = np.array(config.IMAGENET_MEAN, dtype=np.float32)
STD = np.array(config.IMAGENET_STD, dtype=np.float32)


def load_gate_litert(weights: Path) -> Callable[[np.ndarray], float]:
    """Muat gate LiteRT menjadi fungsi tile RGB -> P(ada)."""
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(weights))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    size = config.GATE_IMG_SIZE

    def score(tile: np.ndarray) -> float:
        # Memakai cv2.resize, sama seperti skrip yang menghasilkan angka pada
        # laporan. Pelatihan sendiri memakai PIL lewat ImageFolder, sehingga ada
        # selisih interpolasi kecil antara pelatihan dan inferensi di sini.
        array = cv2.resize(tile, (size, size)).astype(np.float32) / 255.0
        array = (array - MEAN) / STD
        interpreter.set_tensor(inp["index"], array[None])
        interpreter.invoke()
        logits = interpreter.get_tensor(out["index"])[0]
        return float(np.exp(logits[0]) / np.sum(np.exp(logits)))

    return score


def load_detector_onnx(
    weights: Path,
    tile_size: int = config.DEFAULT_TILE_SIZE,
    conf: float = 0.01,
) -> Callable[[np.ndarray], list[Detection]]:
    """Muat detektor ONNX menjadi fungsi kanvas -> daftar deteksi.

    Deteksi dikembalikan dalam koordinat piksel kanvas, sama seperti jalur
    Ultralytics, jadi pipeline tinggal menggesernya ke koordinat citra utuh.
    """
    import onnxruntime as ort

    session = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def detect(canvas: np.ndarray) -> list[Detection]:
        array = canvas.astype(np.float32) / 255.0
        array = np.transpose(array, (2, 0, 1))[None]
        raw = session.run(None, {input_name: array})[0][0]
        if raw.shape[0] != 5 and raw.shape[1] == 5:
            raw = raw.T

        boxes, scores = raw[:4, :].T, raw[4, :]
        keep = scores > conf

        detections = []
        for (cx, cy, bw, bh), score in zip(boxes[keep], scores[keep]):
            # Model mengeluarkan koordinat ternormalisasi terhadap kanvas, dan
            # kanvas selalu berukuran penuh walaupun tile aslinya lebih kecil.
            detections.append(
                (
                    float((cx - bw / 2) * tile_size),
                    float((cy - bh / 2) * tile_size),
                    float(bw * tile_size),
                    float(bh * tile_size),
                    float(score),
                )
            )
        return detections

    return detect
