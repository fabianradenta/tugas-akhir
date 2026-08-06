"""Ekspor model ke format yang dijalankan di Raspberry Pi.

Konfigurasi akhir tugas akhir menjalankan detektor lewat ONNX Runtime dan gate
lewat LiteRT, keduanya floating-point 32-bit. Jalur kuantisasi INT8 tetap
disediakan di bawah karena merupakan bagian dari percobaan yang dilaporkan,
tetapi hasilnya tidak terpakai. Lihat catatan pada ``export_detector_int8``.
"""

from __future__ import annotations

import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from selective_tiling import config

# Kepala YOLO memprediksi pada tiga tingkat stride.
YOLO_STRIDES = (8, 16, 32)

# Selisih maksimum yang masih dianggap wajar antara model asli dan hasil
# konversi. Perbedaan kecil timbul dari urutan operasi floating-point.
CONVERSION_TOLERANCE = 0.02


def expected_predictions(imgsz: int) -> int:
    """Jumlah kotak yang seharusnya dikeluarkan detektor untuk satu ukuran masukan.

    Dipakai untuk memastikan model hasil ekspor benar-benar memakai ukuran yang
    diminta. Ukuran yang meleset tidak menimbulkan error, hanya koordinat yang
    salah skala, jadi lebih baik ditangkap lebih awal.
    """
    return sum((imgsz // stride) ** 2 for stride in YOLO_STRIDES)


def export_detector_onnx(
    weights: Path,
    tile_size: int = config.DEFAULT_TILE_SIZE,
    out_path: Path | None = None,
    opset: int = 18,
) -> Path:
    """Ekspor detektor ke ONNX, format yang dipakai pada konfigurasi akhir."""
    from ultralytics import YOLO

    weights = Path(weights)
    YOLO(str(weights)).export(format="onnx", imgsz=tile_size, opset=opset)

    produced = weights.with_suffix(".onnx")  # Ultralytics menaruhnya di samping best.pt
    out_path = Path(out_path or Path(config.RUNS_ROOT) / "edge" / f"detector_{tile_size}.onnx")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(produced, out_path)

    print(f"Detektor ONNX: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def verify_detector_onnx(onnx_path: Path, tile_size: int = config.DEFAULT_TILE_SIZE) -> None:
    """Pastikan model ONNX memakai ukuran masukan dan jumlah keluaran yang benar."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    tensor = session.get_inputs()[0]

    shape = list(tensor.shape[-2:])
    if shape != [tile_size, tile_size]:
        raise ValueError(f"Ukuran masukan ONNX {shape}, seharusnya {[tile_size, tile_size]}")

    dummy = np.random.rand(1, 3, tile_size, tile_size).astype(np.float32)
    output = session.run(None, {tensor.name: dummy})[0]

    # Keluaran bisa [1, 5, N] atau [1, N, 5] tergantung versi ekspor.
    n_pred = output.shape[-1] if output.shape[-1] != 5 else output.shape[-2]
    expected = expected_predictions(tile_size)
    if n_pred != expected:
        raise ValueError(f"Jumlah prediksi {n_pred}, seharusnya {expected}")

    print(f"ONNX {tile_size} valid: {n_pred} prediksi, masukan {shape}")


def export_gate_litert(
    weights: Path,
    out_path: Path | None = None,
    opset: int = 13,
) -> Path:
    """Ekspor gate ke LiteRT lewat ONNX dan onnx2tf."""
    import torch

    from selective_tiling.gate import build_model

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()

    out_path = Path(out_path or Path(config.RUNS_ROOT) / "edge" / "gate.tflite")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        onnx_path = tmp / "gate.onnx"
        torch.onnx.export(
            model,
            torch.randn(1, 3, config.GATE_IMG_SIZE, config.GATE_IMG_SIZE),
            str(onnx_path),
            input_names=["input"],
            output_names=["output"],
            opset_version=opset,
        )

        # onnx2tf hanya tersedia sebagai perintah baris, tidak ada API Python.
        # -osd menuliskan varian saved model beserta tflite float32-nya.
        subprocess.run(
            ["onnx2tf", "-i", str(onnx_path), "-o", str(tmp / "tf"), "-osd"],
            check=True,
            capture_output=True,
        )
        shutil.copy(tmp / "tf" / "gate_float32.tflite", out_path)

    print(f"Gate LiteRT: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def verify_gate_litert(
    tflite_path: Path,
    weights: Path,
    tolerance: float = CONVERSION_TOLERANCE,
) -> float:
    """Bandingkan skor gate model asli dengan hasil konversi.

    Konversi yang meleset tidak memunculkan error apa pun, hanya skornya yang
    bergeser, sehingga selisihnya perlu diperiksa secara eksplisit.
    """
    import torch
    from ai_edge_litert.interpreter import Interpreter

    from selective_tiling.gate import build_model

    sample = np.random.rand(config.GATE_IMG_SIZE, config.GATE_IMG_SIZE, 3).astype(np.float32)
    normalised = (sample - np.array(config.IMAGENET_MEAN, dtype=np.float32)) / np.array(
        config.IMAGENET_STD, dtype=np.float32
    )

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(normalised.transpose(2, 0, 1)[None]).float()
        torch_score = float(torch.softmax(model(tensor), 1)[0, 0])

    interpreter = Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    interpreter.set_tensor(inp["index"], normalised[None])
    interpreter.invoke()
    logits = interpreter.get_tensor(out["index"])[0]
    litert_score = float(np.exp(logits[0]) / np.sum(np.exp(logits)))

    diff = abs(torch_score - litert_score)
    print(f"P(ada) PyTorch {torch_score:.4f} | LiteRT {litert_score:.4f} | selisih {diff:.4f}")
    if diff > tolerance:
        raise ValueError(f"Selisih {diff:.4f} melebihi toleransi {tolerance}")

    return diff


def build_calibration_set(
    tile_dir: Path,
    out_dir: Path | None = None,
    n_tiles: int = 300,
    seed: int = config.SEED,
) -> Path:
    """Ambil sejumlah tile latih sebagai data kalibrasi kuantisasi."""
    out_dir = Path(out_dir or Path(config.ARTIFACTS_ROOT) / "calib")
    images = out_dir / "images"
    shutil.rmtree(out_dir, ignore_errors=True)
    images.mkdir(parents=True)

    candidates = [p for p in Path(tile_dir).iterdir() if p.suffix in {".jpg", ".png"}]
    random.Random(seed).shuffle(candidates)
    for path in candidates[:n_tiles]:
        shutil.copy(path, images)

    names = "\n".join(f"  {i}: {n}" for i, n in config.DETECTOR_CLASS_NAMES.items())
    yaml_path = out_dir / "calib.yaml"
    yaml_path.write_text(
        f"path: {out_dir.resolve()}\ntrain: images\nval: images\nnames:\n{names}\n"
    )

    print(f"Tile kalibrasi: {len(list(images.iterdir()))}")
    return yaml_path


def export_detector_int8(
    weights: Path,
    calib_yaml: Path,
    tile_size: int = config.DEFAULT_TILE_SIZE,
) -> Path:
    """Ekspor detektor terkuantisasi INT8.

    Jalur ini tidak dipakai pada konfigurasi akhir. Kuantisasi bobot menekan
    skor confidence detektor sampai tidak pernah melewati sekitar 0,502, bahkan
    pada objek besar yang tampak jelas, sehingga hasilnya tidak dapat dipakai
    untuk evaluasi. Fungsi ini tetap disediakan agar percobaan yang dilaporkan
    pada Bab IV dapat diulang. Rinciannya ada di bagian keterbatasan Bab V.
    """
    from ultralytics import YOLO

    print("Peringatan: keluaran INT8 diketahui menekan confidence, lihat docstring.")
    YOLO(str(weights)).export(
        format="tflite", int8=True, imgsz=tile_size, data=str(calib_yaml)
    )

    produced = next(Path(weights).parent.rglob("*full_integer_quant.tflite"))
    print(f"Detektor INT8: {produced} ({produced.stat().st_size / 1e6:.1f} MB)")
    return produced
