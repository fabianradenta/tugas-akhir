#!/usr/bin/env python3
"""Ekspor detektor dan gate ke format edge device, lalu verifikasi hasilnya.

Contoh:
    python scripts/export_edge.py --tile-size 1024
    python scripts/export_edge.py --tile-size 1024 --int8
"""

from __future__ import annotations

import argparse
from pathlib import Path

from selective_tiling import config, export_edge


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tile-size",
        type=int,
        default=config.DEFAULT_TILE_SIZE,
        choices=config.TILE_SIZES,
        help="ukuran tile model yang diekspor (default: %(default)s)",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="ikut mengekspor detektor terkuantisasi INT8, yang diketahui gagal",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="lewati pemeriksaan hasil konversi",
    )
    args = parser.parse_args()

    runs = Path(config.RUNS_ROOT)
    detector_pt = (
        runs / "detektor" / f"{config.DETECTOR_CHOICE}_{args.tile_size}" / "weights" / "best.pt"
    )
    gate_pt = runs / "gate" / f"gate_{args.tile_size}.pt"

    onnx_path = export_edge.export_detector_onnx(detector_pt, args.tile_size)
    tflite_path = export_edge.export_gate_litert(gate_pt)

    if not args.skip_verify:
        export_edge.verify_detector_onnx(onnx_path, args.tile_size)
        export_edge.verify_gate_litert(tflite_path, gate_pt)

    if args.int8:
        tile_dir = Path(config.ARTIFACTS_ROOT) / f"yolo_{args.tile_size}" / "images" / "train"
        calib_yaml = export_edge.build_calibration_set(tile_dir)
        export_edge.export_detector_int8(detector_pt, calib_yaml, args.tile_size)


if __name__ == "__main__":
    main()
