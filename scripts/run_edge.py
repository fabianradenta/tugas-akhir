#!/usr/bin/env python3
"""Jalankan selective tiling di edge device dan catat waktunya.

Tiap citra diproses dua kali, sekali tanpa penyaringan dan sekali dengan gate,
supaya penghematan waktunya terukur pada perangkat yang sama. Hasil per citra
ditulis bertahap agar proses yang terputus tidak kehilangan semuanya.

Contoh:
    python scripts/run_edge.py --images val_all --tau 0.4
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2

from selective_tiling import config, edge_runtime
from selective_tiling.pipeline import SelectiveTiling

KOLOM = ["citra", "n_tile", "n_diproses", "t_penuh", "t_selektif", "hemat_persen"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", required=True, type=Path, help="direktori citra uji")
    parser.add_argument(
        "--detector", type=Path, default=Path("detector.onnx"), help="bobot detektor ONNX"
    )
    parser.add_argument(
        "--gate", type=Path, default=Path("gate.tflite"), help="bobot gate LiteRT"
    )
    parser.add_argument(
        "--tile-size", type=int, default=config.DEFAULT_TILE_SIZE, choices=config.TILE_SIZES
    )
    parser.add_argument("--tau", type=float, default=config.DEFAULT_TAU)
    parser.add_argument("--out", type=Path, default=Path("hasil_edge"))
    args = parser.parse_args()

    strategi = SelectiveTiling(
        gate=edge_runtime.load_gate_litert(args.gate),
        detector=edge_runtime.load_detector_onnx(args.detector, args.tile_size),
        tile_size=args.tile_size,
        tau=args.tau,
    )

    berkas = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"Memproses {len(berkas)} citra, tau {args.tau}, tile {args.tile_size}")

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = args.out / "waktu.csv", args.out / "deteksi.json"
    baris, deteksi = [], {}

    for indeks, path in enumerate(berkas, start=1):
        citra = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

        # tau 0 memproses seluruh tile, tetapi gate tetap dijalankan supaya
        # kedua angka waktu sama-sama memuat overhead penyaringan.
        mulai = time.time()
        penuh = strategi.run(citra, tau=0.0)
        t_penuh = time.time() - mulai

        mulai = time.time()
        selektif = strategi.run(citra)
        t_selektif = time.time() - mulai

        baris.append(
            {
                "citra": path.name,
                "n_tile": selektif.n_tiles,
                "n_diproses": selektif.n_processed,
                "t_penuh": round(t_penuh, 2),
                "t_selektif": round(t_selektif, 2),
                "hemat_persen": round(100 * (1 - t_selektif / t_penuh), 1) if t_penuh else 0.0,
            }
        )
        deteksi[path.name] = {
            "penuh": penuh.detections,
            "selektif": selektif.detections,
        }

        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=KOLOM)
            writer.writeheader()
            writer.writerows(baris)
        json_path.write_text(json.dumps(deteksi))

        print(
            f"[{indeks}/{len(berkas)}] {path.name} | penuh {t_penuh:.1f}s | "
            f"selektif {t_selektif:.1f}s ({selektif.n_processed}/{selektif.n_tiles} tile)",
            flush=True,
        )

    if baris:
        rata_penuh = sum(b["t_penuh"] for b in baris) / len(baris)
        rata_selektif = sum(b["t_selektif"] for b in baris) / len(baris)
        print(f"\nRata-rata tiling penuh   : {rata_penuh:.1f} detik per citra")
        print(f"Rata-rata selective tiling: {rata_selektif:.1f} detik per citra")
        print(f"Penghematan               : {100 * (1 - rata_selektif / rata_penuh):.1f}%")
    print(f"Hasil: {csv_path} dan {json_path}")


if __name__ == "__main__":
    main()
