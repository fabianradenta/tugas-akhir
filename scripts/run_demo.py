#!/usr/bin/env python3
"""Tunjukkan cara kerja selective tiling pada satu citra.

Menghasilkan gambar dua panel, kiri berisi skor gate per tile beserta keputusan
penyaringan, kanan berisi deteksi akhir setelah NMS. Bentuknya mengikuti
Gambar IV.3 pada laporan.

Contoh:
    python scripts/run_demo.py --image foto.jpg --tau 0.4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib import patches

from selective_tiling import config, detector, gate
from selective_tiling.pipeline import SelectiveTiling

DITERUSKAN = "#2E7D32"
DIBUANG = "#C62828"


def _draw_tiles(axis, image, result, tau: float) -> None:
    axis.imshow(image)
    for record in result.records:
        lolos = record.gate_score >= tau
        warna = DITERUSKAN if lolos else DIBUANG
        axis.add_patch(
            patches.Rectangle(
                (record.x0, record.y0),
                record.width,
                record.height,
                fill=False,
                edgecolor=warna,
                linewidth=1.6,
                linestyle="-" if lolos else "--",
            )
        )
        axis.text(
            record.x0 + 12,
            record.y0 + 46,
            f"{record.gate_score:.2f}",
            color="white",
            fontsize=8,
            bbox={"facecolor": warna, "edgecolor": "none", "pad": 1.5},
        )
    axis.set_title(
        f"(a) Skor gate per tile, tau = {tau}\n"
        f"{result.n_processed} dari {result.n_tiles} tile diteruskan "
        f"({result.processed_ratio:.0%})"
    )
    axis.axis("off")


def _draw_detections(axis, image, result, conf_min: float) -> None:
    axis.imshow(image)
    ditampilkan = 0
    for x, y, w, h, score in result.detections:
        if score < conf_min:
            continue
        ditampilkan += 1
        axis.add_patch(
            patches.Rectangle((x, y), w, h, fill=False, edgecolor="#1565C0", linewidth=1.8)
        )
        axis.text(
            x,
            y - 6,
            f"{score:.2f}",
            color="white",
            fontsize=8,
            bbox={"facecolor": "#1565C0", "edgecolor": "none", "pad": 1.5},
        )
    axis.set_title(f"(b) Deteksi akhir setelah NMS\n{ditampilkan} objek terdeteksi")
    axis.axis("off")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", required=True, type=Path, help="citra yang didemokan")
    parser.add_argument(
        "--tile-size",
        type=int,
        default=config.DEFAULT_TILE_SIZE,
        choices=config.TILE_SIZES,
        help="ukuran tile (default: %(default)s)",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=config.DEFAULT_TAU,
        help="ambang gate (default: %(default)s)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="ambang confidence deteksi yang digambar (default: %(default)s)",
    )
    parser.add_argument("--out", type=Path, default=Path("demo.png"), help="berkas keluaran")
    args = parser.parse_args()

    runs = Path(config.RUNS_ROOT)
    scorer = gate.load_scorer(runs / "gate" / f"gate_{args.tile_size}.pt")
    detect = detector.load_detector(
        runs / "detektor" / f"{config.DETECTOR_CHOICE}_{args.tile_size}" / "weights" / "best.pt",
        imgsz=args.tile_size,
    )

    image = cv2.cvtColor(cv2.imread(str(args.image)), cv2.COLOR_BGR2RGB)
    strategy = SelectiveTiling(scorer, detect, tile_size=args.tile_size, tau=args.tau)
    result = strategy.run(image)

    figure, axes = plt.subplots(1, 2, figsize=(18, 6))
    _draw_tiles(axes[0], image, result, args.tau)
    _draw_detections(axes[1], image, result, args.conf)
    figure.tight_layout()
    figure.savefig(args.out, dpi=150, bbox_inches="tight")

    print(f"Tile diproses : {result.n_processed}/{result.n_tiles} ({result.processed_ratio:.1%})")
    print(f"Deteksi akhir : {len(result.detections)}")
    print(f"Gambar demo   : {args.out}")


if __name__ == "__main__":
    main()
