#!/usr/bin/env python3
"""Latih object detector, atau bandingkan varian YOLO nano lebih dulu.

Contoh:
    python scripts/train_detector.py --tile-size 1024
    python scripts/train_detector.py --compare
"""

from __future__ import annotations

import argparse
from pathlib import Path

from selective_tiling import config, detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tile-size",
        type=int,
        default=config.DEFAULT_TILE_SIZE,
        choices=config.TILE_SIZES,
        help="ukuran tile dataset yang dipakai melatih (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        default=config.DETECTOR_CHOICE,
        help="varian YOLO yang dilatih (default: %(default)s)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="latih ketiga varian nano pada citra utuh dan bandingkan AP-small",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="abaikan checkpoint dan mulai pelatihan dari awal",
    )
    args = parser.parse_args()

    artifacts = Path(config.ARTIFACTS_ROOT)

    if args.compare:
        baseline = artifacts / "baseline_yolo"
        detector.compare_variants(
            data_yaml=baseline / "baseline.yaml",
            gt_coco=artifacts / "coco_val.json",
            image_dir=baseline / "images" / "val",
        )
        return

    detector.train(
        data_yaml=artifacts / f"yolo_{args.tile_size}" / f"tiles_{args.tile_size}.yaml",
        tile_size=args.tile_size,
        model_name=args.model,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
