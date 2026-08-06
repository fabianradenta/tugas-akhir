#!/usr/bin/env python3
"""Evaluasi selective tiling pada data validasi dan susun kurva trade-off.

Contoh:
    python scripts/evaluate.py --tile-size 1024 --sweep-tau
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from selective_tiling import config, detector, evaluate, gate
from selective_tiling.pipeline import SelectiveTiling


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tile-size",
        type=int,
        default=config.DEFAULT_TILE_SIZE,
        choices=config.TILE_SIZES,
        help="ukuran tile yang dievaluasi (default: %(default)s)",
    )
    parser.add_argument(
        "--sweep-tau",
        action="store_true",
        help="sapu sederet nilai tau dan cetak kurva trade-off",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=config.DEFAULT_TAU,
        help="titik operasi bila tidak menyapu (default: %(default)s)",
    )
    args = parser.parse_args()

    artifacts = Path(config.ARTIFACTS_ROOT)
    runs = Path(config.RUNS_ROOT)
    gt_coco = artifacts / "coco_val.json"

    scorer = gate.load_scorer(runs / "gate" / f"gate_{args.tile_size}.pt")
    detect = detector.load_detector(
        runs / "detektor" / f"{config.DETECTOR_CHOICE}_{args.tile_size}" / "weights" / "best.pt",
        imgsz=args.tile_size,
    )
    strategy = SelectiveTiling(scorer, detect, tile_size=args.tile_size)

    # Satu kali inferensi pada seluruh tile, lalu tau diterapkan berkali-kali.
    image_dir = config.UAVVASTE_IMAGES
    records_by_image = {}
    ground_truth = json.loads(gt_coco.read_text())
    for index, image_info in enumerate(ground_truth["images"], start=1):
        name = image_info["file_name"]
        image = cv2.cvtColor(cv2.imread(str(Path(image_dir) / name)), cv2.COLOR_BGR2RGB)
        records_by_image[name] = strategy.collect(image)
        print(f"[{index}/{len(ground_truth['images'])}] {name}", flush=True)

    if args.sweep_tau:
        rows = evaluate.sweep_tau(records_by_image, gt_coco)
        out = evaluate.save_rows(rows, runs / f"tradeoff_{args.tile_size}.csv")
        terpilih = evaluate.pick_operating_point(rows)
        print(f"\nTitik operasi terpilih: tau={terpilih['tau']} "
              f"({terpilih['tile_diproses_persen']}% tile, AP-small {terpilih['AP-small']})")
        print(f"Kurva tersimpan: {out}")
    else:
        rows = evaluate.sweep_tau(records_by_image, gt_coco, taus=(args.tau,))
        print(rows[0] if rows else "tidak ada deteksi")


if __name__ == "__main__":
    main()
