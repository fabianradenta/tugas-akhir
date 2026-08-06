#!/usr/bin/env python3
"""Siapkan dataset dari anotasi UAVVaste mentah.

Contoh:
    python scripts/prepare_data.py --tile-size 1024
    python scripts/prepare_data.py --baseline
"""

from __future__ import annotations

import argparse

from selective_tiling import config, data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tile-size",
        type=int,
        default=config.DEFAULT_TILE_SIZE,
        choices=config.TILE_SIZES,
        help="ukuran tile dalam piksel (default: %(default)s)",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="bangun dataset citra utuh untuk perbandingan varian YOLO, tanpa tiling",
    )
    parser.add_argument(
        "--keep-sliced",
        action="store_true",
        help="simpan folder hasil pemotongan mentah (boros ruang, berguna saat menelusuri masalah)",
    )
    args = parser.parse_args()

    if args.baseline:
        data.prepare_baseline()
    else:
        data.prepare(tile_size=args.tile_size, keep_sliced=args.keep_sliced)


if __name__ == "__main__":
    main()
