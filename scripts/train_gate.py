#!/usr/bin/env python3
"""Latih gate classifier untuk satu ukuran tile.

Contoh:
    python scripts/train_gate.py --tile-size 1024
"""

from __future__ import annotations

import argparse
from pathlib import Path

from selective_tiling import config, gate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tile-size",
        type=int,
        default=config.DEFAULT_TILE_SIZE,
        choices=config.TILE_SIZES,
        help="ukuran tile data gate yang dipakai (default: %(default)s)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.GATE_EPOCHS,
        help="jumlah epoch (default: %(default)s)",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="lewati laporan metrik per kelas setelah pelatihan",
    )
    args = parser.parse_args()

    gate_dir = Path(config.ARTIFACTS_ROOT) / f"gate_{args.tile_size}"
    model, _ = gate.train(gate_dir, tile_size=args.tile_size, epochs=args.epochs)

    if not args.skip_eval:
        _, val_loader = gate.make_loaders(gate_dir)
        gate.evaluate(model, val_loader)


if __name__ == "__main__":
    main()
