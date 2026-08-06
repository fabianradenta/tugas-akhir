"""Persiapan data, dari anotasi UAVVaste mentah sampai siap dilatih.

Empat tahap: membagi COCO jadi latih dan validasi, memotong citra jadi tile
dengan SAHI, mengubah anotasi tile ke format YOLO, lalu menyusun folder
ada/kosong untuk melatih gate classifier.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from selective_tiling import config


def _load_coco(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def _subset(coco: dict, keep_ids: set[int]) -> dict:
    return {
        "images": [im for im in coco["images"] if im["id"] in keep_ids],
        "annotations": [a for a in coco["annotations"] if a["image_id"] in keep_ids],
        "categories": coco["categories"],
    }


def split_coco(
    annotations: Path | None = None,
    out_dir: Path | None = None,
    seed: int = config.SEED,
    val_ratio: float = config.VAL_RATIO,
) -> tuple[Path, Path]:
    """Bagi anotasi COCO jadi dua berkas, latih dan validasi.

    Kembalikan path (coco_train.json, coco_val.json).
    """
    annotations = Path(annotations or config.UAVVASTE_ANNOTATIONS)
    out_dir = Path(out_dir or config.ARTIFACTS_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    coco = _load_coco(annotations)
    ids = [im["id"] for im in coco["images"]]

    # random.Random(seed) menghasilkan urutan acak yang sama persis dengan
    # random.seed(seed) di notebook, jadi pembagiannya tetap bisa direproduksi.
    random.Random(seed).shuffle(ids)

    n_val = int(len(ids) * val_ratio)
    val_ids, train_ids = set(ids[:n_val]), set(ids[n_val:])

    train_path = out_dir / "coco_train.json"
    val_path = out_dir / "coco_val.json"
    train_path.write_text(json.dumps(_subset(coco, train_ids)))
    val_path.write_text(json.dumps(_subset(coco, val_ids)))

    print(f"Split: {len(train_ids)} latih, {len(val_ids)} validasi")
    return train_path, val_path


def slice_split(
    coco_path: Path,
    image_dir: Path,
    out_dir: Path,
    name: str,
    tile_size: int,
) -> Path:
    """Potong satu split jadi tile dengan SAHI.

    Kembalikan path berkas COCO hasil pemotongan.
    """
    # sahi menarik torch saat diimpor, jadi ditahan di sini supaya modul ini
    # tetap bisa dipakai untuk fungsi lain tanpa menunggu impor berat itu.
    from sahi.slicing import slice_coco

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    slice_coco(
        coco_annotation_file_path=str(coco_path),
        image_dir=str(image_dir),
        output_coco_annotation_file_name=name,
        output_dir=str(out_dir),
        slice_height=tile_size,
        slice_width=tile_size,
        overlap_height_ratio=config.OVERLAP,
        overlap_width_ratio=config.OVERLAP,
        min_area_ratio=config.MIN_AREA_RATIO,
        verbose=False,
    )
    return out_dir / f"{name}_coco.json"


def coco_to_yolo(
    coco_path: Path,
    image_dir: Path,
    out_images: Path,
    out_labels: Path,
) -> tuple[int, int]:
    """Salin citra dan tulis label YOLO satu berkas per citra.

    Dipakai untuk citra utuh maupun tile, karena bentuk anotasinya sama.
    Kembalikan (jumlah citra, jumlah citra tanpa objek).
    """
    out_images, out_labels = Path(out_images), Path(out_labels)
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    coco = _load_coco(coco_path)
    anns_by_image: dict[int, list] = {}
    for a in coco["annotations"]:
        anns_by_image.setdefault(a["image_id"], []).append(a)

    n_image = n_empty = 0
    for im in coco["images"]:
        src = Path(image_dir) / im["file_name"]
        if not src.exists():
            continue  # UAVVaste diunduh per berkas, sebagian bisa gagal
        shutil.copy(src, out_images / im["file_name"])

        w, h = im["width"], im["height"]
        lines = []
        for a in anns_by_image.get(im["id"], []):
            x, y, bw, bh = a["bbox"]  # COCO menyimpan sudut kiri atas
            lines.append(
                f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} "
                f"{bw / w:.6f} {bh / h:.6f}"
            )

        # Tile kosong tetap ditulis sebagai berkas kosong. YOLO memakainya
        # sebagai contoh negatif, jadi jangan dilewati.
        (out_labels / f"{Path(im['file_name']).stem}.txt").write_text("\n".join(lines))

        n_image += 1
        n_empty += not lines

    return n_image, n_empty


def build_gate_data(
    sliced_coco: Path,
    tile_dir: Path,
    out_dir: Path,
) -> tuple[int, int]:
    """Susun tile ke folder ada/ dan kosong/ untuk melatih gate classifier.

    Kembalikan (jumlah tile berisi, jumlah tile kosong).
    """
    out_dir = Path(out_dir)
    for cls in config.GATE_CLASS_TO_IDX:
        (out_dir / cls).mkdir(parents=True, exist_ok=True)

    coco = _load_coco(sliced_coco)
    with_object = {a["image_id"] for a in coco["annotations"]}

    n_ada = n_kosong = 0
    for im in coco["images"]:
        src = Path(tile_dir) / im["file_name"]
        if not src.exists():
            continue
        ada = im["id"] in with_object
        shutil.copy(src, out_dir / ("ada" if ada else "kosong") / im["file_name"])
        n_ada += ada
        n_kosong += not ada

    return n_ada, n_kosong


def write_yolo_yaml(dataset_dir: Path, filename: str = "dataset.yaml") -> Path:
    """Tulis berkas yaml yang dibaca Ultralytics saat pelatihan."""
    dataset_dir = Path(dataset_dir)
    names = "\n".join(f"  {i}: {n}" for i, n in config.DETECTOR_CLASS_NAMES.items())
    path = dataset_dir / filename
    path.write_text(
        f"path: {dataset_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n{names}\n"
    )
    return path


def prepare_baseline(image_dir: Path | None = None) -> Path:
    """Bangun dataset citra utuh untuk membandingkan varian YOLO.

    Tidak dipotong jadi tile, karena perbandingan varian dijalankan pada citra
    ter-resize seperti pada Subbab IV.2 laporan.
    """
    image_dir = Path(image_dir or config.UAVVASTE_IMAGES)
    train_coco, val_coco = split_coco()
    out = Path(config.ARTIFACTS_ROOT) / "baseline_yolo"

    for split, coco_path in (("train", train_coco), ("val", val_coco)):
        n, empty = coco_to_yolo(
            coco_path, image_dir, out / "images" / split, out / "labels" / split
        )
        print(f"  {split}: {n} citra ({empty} tanpa objek)")

    yaml_path = write_yolo_yaml(out, "baseline.yaml")
    print(f"Dataset baseline siap: {yaml_path}")
    return yaml_path


def prepare(
    tile_size: int = config.DEFAULT_TILE_SIZE,
    image_dir: Path | None = None,
    keep_sliced: bool = False,
) -> Path:
    """Jalankan seluruh persiapan data untuk satu ukuran tile.

    Kembalikan path yaml dataset YOLO hasil pemotongan.
    """
    image_dir = Path(image_dir or config.UAVVASTE_IMAGES)
    artifacts = Path(config.ARTIFACTS_ROOT)

    sliced_dir = artifacts / f"sliced_{tile_size}"
    yolo_dir = artifacts / f"yolo_{tile_size}"
    gate_dir = artifacts / f"gate_{tile_size}"
    for d in (sliced_dir, yolo_dir, gate_dir):
        shutil.rmtree(d, ignore_errors=True)

    print(f"### Ukuran tile {tile_size}x{tile_size} ###")
    train_coco, val_coco = split_coco()

    for split, coco_path in (("train", train_coco), ("val", val_coco)):
        print(f">>> Memotong {split} ...")
        sliced_coco = slice_split(
            coco_path, image_dir, sliced_dir / split, f"{split}_sliced", tile_size
        )
        tile_dir = sliced_dir / split

        n, empty = coco_to_yolo(
            sliced_coco, tile_dir, yolo_dir / "images" / split, yolo_dir / "labels" / split
        )
        ada, kosong = build_gate_data(sliced_coco, tile_dir, gate_dir / split)
        print(f"  {split}: {n} tile ({empty} kosong) | gate: {ada} ada, {kosong} kosong")

    yaml_path = write_yolo_yaml(yolo_dir, f"tiles_{tile_size}.yaml")

    if not keep_sliced:
        shutil.rmtree(sliced_dir, ignore_errors=True)

    print(f"Selesai. Dataset detektor: {yaml_path}")
    print(f"         Data gate      : {gate_dir}")
    return yaml_path
