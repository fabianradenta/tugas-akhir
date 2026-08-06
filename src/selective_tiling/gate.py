"""Pelatihan dan evaluasi gate classifier berbasis MobileNetV2.

Gate bertugas memisahkan tile berisi objek dari tile kosong, jauh lebih murah
daripada menjalankan detektor pada seluruh tile.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms

from selective_tiling import config


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _build_transforms(train: bool) -> transforms.Compose:
    steps = [transforms.Resize((config.GATE_IMG_SIZE, config.GATE_IMG_SIZE))]
    if train:
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ]
    return transforms.Compose(steps)


def make_loaders(gate_dir: Path) -> tuple[DataLoader, DataLoader]:
    """Siapkan loader latih dan validasi dari folder ada/ dan kosong/."""
    gate_dir = Path(gate_dir)
    train_ds = datasets.ImageFolder(gate_dir / "train", _build_transforms(True))
    val_ds = datasets.ImageFolder(gate_dir / "val", _build_transforms(False))

    # ImageFolder memberi indeks menurut urutan abjad nama folder. Skor gate
    # dibaca dari softmax[..., 0], jadi kalau urutannya tertukar seluruh
    # keputusan penyaringan ikut terbalik tanpa error apa pun.
    if train_ds.class_to_idx != config.GATE_CLASS_TO_IDX:
        raise ValueError(
            f"Urutan kelas {train_ds.class_to_idx}, seharusnya {config.GATE_CLASS_TO_IDX}"
        )

    # Tile kosong jauh lebih banyak daripada tile berisi. Tanpa pembobotan,
    # model cenderung menebak kosong terus dan gate jadi tidak berguna.
    targets = [label for _, label in train_ds.samples]
    weight_per_class = 1.0 / np.bincount(targets)
    sampler = WeightedRandomSampler(
        [weight_per_class[t] for t in targets], len(targets), replacement=True
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.GATE_BATCH,
        sampler=sampler,
        num_workers=config.GATE_NUM_WORKERS,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.GATE_BATCH,
        shuffle=False,
        num_workers=config.GATE_NUM_WORKERS,
    )
    return train_loader, val_loader


def build_model(pretrained: bool = True) -> nn.Module:
    weights = "IMAGENET1K_V1" if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, len(config.GATE_CLASS_TO_IDX))
    return model


def load_scorer(weights: Path, device: str | None = None) -> Callable[[np.ndarray], float]:
    """Muat gate terlatih menjadi fungsi tile RGB -> P(ada).

    Bentuk inilah yang disuntikkan ke pipeline.
    """
    device = device or get_device()
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location=device))
    model = model.to(device).eval()
    transform = _build_transforms(train=False)
    index_ada = config.GATE_CLASS_TO_IDX["ada"]

    def score(tile: np.ndarray) -> float:
        # Lewat PIL seperti saat pelatihan, karena ImageFolder juga memakai PIL.
        # Interpolasi cv2 sedikit berbeda dan menggeser skor gate.
        tensor = transform(Image.fromarray(tile)).unsqueeze(0).to(device)
        with torch.no_grad():
            return float(torch.softmax(model(tensor), 1)[0, index_ada])

    return score


def _run_validation(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str
) -> tuple[float, float]:
    model.eval()
    total_loss = correct = seen = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            seen += images.size(0)
    return total_loss / seen, correct / seen


def train(
    gate_dir: Path,
    tile_size: int = config.DEFAULT_TILE_SIZE,
    epochs: int = config.GATE_EPOCHS,
    out_dir: Path | None = None,
) -> tuple[nn.Module, list[dict]]:
    """Latih gate classifier dan catat riwayat tiap epoch.

    Kembalikan (model, riwayat). Riwayat dipakai untuk kurva pelatihan di Bab IV.
    """
    set_seed()
    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader = make_loaders(gate_dir)
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.GATE_LR)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = seen = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            seen += images.size(0)

        train_loss = total_loss / seen
        val_loss, val_acc = _run_validation(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        print(
            f"Epoch {epoch}/{epochs} - train_loss {train_loss:.4f} "
            f"- val_loss {val_loss:.4f} - val_acc {val_acc:.4f}"
        )

    out_dir = Path(out_dir or Path(config.RUNS_ROOT) / "gate")
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / f"gate_{tile_size}.pt"
    torch.save(model.state_dict(), weights_path)
    save_history(history, out_dir / f"gate_{tile_size}_history.csv")
    print(f"Bobot gate: {weights_path}")

    return model, history


def save_history(history: list[dict], path: Path) -> Path:
    path = Path(path)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    return path


def evaluate(model: nn.Module, loader: DataLoader) -> dict:
    """Hitung metrik per kelas dan confusion matrix pada data validasi.

    Prediksi diambil dengan argmax, setara threshold 0,5. Penyaringan
    sebenarnya memakai threshold tau yang disapu di modul evaluate.
    """
    from sklearn.metrics import classification_report, confusion_matrix

    device = get_device()
    model = model.to(device).eval()

    predictions, truths = [], []
    with torch.no_grad():
        for images, labels in loader:
            predictions.extend(model(images.to(device)).argmax(1).cpu().numpy())
            truths.extend(labels.numpy())

    class_names = list(config.GATE_CLASS_TO_IDX)
    report = classification_report(
        truths, predictions, target_names=class_names, digits=3, output_dict=True
    )
    matrix = confusion_matrix(truths, predictions)

    print(classification_report(truths, predictions, target_names=class_names, digits=3))
    print("Confusion matrix (baris aktual, kolom prediksi):", class_names)
    print(matrix)

    return {"report": report, "confusion_matrix": matrix.tolist()}
