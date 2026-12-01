from __future__ import annotations
import os
import glob
import csv
from pathlib import Path
from .models import IMAGENETTE_TO_IMAGENET, IMAGENETTE_NAMES


def build_imagenette_dataset(
    root: str,
    split: str = "val",
    n_images: int | None = None,
) -> list[tuple[str, int, str]]:
    """Return list of (image_path, imagenet_class_idx, class_name)."""
    entries = []
    split_dir = os.path.join(root, split)
    for folder_name, imagenet_idx in IMAGENETTE_TO_IMAGENET.items():
        folder_path = os.path.join(split_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
        class_name = IMAGENETTE_NAMES[folder_name]
        jpgs = sorted(glob.glob(os.path.join(folder_path, "*.JPEG")))
        for path in jpgs:
            entries.append((path, imagenet_idx, class_name))
    if n_images is not None:
        entries = entries[:n_images]
    return entries


def save_manifest(entries: list[tuple[str, int, str]], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "path", "class_name", "imagenet_idx"])
        for i, (img_path, imagenet_idx, class_name) in enumerate(entries):
            writer.writerow([i, img_path, class_name, imagenet_idx])


def load_manifest(path: str) -> list[tuple[str, int, str]]:
    entries = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append((row["path"], int(row["imagenet_idx"]), row["class_name"]))
    return entries
