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
    """Return list of (image_path, imagenet_class_idx, class_name).

    When n_images is set, uses stratified sampling: takes n_images // 10
    images from each of the 10 classes (rounded down), then fills any
    remainder from the first classes alphabetically.
    """
    per_class: dict[str, list[tuple[str, int, str]]] = {}
    split_dir = os.path.join(root, split)
    for folder_name, imagenet_idx in IMAGENETTE_TO_IMAGENET.items():
        folder_path = os.path.join(split_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
        class_name = IMAGENETTE_NAMES[folder_name]
        jpgs = sorted(glob.glob(os.path.join(folder_path, "*.JPEG")))
        per_class[folder_name] = [(p, imagenet_idx, class_name) for p in jpgs]

    if n_images is None:
        entries = [item for cls in per_class.values() for item in cls]
        return entries
 
    n_classes = len(per_class)
    base = n_images // n_classes
    remainder = n_images % n_classes

    entries = []
    for i, (folder_name, items) in enumerate(per_class.items()):
        quota = base + (1 if i < remainder else 0)
        entries.extend(items[:quota])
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
