from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from .models import IMAGENETTE_TO_IMAGENET, IMAGENETTE_NAMES



def build_imagenette_dataset(root: str, split: str = "val", n_images: int | None = None, 
                             seed: int = 42) -> list[tuple[str, int, str]]:
    """Build a reproducible class-stratified Imagenette sample."""
    split_dir = Path(root) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset split directory does not exist: {split_dir}")
    per_class: dict[str, list[tuple[str, int, str]]] = {}
    for folder_name, imagenet_idx in sorted(IMAGENETTE_TO_IMAGENET.items()):
        folder_path = split_dir / folder_name
        if not folder_path.is_dir():
            raise FileNotFoundError(f"Missing Imagenette class directory: {folder_path}")
        paths = sorted(str(path) for path in folder_path.glob("*.JPEG"))
        if not paths:
            raise FileNotFoundError(f"No JPEG images found in {folder_path}")
        class_name = IMAGENETTE_NAMES[folder_name]
        per_class[folder_name] = [(path, imagenet_idx, class_name) for path in paths]
    if n_images is None:
        return [item for items in per_class.values() for item in items]
    if n_images <= 0:
        raise ValueError("n_images must be positive")
    if n_images > sum(len(items) for items in per_class.values()):
        raise ValueError("n_images exceeds the number of available images")
    rng = np.random.default_rng(seed)
    folders = list(per_class)
    base, remainder = divmod(n_images, len(folders))
    entries = []
    for class_idx, folder_name in enumerate(folders):
        items = per_class[folder_name]
        quota = base + int(class_idx < remainder)
        if quota > len(items):
            raise ValueError(f"Requested {quota} images from {folder_name}, but only {len(items)} are available")
        selected = rng.choice(len(items), size=quota, replace=False)
        entries.extend(items[index] for index in sorted(selected))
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
