from __future__ import annotations
import os
import csv
import subprocess
from pathlib import Path
from datetime import datetime
import tempfile
import numpy as np
from PIL import Image


def make_run_dir(results_root: str, experiment_name: str) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(results_root, f"{timestamp}_{experiment_name}")
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    return run_dir


def save_environment(run_dir: str) -> None:
    env_path = os.path.join(run_dir, "environment.txt")
    try:
        result = subprocess.run(["pip", "freeze"], capture_output=True, text=True)
        with open(env_path, "w") as f:
            f.write(result.stdout)
    except Exception:
        pass


def save_results_csv(rows: list[dict], path: str) -> None:
    if not rows:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_image(image: np.ndarray, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.astype(np.uint8)).save(path)


def save_saliency_map(saliency: np.ndarray, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    vis = (saliency * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(vis).save(path)


def append_results_csv(rows: list[dict], path: str) -> None:
    if not rows:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    if any(set(row) != set(fieldnames) for row in rows):
        raise ValueError("Inconsistent columns in input rows")

    file_exists = target.exists()
    if file_exists:
        with open(target, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_fields = reader.fieldnames or []
            if set(existing_fields) != set(fieldnames):
                raise ValueError(f"CSV schema mismatch in {path}")
            fieldnames = existing_fields

    with open(target, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def load_completed_paths(run_dir: str) -> set:
    checkpoint = Path(run_dir) / "completed_images.csv"
    if not checkpoint.exists():
        return set()
    with open(checkpoint, newline="") as f:
        reader = csv.DictReader(f)
        return {row["img_path"] for row in reader}


def update_checkpoint(run_dir: str, new_paths: list) -> None:
    if not new_paths:
        return
    checkpoint = Path(run_dir) / "completed_images.csv"
    file_exists = checkpoint.exists()
    with open(checkpoint, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["img_path"])
        if not file_exists:
            writer.writeheader()
        for p in new_paths:
            writer.writerow({"img_path": p})


def upsert_results_csv(rows: list[dict], path: str, key_fields: list[str]) -> None:
    if not rows:
        return
    if not key_fields:
        raise ValueError("key_fields cannot be empty")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    if any(set(row) != set(fieldnames) for row in rows):
        raise ValueError("Inconsistent columns in input rows")
    if any(key not in fieldnames for key in key_fields):
        raise ValueError("Missing key fields in input rows")

    existing = []
    if target.exists():
        with open(target, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if set(reader.fieldnames or []) != set(fieldnames):
                raise ValueError("CSV schema mismatch")
            existing = list(reader)

    def row_key(row):
        return tuple(str(row[key]) for key in key_fields)

    merged = {}
    for row in existing:
        merged[row_key(row)] = row
    for row in rows:
        merged[row_key(row)] = row

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=target.parent, suffix=".tmp", delete=False) as f:
            temp_path = f.name
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(merged.values())
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, target)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def load_completed_from_results(path: str, expected_values: list[str], group_field: str = "img_path", value_field: str = "fill_strategy") -> set[str]:
    if not Path(path).exists():
        return set()
    expected = set(expected_values)
    if not expected:
        return set()
    groups = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {group_field, value_field}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required columns in {path}: {required}")
        for row in reader:
            key = row[group_field]
            groups.setdefault(key, set()).add(row[value_field])
    return {key for key, values in groups.items() if values == expected}