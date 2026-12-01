from __future__ import annotations
import os
import csv
import subprocess
from pathlib import Path
from datetime import datetime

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
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    file_exists = Path(path).exists()
    with open(path, "a", newline="") as f:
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
