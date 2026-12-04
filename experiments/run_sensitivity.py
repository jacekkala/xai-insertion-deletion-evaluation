"""
Sensitivity analysis: effect of kernel sizes, n_steps, lambda, and seed.

Usage:
    python experiments/run_sensitivity.py --config configs/sensitivity.yaml
    XAI_DATA_ROOT=/drive/datasets/imagenette2-160 XAI_OUTPUT_ROOT=/drive/results python experiments/run_sensitivity.py
"""
import argparse
import csv
import os
import sys
from pathlib import Path
from itertools import product

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from tqdm import tqdm

from src.xai_eval.utils.config import load_config, save_config
from src.xai_eval.utils.seeds import set_all_seeds
from src.xai_eval.utils.io import make_run_dir, append_results_csv
from src.xai_eval.utils.logging import setup_logger
from src.xai_eval.models import load_model, get_preprocess, get_confidence, get_confidence_batch
from src.xai_eval.preprocessing import load_image
from src.xai_eval.datasets import build_imagenette_dataset
from src.xai_eval.xai import gradcam
from src.xai_eval.perturbation import masks as mask_utils
from src.xai_eval.perturbation import morph_lama
from src.xai_eval.evaluation.metrics import compute_all_metrics

CHECKPOINT_EVERY = 50


def load_completed_combos(run_dir: str) -> set:
    checkpoint = Path(run_dir) / "completed_combos.csv"
    if not checkpoint.exists():
        return set()
    with open(checkpoint, newline="") as f:
        reader = csv.DictReader(f)
        return {row["key"] for row in reader}


def update_combo_checkpoint(run_dir: str, keys: list) -> None:
    if not keys:
        return
    checkpoint = Path(run_dir) / "completed_combos.csv"
    file_exists = checkpoint.exists()
    with open(checkpoint, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["key"])
        if not file_exists:
            writer.writeheader()
        for k in keys:
            writer.writerow({"key": k})


def run(cfg: dict, data_root: str, output_root: str = "results", resume_dir: str = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_all_seeds(cfg["experiment"]["seed"])

    if resume_dir:
        run_dir = resume_dir
        Path(run_dir).mkdir(parents=True, exist_ok=True)
    else:
        run_dir = make_run_dir(os.path.join(output_root, "sensitivity"), cfg["experiment"]["name"])

    logger = setup_logger("sensitivity", os.path.join(run_dir, "run.log"))
    save_config(cfg, os.path.join(run_dir, "config.yaml"))

    completed = load_completed_combos(run_dir)
    if completed:
        logger.info(f"Resuming: {len(completed)} combos already completed")

    model, target_layers = load_model(cfg["model"]["architecture"], device)
    preprocess = get_preprocess()

    lama_required = any(
        s in {"raw_lama", "morph_lama"}
        for s in cfg["perturbation"]["strategies"]
    )

    lama_model = None

    if lama_required:
        try:
            from simple_lama_inpainting import SimpleLama
            lama_model = SimpleLama(device=device)
            logger.info("LaMa loaded successfully")
        except Exception as e:
            raise RuntimeError(
                "LaMa is required by the configured perturbation strategies "
                "but failed to initialize. Experiment aborted."
            ) from e

    dataset = build_imagenette_dataset(data_root, cfg["dataset"]["split"], cfg["dataset"]["n_images"], seed=cfg["experiment"]["seed"])
    sens = cfg["sensitivity"]
    results_path = os.path.join(run_dir, "results.csv")
    results_buffer = []
    total_rows = 0

    combos = list(product(
        sens["dilation_kernels"],
        sens["evaluation_steps"],
        sens["lambda_values"],
        sens["seeds"],
    ))
    logger.info(f"Sensitivity grid: {len(combos)} combinations × {len(dataset)} images")

    for dil_k, n_steps, lam, seed in combos:
        set_all_seeds(seed)
        steps_grid = np.linspace(0.0, 1.0, n_steps)

        for img_idx, (img_path, imagenet_cls, class_name) in enumerate(
            tqdm(dataset, desc=f"k={dil_k} steps={n_steps} lam={lam} seed={seed}", leave=False)
        ):
            combo_key = f"{dil_k}_{n_steps}_{lam}_{seed}_{os.path.basename(img_path)}"
            if combo_key in completed:
                continue

            try:
                _, rgb_i, _, tensor_i = load_image(img_path, preprocess=preprocess, device=device)
                orig_conf = get_confidence(tensor_i, imagenet_cls, model)
                sal_i = gradcam.generate_saliency(model, tensor_i, imagenet_cls, target_layers)
                flat_idx = np.argsort(sal_i.flatten())[::-1]
                bg = np.zeros_like(rgb_i)

                del_imgs, ins_imgs = [], []
                for ratio in steps_grid:
                    mask = mask_utils.prepare_morph_mask(sal_i, float(ratio), dilation_kernel=dil_k)
                    del_imgs.append(
                        morph_lama.perturb(rgb_i, mask, lama_model) if mask.max() > 0 and ratio > 0 else rgb_i.copy()
                    )
                    ins_img = bg.copy()
                    if ratio > 0:
                        k = int(ratio * sal_i.size)
                        fm = np.zeros(sal_i.size, dtype=bool)
                        fm[flat_idx[:k]] = True
                        ins_img[fm.reshape(sal_i.shape)] = rgb_i[fm.reshape(sal_i.shape)]
                    ins_imgs.append(ins_img)

                get_conf = lambda imgs, cls: get_confidence_batch(imgs, cls, model, preprocess, device)
                m = compute_all_metrics(
                    get_conf(del_imgs, imagenet_cls),
                    get_conf(ins_imgs, imagenet_cls),
                    steps_grid,
                    lam=lam,
                )
                results_buffer.append({
                    "img_idx": img_idx, "img_path": os.path.basename(img_path),
                    "class_name": class_name, "orig_conf": orig_conf,
                    "dilation_kernel": dil_k, "n_steps": n_steps, "lambda": lam, "seed": seed,
                    **m,
                })
                update_combo_checkpoint(run_dir, [combo_key])
                total_rows += 1

            except Exception:
                logger.exception(f"Failed to process img_idx={img_idx}, path={img_path}")
                # failure_rows.append({"img_idx": img_idx, "img_path": img_path, "class_name": class_name})

            if total_rows % CHECKPOINT_EVERY == CHECKPOINT_EVERY - 1:
                append_results_csv(results_buffer, results_path)
                logger.info(f"Checkpoint: {total_rows} total rows flushed")
                results_buffer = []
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if results_buffer:
        append_results_csv(results_buffer, results_path)
    logger.info(f"Done. {total_rows} rows → {results_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sensitivity.yaml")
    parser.add_argument("--data", default=os.environ.get("XAI_DATA_ROOT", "data/external/imagenette2-160"))
    parser.add_argument("--output", default=os.environ.get("XAI_OUTPUT_ROOT", "results"))
    parser.add_argument("--resume", default=None, help="Path to existing run_dir to resume")
    args = parser.parse_args()
    run(load_config(args.config), args.data, args.output, args.resume)


if __name__ == "__main__":
    main()
