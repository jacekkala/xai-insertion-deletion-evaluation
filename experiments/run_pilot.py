"""
Pilot experiment: 50 images, ResNet50, GradCAM, 4 perturbation strategies.
Goal: validate pipeline correctness.

Usage:
    python experiments/run_pilot.py --config configs/pilot.yaml
    XAI_DATA_ROOT=/drive/datasets/imagenette2-160 XAI_OUTPUT_ROOT=/drive/results python experiments/run_pilot.py
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from tqdm import tqdm

from src.xai_eval.utils.config import load_config, save_config
from src.xai_eval.utils.seeds import set_all_seeds
from src.xai_eval.utils.io import (
    make_run_dir, save_environment, upsert_results_csv,
    load_completed_from_results, update_checkpoint,
)
from src.xai_eval.utils.logging import setup_logger
from src.xai_eval.models import load_model, get_preprocess, get_confidence, get_confidence_batch
from src.xai_eval.preprocessing import load_image
from src.xai_eval.datasets import build_imagenette_dataset, save_manifest
from src.xai_eval.xai import gradcam
from src.xai_eval.perturbation import masks as mask_utils
from src.xai_eval.perturbation import zeros, blur, lama, morph_lama
from src.xai_eval.evaluation.metrics import compute_all_metrics


def get_perturb_fn(strategy: str, lama_model, cfg: dict):
    morph_cfg = cfg.get("morph_lama", {})
    if strategy == "zeros":
        return lambda img, mask: zeros.perturb(img, mask)
    elif strategy == "blur":
        return lambda img, mask: blur.perturb(img, mask)
    elif strategy == "raw_lama":
        return lambda img, mask: lama.perturb(img, mask, lama_model)
    elif strategy == "morph_lama":
        return lambda img, mask: morph_lama.perturb(
            img, mask, lama_model,
            context_kernel=morph_cfg.get("closing_kernel", 9),
            pre_blur=morph_cfg.get("pre_blur", True),
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def build_mask(strategy: str, saliency: np.ndarray, ratio: float, cfg: dict) -> np.ndarray:
    morph_cfg = cfg.get("morph_lama", {})
    if strategy == "morph_lama":
        return mask_utils.prepare_morph_mask(
            saliency, ratio,
            closing_kernel=morph_cfg.get("closing_kernel", 9),
            dilation_kernel=morph_cfg.get("dilation_kernel", 11),
        )
    return mask_utils.create_top_ratio_mask(saliency, ratio)


def run(cfg: dict, data_root: str, output_root: str = "results", resume_dir: str = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_all_seeds(cfg["experiment"]["seed"])

    if resume_dir:
        run_dir = os.path.abspath(resume_dir)
        if not Path(run_dir).is_dir():
            raise FileNotFoundError(f"Resume directory does not exist: {run_dir}")
        from experiments.run_main import validate_resume_config
        validate_resume_config(cfg, run_dir)
    else:
        run_dir = make_run_dir(os.path.join(output_root, "pilot"), cfg["experiment"]["name"])

    logger = setup_logger("pilot", os.path.join(run_dir, "run.log"))
    if not resume_dir:
        save_config(cfg, os.path.join(run_dir, "config.yaml"))
    save_environment(run_dir)
    logger.info(f"Device: {device} | Run: {run_dir}")

    model, target_layers = load_model(cfg["model"]["architecture"], device)
    preprocess = get_preprocess()
    logger.info("Model loaded")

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
    save_manifest(dataset, os.path.join(run_dir, "manifest.csv"))
    logger.info(f"Dataset: {len(dataset)} images")

    strategies = cfg["perturbation"]["strategies"]
    n_steps = cfg["evaluation"]["steps"]
    lam = cfg["spfs"]["lambda"]
    results_path = os.path.join(run_dir, "results.csv")
    completed = load_completed_from_results(results_path, strategies)
    remaining = sum(os.path.basename(path) not in completed for path, _, _ in dataset)
    logger.info(f"Images remaining: {remaining}")
    logger.info(f"Completed images found in results.csv: {len(completed)}")

    for img_idx, (img_path, imagenet_cls, class_name) in enumerate(tqdm(dataset, desc="Images")):
        img_basename = os.path.basename(img_path)
        if img_basename in completed:
            continue

        try:
            image_results = []
            _, rgb_i, _, tensor_i = load_image(img_path, preprocess=preprocess, device=device)
            orig_conf = get_confidence(tensor_i, imagenet_cls, model)
            with torch.no_grad():
                pred_cls = int(model(tensor_i).argmax(dim=1))
            sal_i = gradcam.generate_saliency(model, tensor_i, imagenet_cls, target_layers)

            flat_idx = np.argsort(sal_i.flatten())[::-1]
            steps_grid = np.linspace(0.0, 1.0, n_steps)
            bg = blur.perturb(rgb_i, np.full(rgb_i.shape[:2], 255, dtype=np.uint8))

            for strat in strategies:
                perturb_fn = get_perturb_fn(strat, lama_model, cfg)

                del_imgs, ins_imgs = [], []
                for ratio in steps_grid:
                    mask = build_mask(strat, sal_i, float(ratio), cfg)
                    del_imgs.append(
                        perturb_fn(rgb_i, mask) if mask.max() > 0 and ratio > 0 else rgb_i.copy()
                    )
                    ins_img = bg.copy()
                    if ratio > 0:
                        k = int(ratio * sal_i.size)
                        fm = np.zeros(sal_i.size, dtype=bool)
                        fm[flat_idx[:k]] = True
                        ins_img[fm.reshape(sal_i.shape)] = rgb_i[fm.reshape(sal_i.shape)]
                    ins_imgs.append(ins_img)

                get_conf_fn = lambda imgs, cls: get_confidence_batch(imgs, cls, model, preprocess, device)
                m = compute_all_metrics(
                    get_conf_fn(del_imgs, imagenet_cls),
                    get_conf_fn(ins_imgs, imagenet_cls),
                    steps_grid,
                    lam=lam,
                )
                image_results.append({
                    "img_idx": img_idx,
                    "img_path": img_basename,
                    "class_name": class_name,
                    "imagenet_cls": imagenet_cls,
                    "pred_cls": pred_cls,
                    "correct": int(pred_cls == imagenet_cls),
                    "orig_conf": orig_conf,
                    "xai_method": "gradcam",
                    "fill_strategy": strat,
                    **m,
                })

            if len(image_results) != len(strategies):
                raise RuntimeError(f"Incomplete results for {img_basename}: {len(image_results)}/{len(strategies)}")
            upsert_results_csv(image_results, results_path, ["img_path", "xai_method", "fill_strategy"])
            update_checkpoint(run_dir, [img_basename])
            completed.add(img_basename)

        except Exception:
            logger.exception(f"Failed to process img_idx={img_idx}, path={img_path}")
            # failure_rows.append({"img_idx": img_idx, "img_path": img_path, "class_name": class_name})

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info(f"Done -> {results_path}")

    return results_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--data", default=os.environ.get("XAI_DATA_ROOT", "data/external/imagenette2-160"))
    parser.add_argument("--output", default=os.environ.get("XAI_OUTPUT_ROOT", "results"))
    parser.add_argument("--resume", default=None, help="Path to existing run_dir to resume")
    args = parser.parse_args()
    run(load_config(args.config), args.data, args.output, args.resume)


if __name__ == "__main__":
    main()
