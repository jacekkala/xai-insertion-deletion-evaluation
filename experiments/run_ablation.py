"""
Ablation: which components of Morph+LaMa pipeline contribute?
Variants: raw only, closing only, dilation only, closing+dilation, full pipeline.

Usage:
    python experiments/run_ablation.py --config configs/ablation.yaml
    XAI_DATA_ROOT=/drive/datasets/imagenette2-160 XAI_OUTPUT_ROOT=/drive/results python experiments/run_ablation.py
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
    make_run_dir, append_results_csv, load_completed_paths, update_checkpoint,
)
from src.xai_eval.utils.logging import setup_logger
from src.xai_eval.models import load_model, get_preprocess, get_confidence, get_confidence_batch
from src.xai_eval.preprocessing import load_image
from src.xai_eval.datasets import build_imagenette_dataset
from src.xai_eval.xai import gradcam
from src.xai_eval.perturbation import masks as mask_utils
from src.xai_eval.perturbation import blur, morph_lama
from src.xai_eval.evaluation.metrics import compute_all_metrics


def run(cfg: dict, data_root: str, output_root: str = "results", resume_dir: str = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_all_seeds(cfg["experiment"]["seed"])

    if resume_dir:
        run_dir = os.path.abspath(resume_dir)
        if not Path(run_dir).is_dir():
            raise FileNotFoundError(f"Resume directory does not exist: {run_dir}")
        saved_config = Path(run_dir) / "config.yaml"
        if not saved_config.is_file():
            raise FileNotFoundError(f"Resume configuration not found: {saved_config}")
        if load_config(str(saved_config)) != cfg:
            raise ValueError("Resume configuration differs from the original experiment")
    else:
        run_dir = make_run_dir(os.path.join(output_root, "ablation"), cfg["experiment"]["name"])

    logger = setup_logger("ablation", os.path.join(run_dir, "run.log"))
    if not resume_dir:
        save_config(cfg, os.path.join(run_dir, "config.yaml"))

    completed = load_completed_paths(run_dir)
    if completed:
        logger.info(f"Resuming: {len(completed)} images already completed")

    model, target_layers = load_model(cfg["model"]["architecture"], device)
    preprocess = get_preprocess()

    try:
        from simple_lama_inpainting import SimpleLama
        lama_model = SimpleLama(device=device)
        logger.info("LaMa loaded successfully")
    except Exception as e:
        raise RuntimeError("LaMa initialization failed. Ablation experiment aborted.") from e

    dataset = build_imagenette_dataset(data_root, cfg["dataset"]["split"], cfg["dataset"]["n_images"], seed=cfg["experiment"]["seed"])
    logger.info(f"Dataset: {len(dataset)} images | To process: {len(dataset) - len(completed)}")

    variants = cfg["ablation"]["variants"]
    n_steps = cfg["evaluation"]["steps"]
    lam = cfg["spfs"]["lambda"]
    morph_cfg = cfg.get("morph_lama", {})
    closing_kernel = morph_cfg.get("closing_kernel", 9)
    dilation_kernel = morph_cfg.get("dilation_kernel", 11)
    steps_grid = np.linspace(0.0, 1.0, n_steps)
    results_path = os.path.join(run_dir, "results.csv")

    for img_idx, (img_path, imagenet_cls, class_name) in enumerate(tqdm(dataset)):
        img_basename = os.path.basename(img_path)
        if img_basename in completed:
            continue
        try:
            image_results = []
            _, rgb_i, _, tensor_i = load_image(img_path, preprocess=preprocess, device=device)
            orig_conf = get_confidence(tensor_i, imagenet_cls, model)
            sal_i = gradcam.generate_saliency(model, tensor_i, imagenet_cls, target_layers)
            flat_idx = np.argsort(sal_i.flatten())[::-1]

            bg = blur.perturb(rgb_i, np.full(rgb_i.shape[:2], 255, dtype=np.uint8))

            for variant in variants:
                vname = variant["name"]
                use_closing = variant.get("closing", False)
                use_dilation = variant.get("dilation", False)
                use_pre_blur = variant.get("pre_blur", False)

                del_imgs, ins_imgs = [], []
                for ratio in steps_grid:
                    mask = mask_utils.prepare_morph_mask(
                        sal_i, float(ratio),
                        closing_kernel=closing_kernel,
                        dilation_kernel=dilation_kernel,
                        use_closing=use_closing,
                        use_dilation=use_dilation,
                    )
                    del_imgs.append(
                        morph_lama.perturb(rgb_i, mask, lama_model, context_kernel=closing_kernel, pre_blur=use_pre_blur)
                        if mask.max() > 0 and ratio > 0 else rgb_i.copy()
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
                image_results.append({
                    "img_idx": img_idx, "img_path": img_basename,
                    "class_name": class_name, "orig_conf": orig_conf,
                    "variant": vname, "use_closing": use_closing,
                    "use_dilation": use_dilation, "use_pre_blur": use_pre_blur,
                    **m,
                })

            if len(image_results) != len(variants):
                raise RuntimeError(f"Incomplete ablation results for {img_basename}: {len(image_results)}/{len(variants)}")
            append_results_csv(image_results, results_path)
            update_checkpoint(run_dir, [img_basename])
            completed.add(img_basename)

        except Exception:
            logger.exception(f"Failed to process img_idx={img_idx}, path={img_path}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info(f"Done -> {results_path}")
    return results_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ablation.yaml")
    parser.add_argument("--data", default=os.environ.get("XAI_DATA_ROOT", "data/external/imagenette2-160"))
    parser.add_argument("--output", default=os.environ.get("XAI_OUTPUT_ROOT", "results"))
    parser.add_argument("--resume", default=None, help="Path to existing run_dir to resume")
    args = parser.parse_args()
    run(load_config(args.config), args.data, args.output, args.resume)


if __name__ == "__main__":
    main()
