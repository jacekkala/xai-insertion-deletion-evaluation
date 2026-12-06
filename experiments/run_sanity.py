"""
Sanity check: GradCAM vs Random-CAM across all perturbation strategies.
Goal: verify that the pipeline can distinguish meaningful from random explanations.

Usage:
    python experiments/run_sanity.py --config configs/sanity.yaml
    XAI_DATA_ROOT=/drive/datasets/imagenette2-160 XAI_OUTPUT_ROOT=/drive/results python experiments/run_sanity.py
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
    make_run_dir, save_environment, append_results_csv,
    load_completed_paths, update_checkpoint,
)
from src.xai_eval.utils.logging import setup_logger
from src.xai_eval.models import load_model, get_preprocess, get_confidence, get_confidence_batch
from src.xai_eval.preprocessing import load_image
from src.xai_eval.datasets import build_imagenette_dataset
from src.xai_eval.xai import gradcam, gradcam_pp, scorecam, random_cam
from src.xai_eval.perturbation import masks as mask_utils
from src.xai_eval.perturbation import zeros, blur, lama, morph_lama
from src.xai_eval.evaluation.metrics import compute_all_metrics
from src.xai_eval.evaluation.pipeline import evaluate_image, make_mask_fn
from src.xai_eval.utils.failures import FailureTracker
from src.xai_eval.utils.lama import load_lama


XAI_REGISTRY = {
    "gradcam": gradcam.generate_saliency,
    "gradcam_pp": gradcam_pp.generate_saliency,
    "scorecam": scorecam.generate_saliency,
    "random_cam": random_cam.generate_saliency,
}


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
        run_dir = make_run_dir(os.path.join(output_root, "sanity"), cfg["experiment"]["name"])

    logger = setup_logger("sanity", os.path.join(run_dir, "run.log"))
    if not resume_dir:
        save_config(cfg, os.path.join(run_dir, "config.yaml"))
    save_environment(run_dir)
    logger.info(f"Device: {device} | Run: {run_dir}")

    completed = load_completed_paths(run_dir)
    if completed:
        logger.info(f"Resuming: {len(completed)} images already completed")

    model, target_layers = load_model(cfg["model"]["architecture"], device)
    preprocess = get_preprocess()

    lama_required = any(
        s in {"raw_lama", "morph_lama"}
        for s in cfg["perturbation"]["strategies"]
    )

    lama_model = None

    if lama_required:
        try:
            lama_model = load_lama(device=device)
            logger.info("LaMa loaded successfully")
        except Exception as e:
            raise RuntimeError(
                "LaMa is required by the configured perturbation strategies "
                "but failed to initialize. Experiment aborted."
            ) from e

    dataset = build_imagenette_dataset(data_root, cfg["dataset"]["split"], cfg["dataset"]["n_images"], seed=cfg["experiment"]["seed"])
    logger.info(f"Dataset: {len(dataset)} images | To process: {len(dataset) - len(completed)}")

    strategies = cfg["perturbation"]["strategies"]
    xai_methods = cfg["xai"]["methods"]
    n_steps = cfg["evaluation"]["steps"]
    use_effective_ratio = bool(cfg["evaluation"].get("use_effective_mask_ratio", True))
    primary_axis = "mask" if use_effective_ratio else "nominal"
    morph_cfg = cfg.get("morph_lama", {})
    steps_grid = np.linspace(0.0, 1.0, n_steps)
    seed = cfg["experiment"]["seed"]
    results_path = os.path.join(run_dir, "results.csv")

    def perturb_dispatch(strategy, img, mask):
        if strategy == "zeros":
            return zeros.perturb(img, mask)
        elif strategy == "blur":
            return blur.perturb(img, mask)
        elif strategy == "raw_lama":
            return lama.perturb(img, mask, lama_model)
        elif strategy == "morph_lama":
            return morph_lama.perturb(img, mask, lama_model,
                context_kernel=morph_cfg.get("context_kernel", morph_cfg.get("closing_kernel", 9)),
                pre_blur=morph_cfg.get("pre_blur", True))

    def mask_dispatch(strategy, sal, ratio):
        if strategy == "morph_lama":
            return mask_utils.prepare_morph_mask(sal, ratio,
                closing_kernel=morph_cfg.get("closing_kernel", 9),
                dilation_kernel=morph_cfg.get("dilation_kernel", 11))
        return mask_utils.create_top_ratio_mask(sal, ratio)

    for img_idx, (img_path, imagenet_cls, class_name) in enumerate(tqdm(dataset)):
        img_basename = os.path.basename(img_path)
        if img_basename in completed:
            continue
        try:
            image_results = []
            _, rgb_i, _, tensor_i = load_image(img_path, preprocess=preprocess, device=device)
            with torch.no_grad():
                logits = model(tensor_i)
                probs = torch.softmax(logits, dim=1)
                pred_cls = int(logits.argmax(dim=1).item())
                orig_conf = float(probs[0, imagenet_cls].item())

            is_correct = pred_cls == imagenet_cls
            correct_only = bool(cfg["dataset"].get("correct_predictions_only", False))
            min_confidence = float(cfg["dataset"].get("min_confidence", 0.0))

            if correct_only and not is_correct:
                logger.warning(
                    f"Skipping {img_basename}: predicted class {pred_cls}, expected {imagenet_cls}."
                )
                update_checkpoint(run_dir, [img_basename])
                completed.add(img_basename)
                continue

            if orig_conf < min_confidence:
                logger.warning(
                    f"Skipping {img_basename}: confidence {orig_conf:.6f} is below {min_confidence:.6f}."
                )
                update_checkpoint(run_dir, [img_basename])
                completed.add(img_basename)
                continue

            for xai_name in xai_methods:
                sal_fn = XAI_REGISTRY[xai_name]
                if xai_name == "random_cam":
                    sal_i = sal_fn(model, tensor_i, imagenet_cls, target_layers, seed=seed, sample_id=img_idx)
                else:
                    sal_i = sal_fn(model, tensor_i, imagenet_cls, target_layers,)

                bg = blur.perturb(rgb_i, np.full(rgb_i.shape[:2], 255, np.uint8))   # raz na obraz i metodę XAI

                for strat in strategies:
                    metrics, _ = evaluate_image(
                        image=rgb_i, saliency=sal_i,
                        perturb_fn=lambda im, m, s=strat: perturb_dispatch(s, im, m),
                        mask_fn=make_mask_fn(strat, morph_cfg, area_matched=True),
                        get_confidence_fn=lambda imgs, c: get_confidence_batch(imgs, c, model, preprocess, device),
                        class_idx=imagenet_cls, n_steps=n_steps, insertion_background=bg, axis=primary_axis)
                    image_results.append({
                        "img_idx": img_idx, "img_path": img_basename, "class_name": class_name,
                        "imagenet_cls": imagenet_cls, "orig_conf": orig_conf,
                        "xai_method": xai_name, "fill_strategy": strat,
                        **metrics,
                    })

            expected_rows = len(xai_methods) * len(strategies)
            if len(image_results) != expected_rows:
                raise RuntimeError(f"Incomplete results for {img_basename}: {len(image_results)}/{expected_rows}")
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
    parser.add_argument("--config", default="configs/sanity.yaml")
    parser.add_argument("--data", default=os.environ.get("XAI_DATA_ROOT", "data/external/imagenette2-160"))
    parser.add_argument("--output", default=os.environ.get("XAI_OUTPUT_ROOT", "results"))
    parser.add_argument("--resume", default=None, help="Path to existing run_dir to resume")
    args = parser.parse_args()
    run(load_config(args.config), args.data, args.output, args.resume)


if __name__ == "__main__":
    main()
