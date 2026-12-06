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
    load_completed_from_results, load_completed_paths, update_checkpoint,
)
from src.xai_eval.utils.logging import setup_logger
from src.xai_eval.models import load_model, get_preprocess, get_confidence_batch
from src.xai_eval.preprocessing import load_image
from src.xai_eval.datasets import build_imagenette_dataset, save_manifest
from src.xai_eval.xai import gradcam
from src.xai_eval.perturbation import zeros, blur, lama, morph_lama
from src.xai_eval.utils.lama import load_lama
from src.xai_eval.evaluation.pipeline import (
    evaluate_image,
    make_mask_fn,
    compute_extended_metrics,
    build_result_row,
)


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
        img,
        mask,
        lama_model,
        context_kernel=morph_cfg.get("context_kernel", morph_cfg.get("closing_kernel", 9)),
        pre_blur=morph_cfg.get("pre_blur", True),
        pre_blur_kernel=morph_cfg.get("pre_blur_kernel", 21),
        pre_blur_sigma=morph_cfg.get("pre_blur_sigma", 10.0),
      )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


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

    architecture = cfg["model"]["architecture"]
    model, target_layers = load_model(architecture, device)
    image_size = int(cfg["dataset"].get("image_size", 224))
    resize_size = cfg["dataset"].get("resize_size", None)
    image_size = int(cfg["dataset"].get("image_size", 224))
    resize_size = cfg["dataset"].get("resize_size", None)
    preprocess = get_preprocess(image_size=image_size, resize_size=resize_size)
    logger.info("Model loaded")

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

    dataset = build_imagenette_dataset(
        data_root, cfg["dataset"]["split"], cfg["dataset"]["n_images"], seed=cfg["experiment"]["seed"]
    )
    save_manifest(dataset, os.path.join(run_dir, "manifest.csv"))
    logger.info(f"Dataset: {len(dataset)} images")

    strategies = cfg["perturbation"]["strategies"]
    xai_method = cfg.get("xai", {}).get("methods", ["gradcam"])[0]
    n_steps = int(cfg["evaluation"]["steps"])
    use_effective_ratio = bool(cfg["evaluation"].get("use_effective_mask_ratio", True))
    effective_ratio_type = cfg["evaluation"].get("effective_ratio_type", "mask")
    area_matched = bool(cfg["evaluation"].get("area_matched", True))
    max_area_error = float(cfg["evaluation"].get("max_area_error", 0.02))
    primary_axis = "mask" if use_effective_ratio else "nominal"
    morph_cfg = cfg.get("morph_lama", {})

    results_path = os.path.join(run_dir, "results.csv")
    completed = load_completed_from_results(results_path, strategies) | load_completed_paths(run_dir)
    remaining = sum(os.path.basename(path) not in completed for path, _, _ in dataset)
    logger.info(f"Images remaining: {remaining}")
    logger.info(f"Completed images found in results.csv: {len(completed)}")

    for img_idx, (img_path, imagenet_cls, class_name) in enumerate(tqdm(dataset, desc="Images")):
        img_basename = os.path.basename(img_path)
        if img_basename in completed:
            continue

        try:
            image_results = []
            _, rgb_i, _, tensor_i = load_image(
                img_path,
                size=image_size,
                resize_size=resize_size,
                preprocess=preprocess,
                device=device,
            )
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

            sal_i = gradcam.generate_saliency(model, tensor_i, imagenet_cls, target_layers)
            bg = blur.perturb(rgb_i, np.full(rgb_i.shape[:2], 255, dtype=np.uint8))

            for strat in strategies:
                perturb_fn = get_perturb_fn(strat, lama_model, cfg)
                mask_fn = make_mask_fn(strat, morph_cfg, area_matched=area_matched)

                base_metrics, curves = evaluate_image(
                    image=rgb_i,
                    saliency=sal_i,
                    perturb_fn=perturb_fn,
                    mask_fn=mask_fn,
                    get_confidence_fn=lambda imgs, c: get_confidence_batch(imgs, c, model, preprocess, device),
                    class_idx=imagenet_cls,
                    n_steps=n_steps,
                    insertion_background=bg,
                    axis=primary_axis,
                    max_area_error=max_area_error,
                )
                metrics = compute_extended_metrics(
                    curves,
                    base_metrics,
                    saliency=sal_i,
                    mask_fn=mask_fn,
                    strategy=strat,
                    morph_cfg=morph_cfg,
                    use_effective_ratio=use_effective_ratio,
                    effective_ratio_type=effective_ratio_type,
                )
                image_results.append(
                    build_result_row(
                        img_idx=img_idx,
                        img_path=img_basename,
                        source_path=img_path,
                        class_name=class_name,
                        imagenet_cls=imagenet_cls,
                        pred_cls=pred_cls,
                        is_correct=is_correct,
                        orig_conf=orig_conf,
                        architecture=architecture,
                        xai_method=xai_method,
                        fill_strategy=strat,
                        insertion_baseline="blur",
                        n_steps=n_steps,
                        area_matched=area_matched,
                        use_effective_ratio=use_effective_ratio,
                        effective_ratio_type=effective_ratio_type,
                        metrics=metrics,
                    )
                )

            if len(image_results) != len(strategies):
                raise RuntimeError(f"Incomplete results for {img_basename}: {len(image_results)}/{len(strategies)}")
            upsert_results_csv(image_results, results_path, ["img_path", "xai_method", "fill_strategy"])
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
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--data", default=os.environ.get("XAI_DATA_ROOT", "data/external/imagenette2-320"))
    parser.add_argument("--output", default=os.environ.get("XAI_OUTPUT_ROOT", "results"))
    parser.add_argument("--resume", default=None, help="Path to existing run_dir to resume")
    args = parser.parse_args()
    run(load_config(args.config), args.data, args.output, args.resume)


if __name__ == "__main__":
    main()