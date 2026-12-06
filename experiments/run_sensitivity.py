"""
Sensitivity analysis: effect of kernel sizes, n_steps, and sampling seed.

Usage:
    python experiments/run_sensitivity.py --config configs/sensitivity.yaml
    XAI_DATA_ROOT=/drive/datasets/imagenette2-160 XAI_OUTPUT_ROOT=/drive/results python experiments/run_sensitivity.py
"""
import argparse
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
from src.xai_eval.utils.io import (
    make_run_dir, save_environment, append_results_csv, load_completed_paths, update_checkpoint,
)
from src.xai_eval.utils.logging import setup_logger
from src.xai_eval.models import load_model, get_preprocess, get_confidence_batch
from src.xai_eval.preprocessing import load_image
from src.xai_eval.datasets import build_imagenette_dataset
from src.xai_eval.xai import gradcam
from src.xai_eval.perturbation import blur, morph_lama
from src.xai_eval.evaluation.pipeline import evaluate_image, make_mask_fn
from src.xai_eval.utils.lama import load_lama


def _validate_sensitivity_params(sens: dict, default_seed: int) -> tuple[list[int], list[int], list[int]]:
    dilation_kernels = [int(k) for k in sens.get("dilation_kernels", [])]
    if not dilation_kernels:
        raise ValueError("sensitivity.dilation_kernels cannot be empty.")
    for k in dilation_kernels:
        if k < 1 or k % 2 == 0:
            raise ValueError(f"sensitivity.dilation_kernels must contain positive odd integers, got {k}.")

    evaluation_steps = [int(s) for s in sens.get("evaluation_steps", [])]
    if not evaluation_steps:
        raise ValueError("sensitivity.evaluation_steps cannot be empty.")
    for s in evaluation_steps:
        if s < 2:
            raise ValueError(f"sensitivity.evaluation_steps must contain integers >= 2, got {s}.")

    raw_seeds = sens.get("seeds", [default_seed])
    if not raw_seeds:
        raise ValueError("sensitivity.seeds cannot be empty.")
    seeds = list(dict.fromkeys(int(sd) for sd in raw_seeds))

    return dilation_kernels, evaluation_steps, seeds


def build_sampling_plan(
    data_root: str,
    split: str,
    n_images: int,
    seeds: list[int],
) -> list[tuple[str, int, str, list[tuple[int, int]]]]:
    """
    Build stratified dataset samples for each seed in `seeds` and deduplicate
    overlapping images so each unique image is evaluated on GPU only once.

    Returns a list of:
        (img_path, imagenet_cls, class_name, [(seed, sample_idx), ...])
    """
    unique_images: dict[str, dict] = {}

    for seed in seeds:
        entries = build_imagenette_dataset(data_root, split, n_images, seed=seed)
        for sample_idx, (img_path, imagenet_cls, class_name) in enumerate(entries):
            if img_path not in unique_images:
                unique_images[img_path] = {
                    "img_path": img_path,
                    "imagenet_cls": imagenet_cls,
                    "class_name": class_name,
                    "memberships": [],
                }
            unique_images[img_path]["memberships"].append((seed, sample_idx))

    return [
        (
            item["img_path"],
            item["imagenet_cls"],
            item["class_name"],
            item["memberships"],
        )
        for item in unique_images.values()
    ]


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
        run_dir = make_run_dir(os.path.join(output_root, "sensitivity"), cfg["experiment"]["name"])

    logger = setup_logger("sensitivity", os.path.join(run_dir, "run.log"))
    if not resume_dir:
        save_config(cfg, os.path.join(run_dir, "config.yaml"))
    save_environment(run_dir)

    completed = load_completed_paths(run_dir)
    if completed:
        logger.info(f"Resuming: {len(completed)} images already completed")

    model, target_layers = load_model(cfg["model"]["architecture"], device)
    image_size = int(cfg["dataset"].get("image_size", 224))
    resize_size = cfg["dataset"].get("resize_size", None)
    preprocess = get_preprocess(image_size=image_size, resize_size=resize_size))

    try:
        lama_model = load_lama(device=device)
        logger.info("LaMa loaded successfully")
    except Exception as e:
        raise RuntimeError("LaMa initialization failed. Sensitivity experiment aborted.") from e

    sens = cfg["sensitivity"]
    dilation_kernels, evaluation_steps, seeds = _validate_sensitivity_params(
        sens, int(cfg["experiment"]["seed"])
    )

    sampling_plan = build_sampling_plan(
        data_root=data_root,
        split=cfg["dataset"]["split"],
        n_images=int(cfg["dataset"]["n_images"]),
        seeds=seeds,
    )

    morph_cfg = cfg.get("morph_lama", {})
    closing_kernel = int(morph_cfg.get("closing_kernel", 9))
    context_kernel = int(morph_cfg.get("context_kernel", closing_kernel))
    use_pre_blur = bool(morph_cfg.get("pre_blur", True))
    pre_blur_kernel = int(morph_cfg.get("pre_blur_kernel", 21))
    pre_blur_sigma = float(morph_cfg.get("pre_blur_sigma", 10.0))
    use_effective_ratio = bool(cfg["evaluation"].get("use_effective_mask_ratio", True))
    area_matched = bool(cfg["evaluation"].get("area_matched", True))
    max_area_error = float(cfg["evaluation"].get("max_area_error", 0.02))
    primary_axis = "mask" if use_effective_ratio else "nominal"
    results_path = os.path.join(run_dir, "results.csv")
    total_rows = 0
    correct_only = bool(cfg["dataset"].get("correct_predictions_only", False))
    min_confidence = float(cfg["dataset"].get("min_confidence", 0.0))

    hyperparam_combos = list(product(dilation_kernels, evaluation_steps))
    to_process = sum(os.path.basename(p) not in completed for p, _, _, _ in sampling_plan)
    logger.info(
        f"Seeds: {seeds} ({len(seeds)} samples x {cfg['dataset']['n_images']} images) | "
        f"Unique images: {len(sampling_plan)} | To process: {to_process} | "
        f"Hyperparam grid: {len(hyperparam_combos)} combinations per unique image"
    )

    for unique_idx, (img_path, imagenet_cls, class_name, memberships) in enumerate(
        tqdm(sampling_plan, desc="Unique Images")
    ):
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

            for dil_k, n_steps in tqdm(hyperparam_combos, desc=img_basename, leave=False):
                metrics, _ = evaluate_image(
                    image=rgb_i,
                    saliency=sal_i,
                    perturb_fn=lambda im, m, ctx_k=context_kernel, pb=use_pre_blur: morph_lama.perturb(
                      im,
                      m,
                      lama_model,
                      context_kernel=ctx_k,
                      pre_blur=pb,
                      pre_blur_kernel=pre_blur_kernel,
                      pre_blur_sigma=pre_blur_sigma,
                  ),
                    mask_fn=make_mask_fn(
                        "morph_lama",
                        {"closing_kernel": closing_kernel, "dilation_kernel": dil_k},
                        area_matched=area_matched,
                    ),
                    get_confidence_fn=lambda imgs, c: get_confidence_batch(imgs, c, model, preprocess, device),
                    class_idx=imagenet_cls,
                    n_steps=n_steps,
                    insertion_background=bg,
                    axis=primary_axis,
                    max_area_error=max_area_error,
                )

                for seed, sample_idx in memberships:
                    image_results.append({
                        "img_idx": unique_idx,
                        "sample_idx": sample_idx,
                        "img_path": img_basename,
                        "class_name": class_name,
                        "orig_conf": orig_conf,
                        "dilation_kernel": dil_k,
                        "n_steps": n_steps,
                        "seed": seed,
                        **metrics,
                    })

            expected_rows = len(hyperparam_combos) * len(memberships)
            if len(image_results) != expected_rows:
                raise RuntimeError(
                    f"Incomplete sensitivity results for {img_basename}: {len(image_results)}/{expected_rows}"
                )

            append_results_csv(image_results, results_path)
            update_checkpoint(run_dir, [img_basename])
            completed.add(img_basename)
            total_rows += len(image_results)

        except Exception:
            logger.exception(f"Failed to process unique_idx={unique_idx}, path={img_path}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info(f"Done. {total_rows} new rows -> {results_path}")
    return results_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sensitivity.yaml")
    parser.add_argument("--data", default=os.environ.get("XAI_DATA_ROOT", "data/external/imagenette2-320"))
    parser.add_argument("--output", default=os.environ.get("XAI_OUTPUT_ROOT", "results"))
    parser.add_argument("--resume", default=None, help="Path to existing run_dir to resume")
    args = parser.parse_args()
    run(load_config(args.config), args.data, args.output, args.resume)


if __name__ == "__main__":
    main()