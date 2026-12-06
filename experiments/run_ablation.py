"""
Ablation: which components and kernel sizes of Morph+LaMa pipeline contribute?
Sweeps configured variants over closing_kernels, dilation_kernels, and pre_blur_options.

Usage:
    python experiments/run_ablation.py --config configs/ablation.yaml
    XAI_DATA_ROOT=/drive/datasets/imagenette2-160 XAI_OUTPUT_ROOT=/drive/results python experiments/run_ablation.py
"""
import argparse
import os
import sys
from itertools import product
from pathlib import Path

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
from src.xai_eval.evaluation.pipeline import (
    evaluate_image,
    make_mask_fn,
    compute_extended_metrics,
    build_result_row,
)
from src.xai_eval.utils.lama import load_lama


def _validate_odd_kernels(kernels: list[int], name: str) -> list[int]:
    if not kernels:
        raise ValueError(f"ablation.{name} cannot be empty.")
    validated = [int(k) for k in kernels]
    for k in validated:
        if k < 1 or k % 2 == 0:
            raise ValueError(f"ablation.{name} must contain positive odd integers, got {k}.")
    return validated


def build_ablation_grid(cfg: dict) -> list[dict]:
    """
    Build the ablation grid combining structural `variants` with
    `closing_kernels`, `dilation_kernels`, and `pre_blur_options`.
    Inactive operators (closing=False or dilation=False) are not swept over
    unused kernel sizes to avoid duplicate runs.
    """
    ablation_cfg = cfg.get("ablation", {})
    morph_cfg = cfg.get("morph_lama", {})

    default_closing = int(morph_cfg.get("closing_kernel", 9))
    default_dilation = int(morph_cfg.get("dilation_kernel", 11))
    default_pre_blur = bool(morph_cfg.get("pre_blur", True))

    closing_kernels = _validate_odd_kernels(
        ablation_cfg.get("closing_kernels", [default_closing]),
        "closing_kernels",
    )
    dilation_kernels = _validate_odd_kernels(
        ablation_cfg.get("dilation_kernels", [default_dilation]),
        "dilation_kernels",
    )

    raw_pre_blur_opts = ablation_cfg.get("pre_blur_options", [default_pre_blur])
    if not raw_pre_blur_opts:
        raise ValueError("ablation.pre_blur_options cannot be empty.")
    pre_blur_options = [bool(opt) for opt in raw_pre_blur_opts]

    variants = ablation_cfg.get("variants", [])
    if not variants:
        raise ValueError("ablation.variants cannot be empty.")

    grid: list[dict] = []
    seen_configs: set[tuple] = set()

    for variant in variants:
        vname = variant["name"]
        use_closing = bool(variant.get("closing", False))
        use_dilation = bool(variant.get("dilation", False))

        if variant.get("pre_blur") is None:
            pb_candidates = pre_blur_options
        else:
            pb_val = bool(variant["pre_blur"])
            if pb_val not in pre_blur_options:
                raise ValueError(
                    f"Variant '{vname}' uses pre_blur={pb_val}, which is not in "
                    f"ablation.pre_blur_options={pre_blur_options}."
                )
            pb_candidates = [pb_val]

        ck_candidates = closing_kernels if use_closing else [None]
        dk_candidates = dilation_kernels if use_dilation else [None]

        for ck, dk, pb in product(ck_candidates, dk_candidates, pb_candidates):
            dedup_key = (use_closing, ck, use_dilation, dk, pb)
            if dedup_key in seen_configs:
                continue
            seen_configs.add(dedup_key)

            grid.append({
                "variant": vname,
                "use_closing": use_closing,
                "closing_kernel": ck,
                "use_dilation": use_dilation,
                "dilation_kernel": dk,
                "use_pre_blur": pb,
            })

    return grid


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
    save_environment(run_dir)

    completed = load_completed_paths(run_dir)
    if completed:
        logger.info(f"Resuming: {len(completed)} images already completed")

    architecture = cfg["model"]["architecture"]
    model, target_layers = load_model(architecture, device)
    image_size = int(cfg["dataset"].get("image_size", 224))
    resize_size = cfg["dataset"].get("resize_size", None)
    preprocess = get_preprocess(image_size=image_size, resize_size=resize_size)

    try:
        lama_model = load_lama(device=device)
        logger.info("LaMa loaded successfully")
    except Exception as e:
        raise RuntimeError("LaMa initialization failed. Ablation experiment aborted.") from e

    dataset = build_imagenette_dataset(
        data_root, cfg["dataset"]["split"], cfg["dataset"]["n_images"], seed=cfg["experiment"]["seed"]
    )
    logger.info(f"Dataset: {len(dataset)} images | To process: {len(dataset) - len(completed)}")

    ablation_grid = build_ablation_grid(cfg)
    xai_method = cfg.get("xai", {}).get("methods", ["gradcam"])[0]
    fill_strategy = cfg.get("perturbation", {}).get("strategies", ["morph_lama"])[0]
    n_steps = int(cfg["evaluation"]["steps"])
    use_effective_ratio = bool(cfg["evaluation"].get("use_effective_mask_ratio", True))
    effective_ratio_type = cfg["evaluation"].get("effective_ratio_type", "mask")
    area_matched = bool(cfg["evaluation"].get("area_matched", True))
    max_area_error = float(cfg["evaluation"].get("max_area_error", 0.02))
    primary_axis = "mask" if use_effective_ratio else "nominal"

    morph_cfg = cfg.get("morph_lama", {})
    default_closing_kernel = int(morph_cfg.get("closing_kernel", 9))
    default_dilation_kernel = int(morph_cfg.get("dilation_kernel", 11))
    context_kernel = int(morph_cfg.get("context_kernel", default_closing_kernel))
    pre_blur_kernel = int(morph_cfg.get("pre_blur_kernel", 21))
    pre_blur_sigma = float(morph_cfg.get("pre_blur_sigma", 10.0))
    if context_kernel < 1 or context_kernel % 2 == 0:
        raise ValueError(f"morph_lama.context_kernel must be a positive odd integer, got {context_kernel}.")

    logger.info(f"Ablation grid: {len(ablation_grid)} configurations per image (context_kernel={context_kernel})")
    results_path = os.path.join(run_dir, "results.csv")

    for img_idx, (img_path, imagenet_cls, class_name) in enumerate(tqdm(dataset)):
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

            for item in ablation_grid:
                vname = item["variant"]
                use_closing = item["use_closing"]
                ck = item["closing_kernel"]
                use_dilation = item["use_dilation"]
                dk = item["dilation_kernel"]
                use_pre_blur = item["use_pre_blur"]

                variant_mask_cfg = {
                    "closing_kernel": ck if ck is not None else default_closing_kernel,
                    "dilation_kernel": dk if dk is not None else default_dilation_kernel,
                    "use_closing": use_closing,
                    "use_dilation": use_dilation,
                    "context_kernel": context_kernel,
                    "pre_blur": use_pre_blur,
                }
                mask_fn = make_mask_fn("morph_lama", variant_mask_cfg, area_matched=area_matched)

                base_metrics, curves = evaluate_image(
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
                    strategy=fill_strategy,
                    morph_cfg=variant_mask_cfg,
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
                        fill_strategy=fill_strategy,
                        insertion_baseline="blur",
                        n_steps=n_steps,
                        area_matched=area_matched,
                        use_effective_ratio=use_effective_ratio,
                        effective_ratio_type=effective_ratio_type,
                        metrics=metrics,
                        extra_fields={
                            "variant": vname,
                            "use_closing": use_closing,
                            "closing_kernel": ck,
                            "use_dilation": use_dilation,
                            "dilation_kernel": dk,
                            "use_pre_blur": use_pre_blur,
                            "context_kernel": context_kernel,
                        },
                    )
                )

            if len(image_results) != len(ablation_grid):
                raise RuntimeError(
                    f"Incomplete ablation results for {img_basename}: {len(image_results)}/{len(ablation_grid)}"
                )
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
    parser.add_argument("--data", default=os.environ.get("XAI_DATA_ROOT", "data/external/imagenette2-320"))
    parser.add_argument("--output", default=os.environ.get("XAI_OUTPUT_ROOT", "results"))
    parser.add_argument("--resume", default=None, help="Path to existing run_dir to resume")
    args = parser.parse_args()
    run(load_config(args.config), args.data, args.output, args.resume)


if __name__ == "__main__":
    main()