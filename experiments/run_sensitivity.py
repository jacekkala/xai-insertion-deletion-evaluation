"""
Sensitivity analysis: effect of dilation kernel sizes, n_steps, and sampling seeds.

Usage:
    python experiments/run_sensitivity.py --config configs/sensitivity.yaml
    XAI_DATA_ROOT=/drive/datasets/imagenette2-320 XAI_OUTPUT_ROOT=/drive/results python experiments/run_sensitivity.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
from tqdm import tqdm

from experiments.run_main import validate_resume_config
from src.xai_eval.datasets import build_imagenette_dataset, save_manifest
from src.xai_eval.evaluation.pipeline import (
    build_result_row,
    compute_extended_metrics,
    evaluate_image,
    make_mask_fn,
)
from src.xai_eval.models import get_confidence_batch, get_preprocess, load_model
from src.xai_eval.perturbation import blur, morph_lama
from src.xai_eval.preprocessing import load_image
from src.xai_eval.utils.config import load_config, save_config
from src.xai_eval.utils.failures import FailureTracker
from src.xai_eval.utils.io import (
    append_results_csv,
    load_completed_paths,
    make_run_dir,
    save_environment,
    update_checkpoint,
)
from src.xai_eval.utils.lama import load_lama
from src.xai_eval.utils.logging import setup_logger
from src.xai_eval.utils.seeds import set_all_seeds
from src.xai_eval.xai import gradcam, gradcam_pp, scorecam

XAI_REGISTRY: dict[str, Callable] = {
    "gradcam": gradcam.generate_saliency,
    "gradcam_pp": gradcam_pp.generate_saliency,
    "scorecam": scorecam.generate_saliency,
}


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

    Returns:
        [(img_path, imagenet_cls, class_name, [(seed, sample_idx), ...]), ...]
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


def run(
    cfg: dict,
    data_root: str,
    output_root: str = "results",
    resume_dir: str | None = None,
) -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    default_seed = int(cfg["experiment"]["seed"])
    set_all_seeds(default_seed)

    dilation_kernels, evaluation_steps, seeds = _validate_sensitivity_params(
        cfg["sensitivity"], default_seed
    )

    xai_method = cfg.get("xai", {}).get("methods", ["gradcam"])[0]
    if xai_method not in XAI_REGISTRY:
        raise ValueError(f"Unsupported XAI method: {xai_method}")

    fill_strategy = cfg.get("perturbation", {}).get("strategies", ["morph_lama"])[0]
    if fill_strategy != "morph_lama":
        raise ValueError(f"Sensitivity experiment supports only 'morph_lama', got '{fill_strategy}'.")

    effective_ratio_type = cfg["evaluation"].get("effective_ratio_type", "mask")
    if effective_ratio_type not in {"nominal", "mask", "changed"}:
        raise ValueError("evaluation.effective_ratio_type must be 'nominal', 'mask', or 'changed'.")

    morph_cfg = cfg.get("morph_lama", {})
    closing_kernel = int(morph_cfg.get("closing_kernel", 9))
    context_kernel = int(morph_cfg.get("context_kernel", closing_kernel))
    use_closing = bool(morph_cfg.get("use_closing", True))
    use_dilation = bool(morph_cfg.get("use_dilation", True))
    use_pre_blur = bool(morph_cfg.get("pre_blur", True))
    pre_blur_kernel = int(morph_cfg.get("pre_blur_kernel", 21))
    pre_blur_sigma = float(morph_cfg.get("pre_blur_sigma", 10.0))

    if context_kernel < 1 or context_kernel % 2 == 0:
        raise ValueError(f"morph_lama.context_kernel must be a positive odd integer, got {context_kernel}.")

    if resume_dir:
        run_dir = os.path.abspath(resume_dir)
        if not Path(run_dir).is_dir():
            raise FileNotFoundError(f"Resume directory does not exist: {run_dir}")
        validate_resume_config(cfg, run_dir)
    else:
        run_dir = make_run_dir(os.path.join(output_root, "sensitivity"), cfg["experiment"]["name"])

    logger = setup_logger("sensitivity", os.path.join(run_dir, "run.log"))
    if not resume_dir:
        save_config(cfg, os.path.join(run_dir, "config.yaml"))
    save_environment(run_dir)
    logger.info(f"Device: {device} | Run: {run_dir}")

    completed = load_completed_paths(run_dir)
    if completed:
        logger.info(f"Resuming: {len(completed)} images already completed.")

    architecture = cfg["model"]["architecture"]
    model, target_layers = load_model(architecture, device)
    image_size = int(cfg["dataset"].get("image_size", 224))
    resize_size = cfg["dataset"].get("resize_size", None)
    preprocess = get_preprocess(image_size=image_size, resize_size=resize_size)

    try:
        lama_model = load_lama(device=device)
        logger.info("LaMa loaded successfully.")
    except Exception as exc:
        raise RuntimeError("LaMa initialization failed. Sensitivity experiment aborted.") from exc

    sampling_plan = build_sampling_plan(
        data_root=data_root,
        split=cfg["dataset"]["split"],
        n_images=int(cfg["dataset"]["n_images"]),
        seeds=seeds,
    )
    save_manifest(
        [(img_path, cls_idx, cls_name) for img_path, cls_idx, cls_name, _ in sampling_plan],
        os.path.join(run_dir, "manifest.csv"),
    )

    use_effective_ratio = bool(cfg["evaluation"].get("use_effective_mask_ratio", True))
    area_matched = bool(cfg["evaluation"].get("area_matched", True))
    max_area_error = float(cfg["evaluation"].get("max_area_error", 0.02))
    primary_axis = "mask" if use_effective_ratio else "nominal"
    correct_only = bool(cfg["dataset"].get("correct_predictions_only", False))
    min_confidence = float(cfg["dataset"].get("min_confidence", 0.0))

    results_path = os.path.join(run_dir, "results.csv")
    failures_path = os.path.join(run_dir, "failures.csv")

    n_combos = len(dilation_kernels) * len(evaluation_steps)
    to_process = sum(os.path.basename(p) not in completed for p, _, _, _ in sampling_plan)
    logger.info(
        f"Seeds: {seeds} ({len(seeds)} samples x {cfg['dataset']['n_images']} images) | "
        f"Unique images: {len(sampling_plan)} | To process: {to_process} | "
        f"Hyperparam grid: {n_combos} combinations per unique image"
    )

    def get_confidence_for_images(images: list[np.ndarray], class_idx: int) -> np.ndarray:
        return get_confidence_batch(images, class_idx, model, preprocess, device)

    tracker = FailureTracker(total=to_process)
    total_rows = 0

    for unique_idx, (img_path, imagenet_cls, class_name, memberships) in enumerate(
        tqdm(sampling_plan, desc="Unique Images")
    ):
        img_basename = os.path.basename(img_path)
        if img_basename in completed:
            continue

        try:
            image_results: list[dict] = []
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
                logger.warning(f"Skipping {img_basename}: predicted class {pred_cls}, expected {imagenet_cls}.")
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

            sal_i = np.asarray(
                XAI_REGISTRY[xai_method](model, tensor_i, imagenet_cls, target_layers),
                dtype=np.float32,
            )
            bg = blur.perturb(rgb_i, np.full(rgb_i.shape[:2], 255, dtype=np.uint8))

            for dil_k in dilation_kernels:
                variant_mask_cfg = {
                    "closing_kernel": closing_kernel,
                    "dilation_kernel": dil_k,
                    "use_closing": use_closing,
                    "use_dilation": use_dilation,
                    "context_kernel": context_kernel,
                    "pre_blur": use_pre_blur,
                }
                mask_fn = make_mask_fn(fill_strategy, variant_mask_cfg, area_matched=area_matched)

                # Cache LaMa outputs per unique binary mask across overlapping n_steps grids.
                perturbed_cache: dict[bytes, np.ndarray] = {}

                def perturb_fn(im: np.ndarray, m: np.ndarray) -> np.ndarray:
                    key = m.tobytes()
                    if key not in perturbed_cache:
                        perturbed_cache[key] = morph_lama.perturb(
                            im,
                            m,
                            lama_model,
                            context_kernel=context_kernel,
                            pre_blur=use_pre_blur,
                            pre_blur_kernel=pre_blur_kernel,
                            pre_blur_sigma=pre_blur_sigma,
                        )
                    return perturbed_cache[key].copy()

                for n_steps in evaluation_steps:
                    base_metrics, curves = evaluate_image(
                        image=rgb_i,
                        saliency=sal_i,
                        perturb_fn=perturb_fn,
                        mask_fn=mask_fn,
                        get_confidence_fn=get_confidence_for_images,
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

                    for seed, sample_idx in memberships:
                        image_results.append(
                            build_result_row(
                                img_idx=unique_idx,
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
                                    "sample_idx": sample_idx,
                                    "seed": seed,
                                    "closing_kernel": closing_kernel,
                                    "dilation_kernel": dil_k,
                                    "context_kernel": context_kernel,
                                    "use_closing": use_closing,
                                    "use_dilation": use_dilation,
                                    "use_pre_blur": use_pre_blur,
                                },
                            )
                        )

                perturbed_cache.clear()

            expected_rows = n_combos * len(memberships)
            if len(image_results) != expected_rows:
                raise RuntimeError(
                    f"Incomplete sensitivity results for {img_basename}: {len(image_results)}/{expected_rows}"
                )

            append_results_csv(image_results, results_path)
            update_checkpoint(run_dir, [img_basename])
            completed.add(img_basename)
            total_rows += len(image_results)
            tracker.success()

        except Exception as exc:
            logger.exception(f"Failed to process unique_idx={unique_idx}, path={img_path}")
            append_results_csv(
                [
                    {
                        "img_idx": unique_idx,
                        "img_path": img_basename,
                        "source_path": img_path,
                        "class_name": class_name,
                        "imagenet_cls": imagenet_cls,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                ],
                failures_path,
            )
            tracker.failure()

        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    tracker.finalize()
    logger.info(f"Done. {total_rows} new rows -> {results_path}")
    return results_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sensitivity analysis over kernel sizes, steps, and seeds.")
    parser.add_argument("--config", default="configs/sensitivity.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--data",
        default=os.environ.get("XAI_DATA_ROOT", "data/external/imagenette2-320"),
        help="Imagenette dataset root.",
    )
    parser.add_argument(
        "--output",
        default=os.environ.get("XAI_OUTPUT_ROOT", "results"),
        help="Root directory for experiment results.",
    )
    parser.add_argument("--resume", default=None, help="Path to existing run_dir to resume.")
    args = parser.parse_args()

    run(
        cfg=load_config(args.config),
        data_root=args.data,
        output_root=args.output,
        resume_dir=args.resume,
    )


if __name__ == "__main__":
    main()