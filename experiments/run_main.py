"""
Main experiment:
- frozen Imagenette manifest (with dynamic sampling fallback),
- ResNet50 / EfficientNet-B0,
- GradCAM / GradCAM++ / ScoreCAM,
- zeros / blur / raw LaMa / Morph+LaMa deletion strategies,
- shared insertion baseline,
- multi-axis AUC metrics, residual confidence, and OOD distance,
- crash-safe per-image checkpointing.

Usage:
    python experiments/run_main.py --config configs/main_experiment.yaml
    XAI_DATA_ROOT=/drive/datasets/imagenette2-320 XAI_OUTPUT_ROOT=/drive/results python experiments/run_main.py

Resume:
    python experiments/run_main.py --config configs/main_experiment.yaml --resume /path/to/run_dir
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.xai_eval.datasets import build_imagenette_dataset, load_manifest, save_manifest
from src.xai_eval.evaluation.ood import build_ood_scorer, ood_curve_metrics
from src.xai_eval.evaluation.pipeline import (
    build_result_row,
    compute_extended_metrics,
    evaluate_image,
    make_mask_fn,
)
from src.xai_eval.evaluation.residual_information import residual_confidence
from src.xai_eval.models import get_confidence_batch, get_preprocess, load_model
from src.xai_eval.perturbation import blur, lama, morph_lama, zeros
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

SUPPORTED_STRATEGIES = {"zeros", "blur", "raw_lama", "morph_lama"}
LAMA_STRATEGIES = {"raw_lama", "morph_lama"}


def validate_config(cfg: dict) -> None:
    """Validate critical configuration fields before starting an experiment."""
    required_sections = [
        "experiment",
        "dataset",
        "model",
        "xai",
        "perturbation",
        "evaluation",
        "metrics",
    ]
    missing_sections = [sec for sec in required_sections if sec not in cfg]
    if missing_sections:
        raise ValueError(f"Missing required configuration sections: {', '.join(missing_sections)}")

    xai_methods = cfg["xai"].get("methods", [])
    if not xai_methods:
        raise ValueError("At least one XAI method must be configured.")
    unknown_xai = sorted(set(xai_methods) - set(XAI_REGISTRY))
    if unknown_xai:
        raise ValueError(f"Unsupported XAI methods: {', '.join(unknown_xai)}")

    strategies = cfg["perturbation"].get("strategies", [])
    if not strategies:
        raise ValueError("At least one perturbation strategy must be configured.")
    unknown_strategies = sorted(set(strategies) - SUPPORTED_STRATEGIES)
    if unknown_strategies:
        raise ValueError(f"Unsupported perturbation strategies: {', '.join(unknown_strategies)}")

    n_steps = int(cfg["evaluation"].get("steps", 21))
    if n_steps < 2:
        raise ValueError("evaluation.steps must be at least 2.")

    effective_ratio_type = cfg["evaluation"].get("effective_ratio_type", "mask")
    if effective_ratio_type not in {"nominal", "mask", "changed"}:
        raise ValueError("evaluation.effective_ratio_type must be 'nominal', 'mask', or 'changed'.")

    insertion_baseline = cfg.get("insertion", {}).get("baseline", "blur")
    if insertion_baseline not in {"zeros", "blur"}:
        raise ValueError("insertion.baseline must be either 'zeros' or 'blur'.")

    if "morph_lama" in strategies:
        morph_cfg = cfg.get("morph_lama", {})
        context_kernel = int(morph_cfg.get("context_kernel", morph_cfg.get("closing_kernel", 9)))
        if context_kernel < 1 or context_kernel % 2 == 0:
            raise ValueError(f"morph_lama.context_kernel must be a positive odd integer, got {context_kernel}.")


def initialize_lama(strategies: list[str], device: torch.device, logger):
    """Initialize LaMa only when needed and abort immediately on failure."""
    if not any(strategy in LAMA_STRATEGIES for strategy in strategies):
        logger.info("LaMa is not required by the configured strategies.")
        return None

    try:
        lama_model = load_lama(device=device)
        logger.info("LaMa loaded successfully.")
        return lama_model
    except Exception as exc:
        raise RuntimeError(
            "LaMa is required by the configured perturbation strategies but failed to initialize. "
            "The experiment was aborted to prevent silent fallback to another perturbation method."
        ) from exc


def load_experiment_dataset(cfg: dict, data_root: str, run_dir: str, logger):
    """Load a frozen manifest when configured, falling back to stratified sampling."""
    dataset_cfg = cfg["dataset"]
    manifest_path = dataset_cfg.get("manifest")

    if manifest_path:
        resolved_manifest = os.path.abspath(os.path.expanduser(os.path.expandvars(manifest_path)))
        if not os.path.isfile(resolved_manifest):
            raise FileNotFoundError(f"Configured dataset manifest does not exist: {resolved_manifest}")

        dataset = load_manifest(resolved_manifest)
        logger.info(f"Loaded frozen manifest: {resolved_manifest} ({len(dataset)} images)")
        save_manifest(dataset, os.path.join(run_dir, "manifest.csv"))
        return dataset

    logger.warning(
        "No dataset manifest was configured. Selecting dataset dynamically. "
        "Use a frozen manifest for final research runs."
    )
    dataset = build_imagenette_dataset(
        data_root,
        dataset_cfg["split"],
        dataset_cfg["n_images"],
        seed=cfg["experiment"]["seed"],
    )
    save_manifest(dataset, os.path.join(run_dir, "manifest.csv"))
    return dataset


def make_insertion_background(image: np.ndarray, baseline: str) -> np.ndarray:
    """Create a shared insertion baseline image."""
    if baseline == "zeros":
        return np.zeros_like(image)
    if baseline == "blur":
        full_mask = np.full(image.shape[:2], 255, dtype=np.uint8)
        return blur.perturb(image, full_mask)
    raise ValueError(f"Unsupported insertion baseline: {baseline}")


def find_score_at_ratio(
    scores: np.ndarray,
    ratios: np.ndarray,
    target_ratio: float,
) -> tuple[float, float]:
    """Return (score, actual_ratio) at the curve step closest to target_ratio."""
    scores_arr = np.asarray(scores, dtype=float)
    ratios_arr = np.asarray(ratios, dtype=float)

    if scores_arr.size == 0:
        raise ValueError("Cannot find residual confidence for an empty score curve.")
    if scores_arr.size != ratios_arr.size:
        raise ValueError("Scores and ratios must have the same number of elements.")

    idx = int(np.argmin(np.abs(ratios_arr - float(target_ratio))))
    return float(scores_arr[idx]), float(ratios_arr[idx])


def normalize_path_key(path: str) -> str:
    """Use the file basename as the checkpoint key."""
    return os.path.basename(path)


def validate_resume_config(cfg: dict, run_dir: str) -> None:
    """Prevent resuming an experiment with a modified configuration."""
    config_path = Path(run_dir) / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Cannot resume: original configuration not found: {config_path}")
    with open(config_path, encoding="utf-8") as f:
        original_cfg = yaml.safe_load(f)
    if original_cfg != cfg:
        raise ValueError("Cannot resume experiment: configuration differs from the original run.")


def run(
    cfg: dict,
    data_root: str,
    output_root: str = "results",
    resume_dir: str | None = None,
) -> str:
    validate_config(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(cfg["experiment"]["seed"])
    set_all_seeds(seed)

    if resume_dir:
        run_dir = os.path.abspath(resume_dir)
        if not Path(run_dir).is_dir():
            raise FileNotFoundError(f"Resume directory does not exist: {run_dir}")
        validate_resume_config(cfg, run_dir)
    else:
        run_dir = make_run_dir(os.path.join(output_root, "main"), cfg["experiment"]["name"])

    logger = setup_logger("main", os.path.join(run_dir, "run.log"))
    if not resume_dir:
        save_config(cfg, os.path.join(run_dir, "config.yaml"))
    save_environment(run_dir)

    logger.info(f"Device: {device} | Run: {run_dir}")
    if not torch.cuda.is_available():
        logger.warning(
            "CUDA is not available. The experiment will run on CPU and may be very slow, "
            "especially for LaMa and ScoreCAM."
        )

    completed = load_completed_paths(run_dir)
    if completed:
        logger.info(f"Resuming: {len(completed)} images already completed.")

    architecture = cfg["model"]["architecture"]
    model, target_layers = load_model(architecture, device)
    image_size = int(cfg["dataset"].get("image_size", 224))
    resize_size = cfg["dataset"].get("resize_size", None)
    preprocess = get_preprocess(image_size=image_size, resize_size=resize_size)
    logger.info(f"Model loaded: {architecture}")

    strategies = list(cfg["perturbation"]["strategies"])
    xai_methods = list(cfg["xai"]["methods"])
    lama_model = initialize_lama(strategies, device, logger)

    dataset = load_experiment_dataset(cfg=cfg, data_root=data_root, run_dir=run_dir, logger=logger)
    to_process = sum(normalize_path_key(img_path) not in completed for img_path, _, _ in dataset)
    logger.info(f"Dataset: {len(dataset)} images | To process: {to_process}")

    n_steps = int(cfg["evaluation"].get("steps", 21))
    use_effective_ratio = bool(cfg["evaluation"].get("use_effective_mask_ratio", True))
    effective_ratio_type = cfg["evaluation"].get("effective_ratio_type", "mask")
    area_matched = bool(cfg["evaluation"].get("area_matched", True))
    max_area_error = float(cfg["evaluation"].get("max_area_error", 0.02))
    primary_axis = "mask" if use_effective_ratio else "nominal"
    insertion_baseline = cfg.get("insertion", {}).get("baseline", "blur")

    metrics_cfg = cfg.get("metrics", {})
    morph_cfg = cfg.get("morph_lama", {})
    correct_only = bool(cfg["dataset"].get("correct_predictions_only", False))
    min_confidence = float(cfg["dataset"].get("min_confidence", 0.0))

    ood_scorer = None
    if metrics_cfg.get("ood", False) and to_process > 0:
        ood_scorer = build_ood_scorer(cfg, model, preprocess, device, data_root, output_root, logger)

    residual_targets = [
        float(val) for val in cfg.get("residual_confidence", {}).get("ratios", [0.20, 0.40, 0.60])
    ]

    results_path = os.path.join(run_dir, "results.csv")
    failures_path = os.path.join(run_dir, "failures.csv")

    def perturb_dispatch(strategy: str, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if strategy == "zeros":
            return zeros.perturb(image, mask)
        if strategy == "blur":
            return blur.perturb(image, mask)
        if strategy == "raw_lama":
            if lama_model is None:
                raise RuntimeError("raw_lama was requested, but LaMa was not initialized.")
            return lama.perturb(image, mask, lama_model)
        if strategy == "morph_lama":
            if lama_model is None:
                raise RuntimeError("morph_lama was requested, but LaMa was not initialized.")
            return morph_lama.perturb(
                image,
                mask,
                lama_model,
                context_kernel=morph_cfg.get("context_kernel", morph_cfg.get("closing_kernel", 9)),
                pre_blur=morph_cfg.get("pre_blur", True),
                pre_blur_kernel=morph_cfg.get("pre_blur_kernel", 21),
                pre_blur_sigma=morph_cfg.get("pre_blur_sigma", 10.0),
            )
        raise ValueError(f"Unknown perturbation strategy: {strategy}")

    def get_confidence_for_images(images: list[np.ndarray], class_idx: int) -> np.ndarray:
        return get_confidence_batch(images, class_idx, model, preprocess, device)

    tracker = FailureTracker(total=to_process)
    successful_images = 0
    failed_images = 0
    skipped_images = 0

    progress = tqdm(enumerate(dataset), total=len(dataset), desc="Images")
    for img_idx, (img_path, imagenet_cls, class_name) in progress:
        image_key = normalize_path_key(img_path)
        if image_key in completed:
            continue

        image_results: list[dict] = []
        try:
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
                logger.warning(f"Skipping {image_key}: predicted class {pred_cls}, expected {imagenet_cls}.")
                update_checkpoint(run_dir, [image_key])
                completed.add(image_key)
                skipped_images += 1
                continue

            if orig_conf < min_confidence:
                logger.warning(
                    f"Skipping {image_key}: confidence {orig_conf:.6f} is below {min_confidence:.6f}."
                )
                update_checkpoint(run_dir, [image_key])
                completed.add(image_key)
                skipped_images += 1
                continue

            insertion_background = make_insertion_background(rgb_i, insertion_baseline)

            for xai_name in xai_methods:
                sal_i = np.asarray(
                    XAI_REGISTRY[xai_name](model, tensor_i, imagenet_cls, target_layers),
                    dtype=np.float32,
                )
                if sal_i.shape != rgb_i.shape[:2]:
                    raise ValueError(
                        f"Saliency shape {sal_i.shape} does not match image shape {rgb_i.shape[:2]} for {image_key}."
                    )
                if not np.isfinite(sal_i).all():
                    raise ValueError(f"Saliency map contains NaN or Inf for {image_key}, method={xai_name}.")

                for strategy in strategies:
                    mask_fn = make_mask_fn(strategy, morph_cfg, area_matched=area_matched)
                    perturb_fn = lambda img, m, sel=strategy: perturb_dispatch(sel, img, m)

                    base_metrics, curves = evaluate_image(
                        image=rgb_i,
                        saliency=sal_i,
                        perturb_fn=perturb_fn,
                        mask_fn=mask_fn,
                        get_confidence_fn=get_confidence_for_images,
                        class_idx=imagenet_cls,
                        n_steps=n_steps,
                        insertion_background=insertion_background,
                        axis=primary_axis,
                        max_area_error=max_area_error,
                        ood_fn=ood_scorer,
                    )

                    metrics = compute_extended_metrics(
                        curves,
                        base_metrics,
                        saliency=sal_i,
                        mask_fn=mask_fn,
                        strategy=strategy,
                        morph_cfg=morph_cfg,
                        use_effective_ratio=use_effective_ratio,
                        effective_ratio_type=effective_ratio_type,
                    )

                    nominal_ratios = np.asarray(curves["nominal_ratios"], dtype=float)
                    deletion_mask_ratios = np.asarray(curves["deletion_mask_ratios"], dtype=float)
                    deletion_changed_ratios = np.asarray(curves["deletion_changed_ratios"], dtype=float)
                    insertion_ratios = np.asarray(curves["insertion_ratios"], dtype=float)
                    deletion_scores = np.asarray(curves["deletion_scores"], dtype=float)
                    insertion_scores = np.asarray(curves["insertion_scores"], dtype=float)

                    if ood_scorer is not None:
                        metrics.update(
                            ood_curve_metrics(
                                curves["deletion_ood"],
                                deletion_mask_ratios,
                                ood_scorer.reference,
                            )
                        )

                    if metrics_cfg.get("residual_confidence", False):
                        if use_effective_ratio and effective_ratio_type == "changed":
                            deletion_x = deletion_changed_ratios
                        elif use_effective_ratio:
                            deletion_x = deletion_mask_ratios
                        else:
                            deletion_x = nominal_ratios

                        for target_ratio in residual_targets:
                            post_conf, actual_ratio = find_score_at_ratio(
                                scores=deletion_scores,
                                ratios=deletion_x,
                                target_ratio=target_ratio,
                            )
                            suffix = str(int(round(target_ratio * 100)))
                            metrics[f"residual_conf_{suffix}"] = residual_confidence(orig_conf, post_conf)
                            metrics[f"residual_actual_ratio_{suffix}"] = actual_ratio
                            metrics[f"deletion_conf_{suffix}"] = post_conf

                    curve_fields = {
                        "nominal_ratios": json.dumps(nominal_ratios.tolist()),
                        "deletion_mask_ratios": json.dumps(deletion_mask_ratios.tolist()),
                        "deletion_changed_ratios": json.dumps(deletion_changed_ratios.tolist()),
                        "insertion_ratios": json.dumps(insertion_ratios.tolist()),
                        "deletion_scores": json.dumps(deletion_scores.tolist()),
                        "insertion_scores": json.dumps(insertion_scores.tolist()),
                        "deletion_ood": json.dumps(
                            {k: v.tolist() for k, v in curves["deletion_ood"].items()}
                            if "deletion_ood" in curves
                            else {}
                        ),
                    }

                    image_results.append(
                        build_result_row(
                            img_idx=img_idx,
                            img_path=image_key,
                            source_path=img_path,
                            class_name=class_name,
                            imagenet_cls=imagenet_cls,
                            pred_cls=pred_cls,
                            is_correct=is_correct,
                            orig_conf=orig_conf,
                            architecture=architecture,
                            xai_method=xai_name,
                            fill_strategy=strategy,
                            insertion_baseline=insertion_baseline,
                            n_steps=n_steps,
                            area_matched=area_matched,
                            use_effective_ratio=use_effective_ratio,
                            effective_ratio_type=effective_ratio_type,
                            metrics=metrics,
                            extra_fields=curve_fields,
                        )
                    )

            expected_rows = len(xai_methods) * len(strategies)
            if len(image_results) != expected_rows:
                raise RuntimeError(
                    f"Incomplete image result for {image_key}: generated {len(image_results)} rows, expected {expected_rows}."
                )

            # Save results before updating checkpoint so interrupted runs remain crash-safe.
            append_results_csv(image_results, results_path)
            update_checkpoint(run_dir, [image_key])
            completed.add(image_key)
            successful_images += 1
            tracker.success()

            progress.set_postfix(
                completed=successful_images,
                skipped=skipped_images,
                failed=failed_images,
            )

        except Exception as exc:
            failed_images += 1
            logger.exception(f"Failed image: img_idx={img_idx}, path={img_path}, error={exc}")
            append_results_csv(
                [
                    {
                        "img_idx": img_idx,
                        "img_path": image_key,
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
    logger.info(f"Done -> {results_path}")
    logger.info(
        f"Successful images: {successful_images} | Skipped images: {skipped_images} | Failed images: {failed_images}"
    )
    if failed_images:
        logger.warning(
            f"{failed_images} image(s) failed and were not marked as completed. See: {failures_path}"
        )

    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the main XAI insertion/deletion experiment.")
    parser.add_argument("--config", default="configs/main_experiment.yaml", help="Path to YAML config.")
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
    parser.add_argument("--resume", default=None, help="Path to an existing run directory to resume.")
    args = parser.parse_args()

    run(
        cfg=load_config(args.config),
        data_root=args.data,
        output_root=args.output,
        resume_dir=args.resume,
    )


if __name__ == "__main__":
    main()