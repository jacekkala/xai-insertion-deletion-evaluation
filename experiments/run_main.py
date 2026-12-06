"""
Main experiment:
- frozen Imagenette manifest,
- ResNet50 / EfficientNet-B0,
- GradCAM / GradCAM++ / ScoreCAM,
- zeros / blur / raw LaMa / Morph+LaMa deletion strategies,
- shared insertion baseline,
- AUC based on nominal or effective perturbation ratios,
- residual confidence,
- crash-safe per-image checkpointing.

Usage:
    python experiments/run_main.py \
        --config configs/main_experiment.yaml

    XAI_DATA_ROOT=/drive/datasets/imagenette2-160 \
    XAI_OUTPUT_ROOT=/drive/results \
    python experiments/run_main.py \
        --config configs/main_experiment.yaml

Resume:
    python experiments/run_main.py \
        --config configs/main_experiment.yaml \
        --resume /path/to/existing/run_directory
"""

from __future__ import annotations

import argparse
import json
import yaml
import os
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    ),
)

import numpy as np
import torch
from tqdm import tqdm

from src.xai_eval.utils.config import load_config, save_config
from src.xai_eval.utils.seeds import set_all_seeds
from src.xai_eval.utils.io import (
    make_run_dir,
    save_environment,
    append_results_csv,
    load_completed_paths,
    update_checkpoint,
)
from src.xai_eval.utils.logging import setup_logger

from src.xai_eval.models import (
    load_model,
    get_preprocess,
    get_confidence,
    get_confidence_batch,
)
from src.xai_eval.preprocessing import load_image
from src.xai_eval.datasets import (
    build_imagenette_dataset,
    load_manifest,
    save_manifest,
)

from src.xai_eval.xai import (
    gradcam,
    gradcam_pp,
    scorecam,
)

from src.xai_eval.perturbation import masks as mask_utils
from src.xai_eval.perturbation import (
    zeros,
    blur,
    lama,
    morph_lama,
)

from src.xai_eval.evaluation.metrics import compute_all_metrics, compute_multi_axis_metrics
from src.xai_eval.evaluation.insertion_deletion import compute_curves
from src.xai_eval.evaluation.residual_information import (
    residual_confidence,
)
from src.xai_eval.evaluation.ood import build_ood_scorer, ood_curve_metrics
from src.xai_eval.utils.lama import load_lama


XAI_REGISTRY: dict[str, Callable] = {
    "gradcam": gradcam.generate_saliency,
    "gradcam_pp": gradcam_pp.generate_saliency,
    "scorecam": scorecam.generate_saliency,
}

SUPPORTED_STRATEGIES = {
    "zeros",
    "blur",
    "raw_lama",
    "morph_lama",
}

LAMA_STRATEGIES = {
    "raw_lama",
    "morph_lama",
}


def validate_config(cfg: dict) -> None:
    """
    Validate the most important configuration fields before starting
    an expensive experiment.
    """
    required_sections = [
        "experiment",
        "dataset",
        "model",
        "xai",
        "perturbation",
        "evaluation",
        "metrics",
    ]

    missing_sections = [
        section
        for section in required_sections
        if section not in cfg
    ]

    if missing_sections:
        raise ValueError(
            "Missing required configuration sections: "
            + ", ".join(missing_sections)
        )

    xai_methods = cfg["xai"].get("methods", [])

    if not xai_methods:
        raise ValueError(
            "At least one XAI method must be configured."
        )

    unknown_xai_methods = sorted(
        set(xai_methods) - set(XAI_REGISTRY)
    )

    if unknown_xai_methods:
        raise ValueError(
            "Unsupported XAI methods: "
            + ", ".join(unknown_xai_methods)
        )

    strategies = cfg["perturbation"].get("strategies", [])

    if not strategies:
        raise ValueError(
            "At least one perturbation strategy must be configured."
        )

    unknown_strategies = sorted(
        set(strategies) - SUPPORTED_STRATEGIES
    )

    if unknown_strategies:
        raise ValueError(
            "Unsupported perturbation strategies: "
            + ", ".join(unknown_strategies)
        )

    n_steps = int(cfg["evaluation"].get("steps", 21))

    if n_steps < 2:
        raise ValueError(
            "evaluation.steps must be at least 2."
        )

    insertion_baseline = (
        cfg.get("insertion", {})
        .get("baseline", "blur")
    )

    if insertion_baseline not in {"zeros", "blur"}:
        raise ValueError(
            "insertion.baseline must be either 'zeros' or 'blur'."
        )


def initialize_lama(
    strategies: list[str],
    device: torch.device,
    logger,
):
    """
    Initialize LaMa only if a configured strategy requires it.

    Initialization failure aborts the experiment. There is deliberately
    no fallback from LaMa to Gaussian blur because that would mix
    experimental conditions.
    """
    lama_required = any(
        strategy in LAMA_STRATEGIES
        for strategy in strategies
    )

    if not lama_required:
        logger.info(
            "LaMa is not required by the configured strategies."
        )
        return None

    try:
        lama_model = load_lama(device=device)
        logger.info("LaMa loaded successfully.")
        return lama_model

    except Exception as exc:
        raise RuntimeError(
            "LaMa is required by the configured perturbation "
            "strategies but failed to initialize. "
            "The experiment was aborted to prevent silent "
            "fallback to another perturbation method."
        ) from exc


def load_experiment_dataset(
    cfg: dict,
    data_root: str,
    run_dir: str,
    logger,
):
    """
    Load a frozen manifest when configured.

    A dynamically selected dataset remains available as a fallback for
    pilot/debugging runs, but the main experiment should use a manifest.
    """
    dataset_cfg = cfg["dataset"]
    manifest_path = dataset_cfg.get("manifest")

    if manifest_path:
        manifest_path = os.path.abspath(
            os.path.expanduser(
                os.path.expandvars(manifest_path)
            )
        )

        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(
                f"Configured dataset manifest does not exist: "
                f"{manifest_path}"
            )

        dataset = load_manifest(manifest_path)

        logger.info(
            f"Loaded frozen manifest: {manifest_path} "
            f"({len(dataset)} images)"
        )

        # Save a copy in the run directory so that the exact run input
        # remains available even if the repository manifest changes later.
        save_manifest(
            dataset,
            os.path.join(run_dir, "manifest.csv"),
        )

        return dataset

    logger.warning(
        "No dataset manifest was configured. "
        "The dataset will be selected dynamically. "
        "Use a frozen manifest for final research runs."
    )

    dataset = build_imagenette_dataset(data_root, cfg["dataset"]["split"], cfg["dataset"]["n_images"], seed=cfg["experiment"]["seed"])

    save_manifest(
        dataset,
        os.path.join(run_dir, "manifest.csv"),
    )

    return dataset


def make_insertion_background(
    image: np.ndarray,
    baseline: str,
) -> np.ndarray:
    """
    Create a shared insertion baseline.

    The same insertion baseline is used for every deletion strategy.
    Therefore raw LaMa and Morph+LaMa are evaluated primarily as
    deletion operators and are not presented as separate insertion
    methods.
    """
    if baseline == "zeros":
        return np.zeros_like(image)

    if baseline == "blur":
        full_mask = np.full(
            image.shape[:2],
            255,
            dtype=np.uint8,
        )

        return blur.perturb(
            image,
            full_mask,
        )

    raise ValueError(
        f"Unsupported insertion baseline: {baseline}"
    )


def find_score_at_ratio(
    scores: np.ndarray,
    ratios: np.ndarray,
    target_ratio: float,
) -> tuple[float, float]:
    """
    Return the score at the available perturbation ratio nearest to the
    requested target.

    Returns:
        score, actual_ratio_used
    """
    scores_array = np.asarray(scores, dtype=float)
    ratios_array = np.asarray(ratios, dtype=float)

    if scores_array.size == 0:
        raise ValueError(
            "Cannot find residual confidence for an empty score curve."
        )

    if scores_array.size != ratios_array.size:
        raise ValueError(
            "Scores and ratios must have the same number of elements."
        )

    idx = int(
        np.argmin(
            np.abs(ratios_array - float(target_ratio))
        )
    )

    return (
        float(scores_array[idx]),
        float(ratios_array[idx]),
    )


def normalize_path_key(path: str) -> str:
    """
    Use the file name as the checkpoint key.

    Imagenette file names are normally unique. If another dataset can
    contain duplicate file names in different directories, change this
    function to return a relative dataset path instead.
    """
    return os.path.basename(path)


def validate_resume_config(cfg: dict, run_dir: str) -> None:
    """Prevent resuming an experiment with a different configuration."""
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

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    seed = int(cfg["experiment"]["seed"])
    set_all_seeds(seed)

    if resume_dir:
        run_dir = os.path.abspath(resume_dir)

        if not Path(run_dir).is_dir():
            raise FileNotFoundError(
                f"Resume directory does not exist: {run_dir}"
            )

        validate_resume_config(cfg, run_dir)

    else:
        run_dir = make_run_dir(
            os.path.join(output_root, "main"),
            cfg["experiment"]["name"],
        )

    # Initialize logger for both new and resumed runs.
    logger = setup_logger(
        "main",
        os.path.join(run_dir, "run.log"),
    )

    if not resume_dir:
        save_config(
            cfg,
            os.path.join(run_dir, "config.yaml"),
        )

    save_environment(run_dir)

    logger.info(
        f"Device: {device} | Run: {run_dir}"
    )

    if not torch.cuda.is_available():
        logger.warning(
            "CUDA is not available. "
            "The experiment will run on CPU and may be very slow, "
            "especially for LaMa and ScoreCAM."
        )

    completed = load_completed_paths(run_dir)

    if completed:
        logger.info(
            f"Resuming: {len(completed)} images "
            f"already completed."
        )

    architecture = cfg["model"]["architecture"]

    model, target_layers = load_model(
        architecture,
        device,
    )

    preprocess = get_preprocess()

    logger.info(
        f"Model loaded: {architecture}"
    )

    strategies = list(
        cfg["perturbation"]["strategies"]
    )

    xai_methods = list(
        cfg["xai"]["methods"]
    )

    lama_model = initialize_lama(
        strategies,
        device,
        logger,
    )

    dataset = load_experiment_dataset(
        cfg=cfg,
        data_root=data_root,
        run_dir=run_dir,
        logger=logger,
    )

    to_process = sum(
        normalize_path_key(img_path) not in completed
        for img_path, _, _ in dataset
    )

    logger.info(
        f"Dataset: {len(dataset)} images | "
        f"To process: {to_process}"
    )

    n_steps = int(
        cfg["evaluation"].get("steps", 21)
    )

    use_effective_ratio = bool(
        cfg["evaluation"].get(
            "use_effective_mask_ratio",
            True,
        )
    )

    # "changed" measures pixels actually modified in the final output.
    # Morph+LaMa context pre-blur affects LaMa input only, not the final
    # image outside the inpainting mask.
    effective_ratio_type = cfg["evaluation"].get("effective_ratio_type", "changed")


    if effective_ratio_type not in {"mask", "changed"}:
        raise ValueError(
            "evaluation.effective_ratio_type must be "
            "'mask' or 'changed'."
        )

    insertion_baseline = (
        cfg.get("insertion", {})
        .get("baseline", "blur")
    )

    lambda_value = float(
        cfg.get("spfs", {}).get("lambda", 1.0)
    )

    metrics_cfg = cfg.get("metrics", {})
    morph_cfg = cfg.get("morph_lama", {})
    
    ood_scorer = None
    if metrics_cfg.get("ood", False):
        ood_scorer = build_ood_scorer(cfg, model, preprocess, device, data_root, output_root, logger)

    residual_targets = (
        cfg.get("residual_confidence", {})
        .get("ratios", [0.20, 0.40, 0.60])
    )

    residual_targets = [
        float(value)
        for value in residual_targets
    ]

    results_path = os.path.join(
        run_dir,
        "results.csv",
    )

    failures_path = os.path.join(
        run_dir,
        "failures.csv",
    )

    def perturb_dispatch(
        strategy: str,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Apply the selected deletion perturbation.

        No LaMa strategy is allowed to fall back silently to blur.
        The lama.py and morph_lama.py modules should raise an exception
        if inpainting fails.
        """
        if strategy == "zeros":
            return zeros.perturb(
                image,
                mask,
            )

        if strategy == "blur":
            return blur.perturb(
                image,
                mask,
            )

        if strategy == "raw_lama":
            if lama_model is None:
                raise RuntimeError(
                    "raw_lama was requested, but LaMa "
                    "was not initialized."
                )

            return lama.perturb(
                image,
                mask,
                lama_model,
            )

        if strategy == "morph_lama":
            if lama_model is None:
                raise RuntimeError(
                    "morph_lama was requested, but LaMa "
                    "was not initialized."
                )

            return morph_lama.perturb(
                image,
                mask,
                lama_model,
                context_kernel=morph_cfg.get(
                    "context_kernel",
                    morph_cfg.get(
                        "closing_kernel",
                        9,
                    ),
                ),
                pre_blur=morph_cfg.get(
                    "pre_blur",
                    True,
                ),
            )

        raise ValueError(
            f"Unknown perturbation strategy: {strategy}"
        )

    def mask_dispatch(
        strategy: str,
        saliency: np.ndarray,
        ratio: float,
    ) -> np.ndarray:
        """
        Create the deletion mask for the selected strategy.
        """
        if strategy == "morph_lama":
            return mask_utils.prepare_morph_mask(
                saliency,
                ratio,
                closing_kernel=morph_cfg.get(
                    "closing_kernel",
                    9,
                ),
                dilation_kernel=morph_cfg.get(
                    "dilation_kernel",
                    11,
                ),
                use_closing=morph_cfg.get(
                    "use_closing",
                    True,
                ),
                use_dilation=morph_cfg.get(
                    "use_dilation",
                    True,
                ),
            )

        return mask_utils.create_top_ratio_mask(
            saliency,
            ratio,
        )

    progress = tqdm(
        enumerate(dataset),
        total=len(dataset),
        desc="Images",
    )

    successful_images = 0
    failed_images = 0
    skipped_images = 0

    for img_idx, (
        img_path,
        imagenet_cls,
        class_name,
    ) in progress:
        image_key = normalize_path_key(img_path)

        if image_key in completed:
            continue

        image_results: list[dict] = []

        try:
            _, rgb_i, _, tensor_i = load_image(
                img_path,
                preprocess=preprocess,
                device=device,
            )

            with torch.no_grad():
                logits = model(tensor_i)
                probs = torch.softmax(logits, dim=1)
                pred_cls = int(logits.argmax(dim=1).item())
                orig_conf = float(probs[0, imagenet_cls].item())

            is_correct = pred_cls == imagenet_cls

            correct_only = bool(
                cfg["dataset"].get(
                    "correct_predictions_only",
                    False,
                )
            )

            min_confidence = float(
                cfg["dataset"].get(
                    "min_confidence",
                    0.0,
                )
            )

            if correct_only and not is_correct:
                logger.warning(
                    f"Skipping {image_key}: "
                    f"predicted class {pred_cls}, "
                    f"expected {imagenet_cls}."
                )

                # The image is intentionally excluded according to the
                # configuration, so recording that decision prevents it
                # from being checked repeatedly after resume.
                update_checkpoint(
                    run_dir,
                    [image_key],
                )

                completed.add(image_key)
                skipped_images += 1

                continue

            if orig_conf < min_confidence:
                logger.warning(
                    f"Skipping {image_key}: confidence "
                    f"{orig_conf:.6f} is below "
                    f"{min_confidence:.6f}."
                )

                update_checkpoint(
                    run_dir,
                    [image_key],
                )

                completed.add(image_key)
                skipped_images += 1

                continue

            insertion_background = make_insertion_background(
                rgb_i,
                insertion_baseline,
            )

            def get_confidence_for_images(
                images: list[np.ndarray],
                class_idx: int,
            ) -> np.ndarray:
                return get_confidence_batch(
                    images,
                    class_idx,
                    model,
                    preprocess,
                    device,
                )

            for xai_name in xai_methods:
                saliency_fn = XAI_REGISTRY[xai_name]

                sal_i = saliency_fn(
                    model,
                    tensor_i,
                    imagenet_cls,
                    target_layers,
                )

                sal_i = np.asarray(
                    sal_i,
                    dtype=np.float32,
                )

                if sal_i.shape != rgb_i.shape[:2]:
                    raise ValueError(
                        f"Saliency shape {sal_i.shape} "
                        f"does not match image shape "
                        f"{rgb_i.shape[:2]} for {image_key}."
                    )

                if not np.isfinite(sal_i).all():
                    raise ValueError(
                        f"Saliency map contains NaN or infinite "
                        f"values for {image_key}, method={xai_name}."
                    )

                for strategy in strategies:
                    perturb_fn = (
                        lambda image, mask, selected_strategy=strategy:
                        perturb_dispatch(
                            selected_strategy,
                            image,
                            mask,
                        )
                    )

                    mask_fn = (
                        lambda saliency, ratio, selected_strategy=strategy:
                        mask_dispatch(
                            selected_strategy,
                            saliency,
                            ratio,
                        )
                    )

                    curves = compute_curves(
                        image=rgb_i,
                        saliency=sal_i,
                        perturb_fn=perturb_fn,
                        mask_fn=mask_fn,
                        get_confidence_fn=get_confidence_for_images,
                        class_idx=imagenet_cls,
                        n_steps=n_steps,
                        insertion_background=insertion_background,
                        ood_fn=ood_scorer,
                    )

                    nominal_ratios = np.asarray(
                        curves["nominal_ratios"],
                        dtype=float,
                    )

                    deletion_mask_ratios = np.asarray(
                        curves["deletion_mask_ratios"],
                        dtype=float,
                    )

                    context_ratio = 0.0
                    if strategy == "morph_lama":
                        context_kernel = morph_cfg.get("context_kernel", morph_cfg.get("closing_kernel", 9))
                        context_ratios = [
                            mask_utils.context_modified_ratio(
                                mask_dispatch(strategy, sal_i, float(ratio)),
                                context_kernel=context_kernel,
                                pre_blur=morph_cfg.get("pre_blur", True)
                            )
                            for ratio in curves["nominal_ratios"]
                        ]
                        context_ratio = float(np.mean(context_ratios))

                    deletion_changed_ratios = np.asarray(
                        curves["deletion_changed_ratios"],
                        dtype=float,
                    )

                    insertion_ratios = np.asarray(
                        curves["insertion_ratios"],
                        dtype=float,
                    )

                    deletion_scores = np.asarray(
                        curves["deletion_scores"],
                        dtype=float,
                    )

                    insertion_scores = np.asarray(
                        curves["insertion_scores"],
                        dtype=float,
                    )

                    if use_effective_ratio:
                        if effective_ratio_type == "changed":
                            deletion_x = (
                                deletion_changed_ratios
                            )
                        else:
                            deletion_x = (
                                deletion_mask_ratios
                            )
                    else:
                        deletion_x = nominal_ratios

                    metrics = compute_all_metrics(
                        del_curve=deletion_scores,
                        ins_curve=insertion_scores,
                        del_ratios=deletion_x,
                        ins_ratios=insertion_ratios,
                        lam=lambda_value,
                    )

                    multi_metrics = compute_multi_axis_metrics(
                        del_curve=deletion_scores, ins_curve=insertion_scores,
                        nominal_ratios=nominal_ratios, mask_ratios=deletion_mask_ratios,
                        changed_ratios=deletion_changed_ratios, ins_ratios=insertion_ratios,
                        lam=lambda_value
                    )
                    metrics.update(multi_metrics)
                    
                    if ood_scorer is not None:
                        metrics.update(ood_curve_metrics(
                            curves["deletion_ood"], deletion_mask_ratios, ood_scorer.reference))

                    if metrics_cfg.get(
                        "residual_confidence",
                        False,
                    ):
                        for target_ratio in residual_targets:
                            post_conf, actual_ratio = (
                                find_score_at_ratio(
                                    scores=deletion_scores,
                                    ratios=deletion_x,
                                    target_ratio=target_ratio,
                                )
                            )

                            suffix = str(
                                int(round(target_ratio * 100))
                            )

                            metrics[
                                f"residual_conf_{suffix}"
                            ] = residual_confidence(
                                orig_conf,
                                post_conf,
                            )

                            metrics[
                                f"residual_actual_ratio_{suffix}"
                            ] = actual_ratio

                            metrics[
                                f"deletion_conf_{suffix}"
                            ] = post_conf

                    result_row = {
                        "img_idx": img_idx,
                        "img_path": image_key,
                        "source_path": img_path,
                        "class_name": class_name,
                        "imagenet_cls": imagenet_cls,
                        "pred_cls": pred_cls,
                        "correct": int(is_correct),
                        "orig_conf": orig_conf,
                        "architecture": architecture,
                        "xai_method": xai_name,
                        "fill_strategy": strategy,
                        "insertion_baseline": insertion_baseline,
                        "n_steps": n_steps,
                        "use_effective_mask_ratio": (
                            use_effective_ratio
                        ),
                        "effective_ratio_type": (
                            effective_ratio_type
                            if use_effective_ratio
                            else "nominal"
                        ),
                        "mean_effective_mask_ratio": float(
                            deletion_mask_ratios.mean()
                        ),
                        "mean_changed_ratio": float(
                            deletion_changed_ratios.mean()
                        ),
                        "mean_context_modified_ratio": context_ratio,
                        "max_effective_mask_ratio": float(
                            deletion_mask_ratios.max()
                        ),
                        "max_changed_ratio": float(
                            deletion_changed_ratios.max()
                        ),
                        "nominal_ratios": json.dumps(
                            nominal_ratios.tolist()
                        ),
                        "deletion_mask_ratios": json.dumps(
                            deletion_mask_ratios.tolist()
                        ),
                        "deletion_changed_ratios": json.dumps(
                            deletion_changed_ratios.tolist()
                        ),
                        "insertion_ratios": json.dumps(
                            insertion_ratios.tolist()
                        ),
                        "deletion_scores": json.dumps(
                            deletion_scores.tolist()
                        ),
                        "insertion_scores": json.dumps(
                            insertion_scores.tolist()
                        ),
                        **metrics,
                    }

                    image_results.append(result_row)

            expected_rows = (
                len(xai_methods) * len(strategies)
            )

            if len(image_results) != expected_rows:
                raise RuntimeError(
                    f"Incomplete image result for {image_key}: "
                    f"generated {len(image_results)} rows, "
                    f"expected {expected_rows}."
                )

            # Critical checkpoint order:
            #
            # 1. Save every result for the current image.
            # 2. Only then mark the image as completed.
            #
            # If Colab crashes before step 1 completes, the image will
            # be recomputed after resume instead of being lost.
            append_results_csv(
                image_results,
                results_path,
            )

            update_checkpoint(
                run_dir,
                [image_key],
            )

            completed.add(image_key)
            successful_images += 1

            progress.set_postfix(
                completed=successful_images,
                skipped=skipped_images,
                failed=failed_images,
            )

        except Exception as exc:
            failed_images += 1

            logger.exception(
                f"Failed image: img_idx={img_idx}, "
                f"path={img_path}, error={exc}"
            )

            failure_row = {
                "img_idx": img_idx,
                "img_path": image_key,
                "source_path": img_path,
                "class_name": class_name,
                "imagenet_cls": imagenet_cls,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

            append_results_csv(
                [failure_row],
                failures_path,
            )

            # Do not update completed_images.csv here.
            # Failed images must be retried after resume.

        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    logger.info(
        f"Done -> {results_path}"
    )

    logger.info(
        f"Successful images: {successful_images} | "
        f"Skipped images: {skipped_images} | "
        f"Failed images: {failed_images}"
    )

    if failed_images:
        logger.warning(
            f"{failed_images} image(s) failed and were not "
            f"marked as completed. See: {failures_path}"
        )

    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the main XAI insertion/deletion experiment."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/main_experiment.yaml",
        help="Path to the experiment YAML configuration.",
    )

    parser.add_argument(
        "--data",
        default=os.environ.get(
            "XAI_DATA_ROOT",
            "data/external/imagenette2-160",
        ),
        help="Imagenette dataset root.",
    )

    parser.add_argument(
        "--output",
        default=os.environ.get(
            "XAI_OUTPUT_ROOT",
            "results",
        ),
        help="Root directory for experiment results.",
    )

    parser.add_argument(
        "--resume",
        default=None,
        help=(
            "Path to an existing run directory. "
            "Completed images will be skipped."
        ),
    )

    args = parser.parse_args()

    cfg = load_config(args.config)

    run(
        cfg=cfg,
        data_root=args.data,
        output_root=args.output,
        resume_dir=args.resume,
    )

if __name__ == "__main__":
    main()
