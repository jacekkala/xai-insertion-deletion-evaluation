"""OOD measure for perturbed images: class-conditional Mahalanobis distance in the model's
penultimate feature space (Lee et al., 2018), with a shrinkage (Ledoit-Wolf) tied covariance.
 
What it answers: "how far does a perturbed image move from the distribution of CLEAN images,
as seen by the explained model?"  It is meant for RELATIVE comparison between perturbation
strategies at matched mask area, not as an absolute in/out-of-distribution decision.
 
Design choices
* features : global-average-pool output (2048-d for ResNet50, 1280-d for EfficientNet-B0)
* reference: stratified sample of Imagenette TRAIN (evaluation uses VAL -> no overlap),
             split per class into a FIT part (means + covariance) and a CALIBRATION part
             (clean held-out distances -> percentiles).
* covariance: pooled within-class, Ledoit-Wolf shrinkage (n_fit may be < d).
* scores   : maha_min    = min over classes (class-agnostic "is it a natural image")
             maha_target = distance to the explained class
* reported per deletion curve (see `ood_curve_metrics`): level, baseline-corrected level
  (minus the clean image of the SAME image), percentile vs clean calibration, fraction of
  steps beyond the clean 95th percentile, and values interpolated at fixed mask areas.
"""
from __future__ import annotations
 
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence
 
import numpy as np
 
from .metrics import curve_auc
 
SCORE_KEYS = ("maha_min", "maha_target")
 
 
# --------------------------------------------------------------------------- features
def get_penultimate_layer(model):
    layer = getattr(model, "avgpool", None)
    if layer is None:
        raise ValueError("Model has no `avgpool` attribute; pass `layer=` explicitly.")
    return layer
 
 
class FeatureExtractor:
    """Penultimate-layer features of uint8 HxWx3 images (same preprocessing as confidence)."""
 
    def __init__(self, model, preprocess, device, layer=None, batch_size: int = 64):
        self.model, self.preprocess, self.device = model, preprocess, device
        self.layer = layer if layer is not None else get_penultimate_layer(model)
        self.batch_size = int(batch_size)
 
    def extract(self, images: Sequence[np.ndarray]) -> np.ndarray:
        import torch
        from PIL import Image
 
        feats: list[np.ndarray] = []
 
        def hook(_module, _inp, out):
            feats.append(out.detach().flatten(1).float().cpu().numpy())
 
        # The hook is registered per call and always removed, so it can never accumulate
        # features during unrelated forward passes (confidence curves, Grad-CAM, ...).
        handle = self.layer.register_forward_hook(hook)
        was_training = self.model.training
        self.model.eval()
        try:
            from ..models import strip_spatial_transforms
            tensor_tf = strip_spatial_transforms(self.preprocess)
            with torch.no_grad():
                for s in range(0, len(images), self.batch_size):
                    chunk = images[s:s + self.batch_size]
                    batch = torch.stack([
                        tensor_tf(Image.fromarray(np.asarray(im, dtype=np.uint8)))
                        for im in chunk
                    ]).to(self.device)
                    self.model(batch)
        finally:
            handle.remove()
            if was_training:
                self.model.train()
        if not feats:
            raise RuntimeError("No features captured (empty input?)")
        out = np.concatenate(feats, axis=0).astype(np.float64)
        if out.shape[0] != len(images) or not np.isfinite(out).all():
            raise RuntimeError("Feature extraction produced wrong shape or non-finite values")
        return out
 
 
# ----------------------------------------------------------------------- statistics
def ledoit_wolf_shrinkage(X: np.ndarray) -> float:
    """Ledoit-Wolf shrinkage intensity toward mu*I for CENTERED data X (n x d).
    Same estimator as sklearn.covariance.ledoit_wolf."""
    n, d = X.shape
    S = X.T @ X / n
    mu = np.trace(S) / d
    delta = np.sum((S - mu * np.eye(d)) ** 2) / d
    if delta <= 0:
        return 0.0
    sq = np.sum(X ** 2, axis=1)
    beta = (np.mean(sq ** 2) - np.sum(S ** 2)) / (n * d)
    beta = min(max(beta, 0.0), delta)
    return float(beta / delta)
 
 
@dataclass
class MahalanobisReference:
    class_ids: np.ndarray            # (C,)
    means: np.ndarray                # (C, d)
    whitening: np.ndarray            # (d, d); d^2 = || (x - mu) @ W ||^2
    shrinkage: float
    calibration: dict                # {"maha_min": sorted (m,), "maha_target": sorted (m,)}
    meta: dict
 
    def __post_init__(self):
        self.means_w = self.means @ self.whitening
        self._pos = {int(c): i for i, c in enumerate(self.class_ids)}
 
    def score(self, feats: np.ndarray, target_labels: np.ndarray | None = None) -> dict:
        feats = np.asarray(feats, dtype=np.float64)
        if feats.ndim != 2 or feats.shape[1] != self.means.shape[1]:
            raise ValueError(f"Expected (n, {self.means.shape[1]}) features, got {feats.shape}")
        xw = feats @ self.whitening
        d2 = ((xw ** 2).sum(1)[:, None] + (self.means_w ** 2).sum(1)[None, :]
              - 2.0 * xw @ self.means_w.T)
        dist = np.sqrt(np.maximum(d2, 0.0))
        out = {"maha_min": dist.min(axis=1)}
        if target_labels is not None:
            try:
                idx = np.array([self._pos[int(t)] for t in target_labels])
            except KeyError as exc:
                raise KeyError(f"Class {exc} is not in the OOD reference classes") from exc
            out["maha_target"] = dist[np.arange(len(idx)), idx]
        return out
 
    def percentile(self, values: np.ndarray, key: str) -> np.ndarray:
        """Fraction of clean calibration images with a SMALLER-or-equal distance.
        ~0.5 = typical clean image; ->1.0 = more extreme than (almost) every clean image."""
        calib = self.calibration[key]
        return np.searchsorted(calib, np.asarray(values, float), side="right") / len(calib)
 
 
def fit_mahalanobis(features, labels, calib_features, calib_labels, meta=None,
                    eig_floor_rel: float = 1e-6) -> MahalanobisReference:
    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    if X.ndim != 2 or len(X) != len(y) or len(X) < 2:
        raise ValueError("features/labels shape mismatch")
    if not np.isfinite(X).all():
        raise ValueError("Non-finite reference features")
    classes = np.unique(y)
    means = np.stack([X[y == c].mean(axis=0) for c in classes])
    centered = X - means[np.searchsorted(classes, y)]
    alpha = ledoit_wolf_shrinkage(centered)
    n, d = centered.shape
    S = centered.T @ centered / n
    cov = (1.0 - alpha) * S + alpha * (np.trace(S) / d) * np.eye(d)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, eig_floor_rel * evals.mean())
    whitening = evecs / np.sqrt(evals)[None, :]
 
    ref = MahalanobisReference(classes, means, whitening, alpha,
                               {k: np.zeros(1) for k in SCORE_KEYS}, dict(meta or {}))
    cal = ref.score(np.asarray(calib_features, float), np.asarray(calib_labels, int))
    ref.calibration = {k: np.sort(v) for k, v in cal.items()}
    ref.meta.update({"n_fit": int(n), "n_calibration": int(len(calib_features)),
                     "feature_dim": int(d), "shrinkage": float(alpha)})
    return ref
 
 
# ------------------------------------------------------------------------ persistence
def save_reference(ref: MahalanobisReference, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, class_ids=ref.class_ids, means=ref.means, whitening=ref.whitening,
        shrinkage=np.array(ref.shrinkage),
        calib_maha_min=ref.calibration["maha_min"],
        calib_maha_target=ref.calibration["maha_target"],
        meta=np.array(json.dumps(ref.meta, sort_keys=True)))
 
 
def load_reference(path: str | Path) -> MahalanobisReference:
    # allow_pickle=False: the cache file can never execute code on load.
    with np.load(path, allow_pickle=False) as z:
        return MahalanobisReference(
            z["class_ids"], z["means"], z["whitening"], float(z["shrinkage"]),
            {"maha_min": z["calib_maha_min"], "maha_target": z["calib_maha_target"]},
            json.loads(str(z["meta"])))
 
 
def build_reference(extractor, entries, load_rgb: Callable, cal_fraction: float = 0.2,
                    chunk: int = 128, meta: dict | None = None) -> MahalanobisReference:
    """entries: [(path, imagenet_idx, class_name)]; per-class split into fit / calibration."""
    if not 0.0 < cal_fraction < 0.5:
        raise ValueError("cal_fraction must be in (0, 0.5)")
    by_class: dict[int, list[int]] = {}
    for i, (_, cls, _) in enumerate(entries):
        by_class.setdefault(int(cls), []).append(i)
    fit_idx, cal_idx = [], []
    for cls in sorted(by_class):
        idx = by_class[cls]
        n_cal = max(1, int(round(len(idx) * cal_fraction)))
        if len(idx) - n_cal < 2:
            raise ValueError(f"Too few reference images for class {cls}")
        fit_idx += idx[:-n_cal]
        cal_idx += idx[-n_cal:]
 
    def feats(indices):
        out = []
        for s in range(0, len(indices), chunk):
            imgs = [load_rgb(entries[i][0]) for i in indices[s:s + chunk]]
            out.append(extractor.extract(imgs))
        return np.concatenate(out, axis=0)
 
    return fit_mahalanobis(
        feats(fit_idx), [entries[i][1] for i in fit_idx],
        feats(cal_idx), [entries[i][1] for i in cal_idx], meta=meta)
 
 
def get_or_build_reference(cache_path, expected_meta: dict, build_fn: Callable) -> MahalanobisReference:
    """Reuse the cache only if every expected meta key matches; otherwise rebuild."""
    cache_path = Path(cache_path)
    if cache_path.is_file():
        ref = load_reference(cache_path)
        if all(ref.meta.get(k) == v for k, v in expected_meta.items()):
            return ref
    ref = build_fn()
    ref.meta.update(expected_meta)
    save_reference(ref, cache_path)
    return ref
 
 
# ----------------------------------------------------------------------- integration
class OODScorer:
    """Callable used by compute_curves / evaluate_image: images -> {score_key: (n,) array}."""
 
    def __init__(self, extractor, reference: MahalanobisReference):
        self.extractor, self.reference = extractor, reference
 
    def __call__(self, images, class_idx: int) -> dict:
        feats = self.extractor.extract(images)
        return self.reference.score(feats, np.full(len(images), int(class_idx)))
 
 
def ood_curve_metrics(ood_curves: dict, x: np.ndarray, reference: MahalanobisReference,
                      at_ratios: Sequence[float] = (0.2, 0.4, 0.6)) -> dict:
    """Summaries of one deletion OOD curve. Point 0 of the curve must be the CLEAN image
    (ratio 0), which gives a per-image baseline."""
    x = np.asarray(x, dtype=float)
    out: dict = {}
    for key, d in ood_curves.items():
        d = np.asarray(d, dtype=float)
        if d.shape != x.shape or not np.isfinite(d).all():
            raise ValueError(f"ood curve '{key}': shape mismatch or non-finite values")
        if x[0] != 0.0:
            raise ValueError("First curve point must be the clean image (ratio 0)")
        pct = reference.percentile(d, key)
        out[f"ood_{key}_clean"] = float(d[0])
        out[f"ood_{key}_mean"] = curve_auc(d, x, f"ood_{key}", normalize=True)
        out[f"ood_{key}_delta_mean"] = curve_auc(d - d[0], x, f"ood_{key}_delta", normalize=True)
        out[f"ood_{key}_max"] = float(d.max())
        out[f"ood_{key}_pct_mean"] = curve_auc(pct, x, f"ood_{key}_pct", normalize=True)
        out[f"ood_{key}_frac_above_p95"] = float(np.mean(pct[1:] > 0.95))
        for t in at_ratios:
            out[f"ood_{key}_at_{int(round(t * 100))}"] = (
                float(np.interp(t, x, d)) if t <= x[-1] + 1e-12 else float("nan"))
    return out
 
 
def build_ood_scorer(cfg: dict, model, preprocess, device, data_root: str,
                     output_root: str = "results", logger=None) -> OODScorer:
    """Build (or load from cache) the reference and return a ready OODScorer."""
    oc = cfg.get("ood", {})
    ref_split = oc.get("reference_split", "train")
    if ref_split == cfg["dataset"]["split"]:      # fail fast, before any heavy import/IO
        raise ValueError("OOD reference split must differ from the evaluation split "
                         f"('{ref_split}'): reference and evaluation images must not overlap.")
 
    import torch
    from ..datasets import build_imagenette_dataset
    from ..preprocessing import load_image
    from ..models import default_resize_size

    n_ref = int(oc.get("n_reference_images", 2000))
    cal_fraction = float(oc.get("cal_fraction", 0.2))
    seed = int(oc.get("seed", cfg["experiment"]["seed"]))
    image_size = int(cfg.get("dataset", {}).get("image_size", 224))
    resize_size = int(cfg.get("dataset", {}).get("resize_size", default_resize_size(image_size)))

    entries = build_imagenette_dataset(data_root, ref_split, n_ref, seed=seed)
    sha = hashlib.sha256("\n".join(sorted(Path(p).name for p, _, _ in entries)).encode()).hexdigest()
    extractor = FeatureExtractor(model, preprocess, device, batch_size=int(oc.get("batch_size", 64)))
    expected = {
        "architecture": cfg["model"]["architecture"],
        "layer": "avgpool",
        "reference_split": ref_split,
        "n_reference_images": n_ref,
        "cal_fraction": cal_fraction,
        "seed": seed,
        "entries_sha256": sha,
        "image_size": image_size,
        "resize_size": resize_size,
    }
    cache = Path(oc.get("cache_dir", Path(output_root) / "cache")) / (
        f"ood_ref_{expected['architecture']}_{image_size}px_{sha[:12]}.npz")

    cpu = torch.device("cpu")
    ref = get_or_build_reference(
        cache, expected,
        lambda: build_reference(
            extractor,
            entries,
            lambda p: load_image(
                p, size=image_size, resize_size=resize_size, preprocess=preprocess, device=cpu
            )[1],
            cal_fraction=cal_fraction,
            meta=dict(expected),
        ))
    if logger:
        logger.info(f"OOD reference: n_fit={ref.meta['n_fit']} d={ref.meta['feature_dim']} "
                    f"shrinkage={ref.shrinkage:.3f} cache={cache}")
    return OODScorer(extractor, ref)
 