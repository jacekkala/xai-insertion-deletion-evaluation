# Context-Aware Perturbations for XAI Evaluation

## Research Question

How does the perturbation strategy (zeros, blur, raw inpainting, morphology-guided inpainting)
affect Insertion/Deletion evaluation of CNN saliency explanations?

## Pipeline

```
Image → CNN → XAI → saliency map → mask → perturbation → CNN confidence → metrics
```

## XAI Methods

| Method | Description |
|--------|-------------|
| Grad-CAM | Gradient-weighted class activation mapping |
| Grad-CAM++ | Improved gradient weighting |
| Score-CAM | Score-based, gradient-free CAM |
| Random baseline | Negative control — no CNN signal |

## Perturbation Strategies

| Strategy | Description |
|----------|-------------|
| Zeros | Masked pixels set to black |
| Gaussian Blur | Masked pixels replaced with heavily blurred content |
| Raw LaMa | Direct neural inpainting with LaMa |
| Morph+LaMa | Morphological mask refinement + context pre-blur + LaMa |

## Metrics

| Metric | Description |
|--------|-------------|
| Insertion AUC | Area under insertion curve (higher = better) |
| Deletion AUC | Area under deletion curve (lower = better) |
| OA | Overall score = Insertion AUC − Deletion AUC |
| ΔTV | Excess curve oscillation beyond monotone change |
| SPFS | OA × exp(−λ · ΔTV) — OA penalized for instability |
| OOD distance | Feature-space distance of perturbed images from clean reference |
| Residual confidence | Fraction of original confidence retained after perturbation |

## Experiments

| Script | Purpose |
|--------|---------|
| `run_pilot.py` | 50 images, GradCAM, all strategies — pipeline validation |
| `run_main.py` | 500 images × 3 XAI × 4 strategies — main results |
| `run_sanity.py` | GradCAM vs Random-CAM — can metrics detect bad explanations? |
| `run_ablation.py` | Morph+LaMa component ablation — what actually helps? |
| `run_sensitivity.py` | Kernel size, n_steps, λ, seed sensitivity |

## Reproduction

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Imagenette-160

```bash
wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz
tar -xzf imagenette2-160.tgz
mv imagenette2-160 data/external/imagenette2-160
```

See `data/README.md` for details.

### 3. Run experiments

```bash
python experiments/run_pilot.py --config configs/pilot.yaml
python experiments/run_main.py --config configs/main_experiment.yaml
python experiments/run_sanity.py --config configs/sanity.yaml
python experiments/run_ablation.py --config configs/ablation.yaml
python experiments/run_sensitivity.py --config configs/sensitivity.yaml
```

Results are saved to timestamped subdirectories under `results/`.

### 4. Analyze results

Open notebooks in `notebooks/` for analysis and visualization.

### 5. Run tests

```bash
pytest tests/
```

## Repository Structure

```
configs/        — experiment configuration files (YAML)
data/           — manifests (tracked) and raw data (not tracked)
src/xai_eval/   — core library
  xai/          — saliency map generators
  perturbation/ — mask creation and fill strategies
  evaluation/   — insertion/deletion curves, metrics, OOD
  utils/        — config, seeds, I/O, logging
experiments/    — runnable experiment scripts
notebooks/      — analysis and visualization (read results, don't run experiments)
results/        — numerical outputs per experiment run
artifacts/      — saved images (saliency maps, masks, inpainted, curves)
tests/          — unit tests
```
