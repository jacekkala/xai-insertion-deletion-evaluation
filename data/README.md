# Data

## Imagenette

This project uses Imagenette-160, a subset of 10 easily classified ImageNet classes.

### Download

```bash
wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz
tar -xzf imagenette2-160.tgz
mv imagenette2-160 data/external/imagenette2-160
```

### Version
- imagenette2-160 (160px side)
- Split: val
- 10 classes: tench, springer, cassette player, chainsaw, church, French horn, garbage truck, gas pump, golf ball, parachute

### Class mapping (Imagenette folder → ImageNet index)

| Folder | Class | ImageNet idx |
|--------|-------|-------------|
| n01440764 | tench | 0 |
| n02102040 | springer | 217 |
| n02979186 | cassette | 482 |
| n03000684 | chainsaw | 491 |
| n03028079 | church | 497 |
| n03394916 | horn | 566 |
| n03417042 | garbage_truck | 569 |
| n03425413 | gas_pump | 571 |
| n03445777 | golf_ball | 574 |
| n03888257 | parachute | 701 |

## Manifests

`manifests/` contains CSV files listing the exact images used in each experiment.
These files are tracked in Git to ensure reproducibility.

Format:
```
image_id,path,class_name,imagenet_idx
```
