# Plan: ResNet-50 Training Pipeline for Optimal Tracker Angle Prediction

## Context

The preprocessing pipeline is complete: 26,907 labeled samples (2018 NREL SRRL), 128x128 sky images in a tar archive, auxiliary features, and ground-truth optimal angles via Perez transposition. Baselines B4/B5/B7 are implemented. **No model training code exists yet.** This plan implements the ResNet-50 regression model (Phase 3 of the research plan).

## Approach: Notebook + Reusable Module

- **One notebook per model** for interactive development, visualization, and tuning
- **One shared module** (`models.py`) with reusable model definitions, so future notebooks (EfficientNet, ViT, ConvNeXt) can import the same building blocks
- Scripts can be extracted later once the pipeline is proven

## Files to Create

### 1. `Preprocessing/models/models.py` (~80 lines)

Reusable model definitions:

- `ResNet50Tracker(nn.Module)`: Modified ResNet-50 (18ch input) + aux MLP + regression head
- Helper: `_adapt_first_conv(model, in_channels)` — replicate ImageNet weights across 18 channels
- Helper: `AuxMLP(nn.Module)` — small MLP for auxiliary features (reusable across all future models)

### 2. `Preprocessing/models/resnet50_train.ipynb` (~12 cells)

Interactive training notebook:

| Cell | Content |
| ---- | ------- |
| 1 | Imports, device setup (MPS/CUDA/CPU), paths |
| 2 | Load data with `get_dataloaders()`, print split sizes |
| 3 | Visualize a sample batch (sky images grid + aux features + angle labels) |
| 4 | Instantiate `ResNet50Tracker`, print param count |
| 5 | Training config (lr=1e-4, AdamW, CosineAnnealingLR, epochs=50) |
| 6 | Training loop with per-epoch val loss, angle MAE tracking, early stopping (patience=10) |
| 7 | Plot training curves (loss + angle MAE vs epoch) |
| 8 | Load best checkpoint, run evaluation on val set |
| 9 | Compute metrics: angle MAE, energy gain vs B1, stratified by sky condition |
| 10 | Scatter plot: predicted vs true optimal angle |
| 11 | Example day visualization: time series of predicted vs optimal vs astronomical angles |
| 12 | Save final metrics JSON (same schema as baseline outputs) |

## Architecture

```text
Sky images (18, 128, 128)
    -> ResNet-50 backbone (ImageNet pretrained, first conv adapted to 18ch)
    -> 2048-d feature vector
    -> concat with AuxMLP(12 -> 64)
    -> FC(2112, 256) -> ReLU -> Dropout(0.3) -> FC(256, 1)
    -> optimal angle prediction (scalar)
```

- **18-channel input**: Replicate pretrained 3ch weights 6x for the 6 image groups
- **Full fine-tuning** (not frozen backbone)
- **MSE loss** on angle

## Training Hyperparameters (defaults in notebook)

| Parameter | Value | Rationale |
| --------- | ----- | --------- |
| Batch size | 32 | Fits ~8GB GPU/MPS |
| Learning rate | 1e-4 | Fine-tuning pretrained CNN |
| Optimizer | AdamW (wd=1e-4) | Standard for vision |
| Scheduler | CosineAnnealingLR | Smooth decay |
| Epochs | 50 | With early stopping (patience=10) |
| Val split | Nov+Dec 2018 | Existing `get_dataloaders` default |

## Files to Reuse (read-only)

| File | What we use |
| ---- | ----------- |
| `data_access/nrel_dataset.py` | `NRELDataset`, `get_dataloaders()` |
| `data_access/tar_image_store.py` | Image loading (internal to dataset) |
| `data_access/local_nrel_paths.py` | Default paths |
| `baselines/b4_sensor_only_perez.py` | Site constants, energy gain computation reference |

## Evaluation Metrics (matching research plan Sec 6)

- Optimal angle MAE (degrees) — overall and stratified by sky condition
- Energy gain (%) vs B1 astronomical tracking
- POA irradiance RMSE (W/m2)
- Stratified: clear (CSI > 0.7) / partly cloudy / overcast (CSI < 0.4)

## Verification

1. **Smoke test**: Run cells 1-6 with `epochs=2, num_workers=0` — confirm loss decreases
2. **Full training**: Run all cells with `epochs=50`
3. **Compare**: Angle MAE and energy gain vs B4 baseline in `baselines/results/b4_metrics.json`

## Future notebooks (not in this plan)

Each will import from `models.py` and follow the same notebook structure:

- `efficientnet_train.ipynb`
- `vit_train.ipynb`
- `convnext_train.ipynb`
- `fusion_comparison.ipynb` (side-by-side results)
