# Research Execution Plan

## Sky-Image Machine Learning for Single-Axis Solar Tracker Control

*Optimizing Panel Orientation Using Computer Vision and Meteorological Data*

**Researchers:** Khoa & Vig
**Date:** February 2026
**Repo:** [https://github.com/KhoaNguyenLe/Interstellar](https://github.com/KhoaNguyenLe/Interstellar)

## TODO

[] validate inputs. are they correct (angle, best angle, optimal generation, weather condition)
[] Get baseline accuracies in terms of 1 and 2
[] More data or at least start using all 5 years
[] look at cross-validation across years/months
[] Evaluate model performace in terms of 1) Regretted generation (energy loss compared to optimal) (1-model/tracking) and 2) Annual energy gain over B1 (astronomical tracking). Later, we will turn that into a dollars.
[] look at why the current model does what it does (when does it guess correctly, incoreectly, how does performance change with time of day, weather condition etc.)
[] look at model training to reduce **overfitting**. (early stopping, regularization, data augmentation, learning rate/ learning rate schedule, (look up or ask your favorite LLM for more ideas))

---

[] Ablation studies on image resolution, sun mask, auxiliary inputs
[] Simulate annual energy gain over astronomical tracking baseline
[] Stratify results by sky condition (clear, partly cloudy, overcast)
[] Draft paper sections in parallel with experiments

---

## 1. Research Objective

This project investigates whether ground-based sky camera images, combined with deep learning, can improve single-axis solar tracker control beyond conventional astronomical tracking. The core hypothesis is that spatial cloud information visible in fisheye sky images enables a model to determine the optimal panel tilt angle at each timestep—particularly identifying when panels should deviate from sun-tracking toward horizontal orientation under diffuse-sky conditions.

The target contribution is a peer-reviewed paper demonstrating that a vision-based tracker controller yields measurable annual energy gains (1–3%) over standard astronomical tracking, with the largest improvements on cloudy days (up to 20%).

---

## 2. Literature Positioning & Novelty

The research sits at the intersection of three mature literatures that have not yet been fully connected:

- **Optimal tracker orientation under diffuse skies:** Marcos et al. (2018), Rodríguez-Gallegos et al. (2020), and Muñoz et al. (2024) establish that horizontal orientation captures up to 20% more irradiance on overcast days, with annual gains of 1–3% from optimal angle control.

- **Sky-image irradiance prediction:** Varaschin & Silva (2025), Mercier et al. (2024), Feng et al. (2022), and Natsagdorj et al. (2025) demonstrate that CNNs and Vision Transformers can predict GHI, DNI, and DHI from sky images with skill scores of 20–39% over persistence.

- **Commercial diffuse-tracking products:** Nextracker TrueCapture and FTC Solar SunPath use irradiance sensors or satellite data—not ground-based cameras—for diffuse-boost optimization.

**Direct precedent:** The only published work combining sky imagery with ML for tracker angle optimization is from Sandia National Laboratories (Pierce et al., 2021; patent SD 15548, 2023). They used a multi-input CNN on 128×128 fisheye images with a Multi-Planar Irradiance Sensor for ground truth. Our work extends this by benchmarking multiple modern architectures (ViT, ConvNeXt), using publicly available NREL data, and providing a comprehensive baseline comparison.

---

## 3. Dataset & Data Pipeline

### 3.1 Primary Data Source: NREL SRRL

The NREL Solar Radiation Research Laboratory (SRRL) Baseline Measurement System in Golden, Colorado provides co-located sky images and irradiance measurements:

- **EKO ASI-16 All Sky Imager** (Sept 2017–present): 1536×1536 resolution, long and short exposures every 10 minutes, with cloud-cover percentages.

- **Baseline Measurement System** (1981–present): 80+ instruments at 1-minute resolution including pyranometers (GHI), pyrheliometers (DNI), and shadow-band pyranometers (DHI).

- **Supplementary: CloudCV dataset** (Perr-Sauer et al., 2024): 90 days of 10-second frequency sky images with pyranometer data—useful for high-temporal-resolution experiments.

### 3.2 Ground-Truth Label Construction

For each sky image timestamp, the optimal single-axis tracker rotation angle will be computed analytically using pvlib-python:

1. Retrieve co-located 1-minute GHI, DNI, and DHI measurements from the BMS.
2. For each candidate tracker angle β (e.g., −90° to +90° in 1° increments), compute plane-of-array (POA) irradiance using the Perez transposition model.
3. The angle yielding maximum POA irradiance is the ground-truth optimal angle for that timestep.
4. Compute the diffuse fraction (DHI/GHI) as an auxiliary label for classification experiments.

### 3.3 Data Splits

Split by full calendar years to avoid temporal leakage. Suggested: 2018–2021 for training, 2022 for validation, 2023–2024 for testing. This provides diverse cloud climatology across years.

---

## 4. Baseline Methods

A rigorous baseline hierarchy is essential. Each baseline isolates a different information source (no data, sensors only, simple image features, etc.):

| ID | Baseline | Description | Owner |
|----|----------|-------------|-------|
| B1 | Always track sun | Astronomical calculation only | Vig |
| B2 | Always horizontal | β = 0° at all times | Vig |
| B3 | CSI threshold switch | Horizontal if CSI < 0.4, else track | Khoa |
| B4 | Sensor-only Perez | Optimal angle from measured DNI/DHI via Perez model | Khoa |
| B5 | Smart persistence | Current clear-sky index persists forward | Vig |
| B6 | kNN on image features | R/B ratio + GLCM texture, k=5 | Khoa |
| B7 | Red-blue cloud fraction | R/B > 0.6 cloud mask → cloud fraction → threshold | Vig |

Baselines B1–B5 use no image data; B6–B7 use simple image features. All ML models must beat B4 (sensor-only Perez) to justify the camera investment.

**TODO:** Evaluate all baselines in terms of 1) Regretted generation (energy loss compared to optimal) (1-model/tracking) and 2) Annual energy gain over B1 (astronomical tracking) mayube turn that into a dollars.

---

## 5. Computer Vision Models

### 5.1 Architectures to Evaluate

| Model | Type | Rationale | Owner |
|-------|------|-----------|-------|
| ResNet-50 | CNN | Strongest single architecture in Varaschin & Silva (2025) benchmark | Khoa |
| EfficientNetV2-S | CNN | Lightweight; 98% cloud classification accuracy in prior work | Khoa |
| ViT-B/16 | Transformer | 97.4% cloud classification; best for multi-component prediction | Vig |
| ConvNeXt-Tiny | Hybrid | ViT-level accuracy with CNN efficiency; good edge deployment story | Vig |
| Multi-input fusion | CNN + MLP | Image branch + solar position / clear-sky auxiliary inputs (Sandia approach) | Both |

### 5.2 Key Design Choices

- **Image resolution:** Downsample ASI-16 from 1536×1536 to 128×128 (per Feng et al. finding that higher resolution yields diminishing returns). Ablate at 64×64 and 256×256.

- **Sun mask channel:** Add a fourth image channel with a binary or Gaussian sun-position mask (shown to help in Varaschin & Silva, 2025).

- **Clear-sky residual:** Predict the deviation from a physical clear-sky model (Ineichen-Perez) rather than absolute values. Consistently improves performance across the literature.

- **Auxiliary inputs:** Solar zenith angle, solar azimuth, clear-sky GHI, and hour-of-day fed to an MLP branch and fused with image features before the final prediction head.

- **Transfer learning:** Initialize from ImageNet weights with full fine-tuning (not frozen backbone). Consider self-supervised pretraining on unlabeled sky images if data volume supports it.

### 5.3 Task Formulations

We will evaluate two problem framings:

1. **Regression:** Predict the optimal tracker angle directly (continuous output, −90° to +90°). Loss: MSE on angle.

2. **Classification:** Predict a discrete action: track sun / go horizontal / intermediate position. Loss: cross-entropy. Simpler but loses granularity.

A third hybrid approach predicts the full POA-irradiance-vs-angle curve (following Sandia), from which the optimal angle is extracted analytically.

---

## 6. Evaluation Framework

| Metric | Purpose |
|--------|---------|
| Plane-of-array irradiance RMSE / MAE (W/m²) | How well does the model predict POA irradiance at each angle? |
| Optimal angle MAE (°) | Angular error of predicted vs. true optimal tracker position |
| Annual energy gain (%) | Simulated kWh improvement over astronomical tracking baseline |
| Forecast skill score vs. smart persistence (%) | Standard metric in solar forecasting literature |
| Classification accuracy (track / horizontal / intermediate) | If framed as discrete classification |
| Cloudy-day energy gain (%) | Gain specifically on days with mean CSI < 0.4 |

All metrics will be reported on the held-out test set (2023–2024). Results will be stratified by sky condition: clear (CSI > 0.7), partly cloudy (0.4 < CSI < 0.7), and overcast (CSI < 0.4).

---

## 7. Timeline & Milestones

Execution plan starting January 1, 2026 (phases overlap intentionally):

| Phase | Timeline | Lead | Deliverable |
|-------|----------|------|-------------|
| Phase 1: Data Acquisition & Exploration | Jan 1 – Jan 28 | Khoa & Vig | Dataset ready, EDA notebook |
| Phase 2: Baseline Implementation | Jan 15 – Feb 11 | Khoa (sensor) / Vig (image) | Baseline results table |
| Phase 3: Model Development | Jan 29 – Mar 11 | Khoa (CNN) / Vig (ViT) | Trained models, val metrics |
| Phase 4: Evaluation & Ablation | Feb 26 – Mar 25 | Khoa & Vig | Final results, ablation tables |
| Phase 5: Paper Writing | Mar 12 – Apr 22 | All | Submitted manuscript |

---

## 8. Detailed Task Assignments

| Assignee | Task | Phase |
|----------|------|-------|
| Khoa | NREL SRRL data download & cleaning pipeline | Phase 1 |
| Both | Contact Sandia researcher (Pierce/Riley) to discuss prior work & collaboration | Phase 1 |
| Both | Investigate NREL horizontal east-to-west irradiance sensor data availability | Phase 1 |
| Vig | Sky image preprocessing pipeline (resize, sun-mask, normalization) | Phase 1 |
| Khoa | Compute ground-truth optimal angle via Perez transposition (pvlib) | Phase 1 |
| Vig | Implement baselines B1, B2, B5, B7 | Phase 2 |
| Khoa | Implement baselines B3, B4, B6 | Phase 2 |
| Khoa | Train and tune ResNet-50 and EfficientNetV2 | Phase 3 |
| Vig | Train and tune ViT-B/16 and ConvNeXt-Tiny | Phase 3 |
| Both | Multi-input fusion model (image + auxiliary) | Phase 3 |
| Both | Acquire and preprocess additional sky image datasets (Folsom, SKIPP'D, ARM) for generalization testing | Phase 3 |
| Both | Ablation studies (resolution, sequence length, auxiliary inputs) | Phase 4 |
| Both | Annual energy gain simulation across cloud regimes | Phase 4 |
| Khoa | Draft: Methods, Baselines, CNN Results sections | Phase 5 |
| Vig | Draft: Introduction, Related Work, ViT Results sections | Phase 5 |
| Both | Figures, final editing, supplementary materials | Phase 5 |

---

## 9. Target Venues

In order of fit and prestige:

1. ***Solar Energy*** (Elsevier) — Primary target. High-impact solar energy journal; published Marcos et al. and Muñoz et al.
2. ***Applied Energy*** (Elsevier) — Broader energy scope; published Feng et al. sky-image CNN work.
3. ***Solar RRL*** (Wiley) — Published the Muñoz et al. (2024) tracker algorithm comparison.
4. ***IEEE PVSC / EU PVSEC*** — Conference papers as early-stage dissemination if journal timeline is tight.

---

## 10. Proposed Paper Outline

1. **Introduction:** Motivation (diffuse-sky energy loss), gap (no public CV-based tracker control), contribution statement.
2. **Related Work:** Tracker physics, sky-image irradiance prediction, Sandia precedent, commercial systems.
3. **Data & Ground Truth:** NREL SRRL dataset, Perez-based optimal angle computation, data splits.
4. **Methods:** Baseline hierarchy, CV architectures, multi-input fusion, training details.
5. **Results:** Main comparison table, stratified results by sky condition, ablation studies.
6. **Discussion:** When does the camera add value over sensors? Practical deployment considerations. Limitations.
7. **Conclusion:** Summary, annual energy gain quantification, future work (forecasting, edge deployment).

---

## 11. Risks & Mitigations

- **Image-to-sensor temporal misalignment:** ASI-16 images are every 10 min; BMS data is 1-min. Mitigation: match each image to the nearest 1-min irradiance reading; test sensitivity to ±2 min offsets.

- **Marginal gains over sensor-only baseline:** If the camera adds <0.5% over B4 (sensor-only Perez), the practical value proposition weakens. Mitigation: emphasize the forecasting advantage—cameras see approaching clouds before they affect sensors.

- **Limited cloud diversity at NREL Golden:** Colorado is relatively sunny (~300 clear days/year). Mitigation: stratify results by sky condition; discuss generalizability to cloudier climates.

- **Compute constraints for undergrads:** ViT training can be expensive. Mitigation: use ViT-B/16 (not Large), 128×128 images, and mixed-precision training. Colab Pro or university GPU cluster should suffice.

---

## 12. Tools & Infrastructure

- **pvlib-python:** Solar position, clear-sky models, Perez transposition for ground-truth computation.
- **PyTorch + torchvision:** Model training. Use pretrained weights from torchvision for ResNet, EfficientNet, ViT, ConvNeXt.
- **Weights & Biases:** Experiment tracking, hyperparameter logging, collaborative visibility between Khoa and Vig.
- **GitHub:** Version-controlled codebase. Plan to release code and trained models publicly with the paper.
- **Overleaf:** Collaborative LaTeX writing for the manuscript.