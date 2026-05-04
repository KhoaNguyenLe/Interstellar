# Interstellar: Sky-Image ML for Solar Tracker Control

Can a ground-based sky camera outperform conventional irradiance sensors for
deciding whether a single-axis solar tracker should follow the sun or orient
horizontally? During overcast conditions, diffuse irradiance dominates and a
horizontal panel can generate more than one tracking the sun. This project
trains vision models on NREL SRRL fisheye sky images to predict the optimal
tracker orientation 10 minutes ahead.

## Setup

### Prerequisites

- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda
- NVIDIA GPU recommended (CUDA 12.1)

### Installation

```bash
# Create and activate the conda environment
conda env create -f environment.yml
conda activate interstellar

# Configure git hooks (for .env sync warnings)
git config core.hooksPath .githooks

# Download data from HuggingFace (once available)
python src/scripts/download_data.py
```

### Environment Variables

Copy `.env.example` to `.env` and fill in credentials:

```bash
cp .env.example .env
```

## Project Structure

```
Interstellar/
|-- environment.yml          # Conda environment spec
|-- baselines/               # Baseline prediction scripts (B3, B4, B5, B7)
|-- data/
|   |-- images/              # Sky image archives (YYYY-MM.tar)
|   |-- meteorological/      # Raw NREL SRRL weather CSVs
|   |-- preprocessed/        # Merged parquet files (YYYY-MM.parquet)
|-- manuscript/              # LaTeX paper draft
|-- notebooks/               # Exploratory Jupyter notebooks
|-- results/                 # Experiment outputs (metrics JSONs)
|-- src/
|   |-- config.py            # Site/tracker constants and default paths
|   |-- data/                # PyTorch dataset, tar reader, path utilities
|   |-- models/              # Vision model architectures and loss functions
|   |-- scripts/             # Data building and download scripts
```

## Usage

### Running Baselines

```bash
# Run all baselines (B4, B5, B7) on 2018 data
python baselines/run_baselines.py

# Run individual baselines
python baselines/b3_csi_threshold.py --data data/preprocessed/nrel_merged_2018_tar.parquet
python baselines/b4_sensor_only_perez.py --parquet data/preprocessed/nrel_merged_2018_tar.parquet
python baselines/b5_smart_persistence.py --parquet data/preprocessed/nrel_merged_2018_tar.parquet
python baselines/b7_red_blue_cloud_fraction.py --parquet data/preprocessed/nrel_merged_2018_tar.parquet
```

### Training Models

```bash
# See notebooks/ for training examples, or use src.models directly:
python -c "from src.models import ResNet50Tracker; print(ResNet50Tracker(num_aux=12))"
```

### Building Data from Scratch

```bash
# Merge NREL weather CSVs + image index into training parquet
python src/scripts/build_nrel_parquet.py
```

## Baselines

| ID | Method | Description |
|----|--------|-------------|
| B1 | Astronomical | Track sun via pvlib singleaxis() |
| B2 | Horizontal | Always orient at 0 degrees |
| B3 | CSI threshold | Horizontal if CSI < 0.4, else track |
| B4 | Sensor-only Perez | Sweep angles using measured GHI/DNI/DHI |
| B5 | Smart persistence | CSI-based persistence with threshold rule |
| B7 | R/B cloud fraction | Red/blue ratio cloud detection from images |

## Models

Four vision architectures with auxiliary meteorological features:

- **ResNet-50** -- Standard CNN backbone with 18-channel input adaptation
- **EfficientNetV2-S** -- Lightweight architecture for faster iteration
- **ViT-B/16** -- Vision Transformer with 128x128 input (8x8 patch grid)
- **ConvNeXt-Tiny** -- Modern CNN with ViT-level accuracy

All models follow a two-branch architecture: image encoder + auxiliary MLP,
concatenated into a regression head predicting optimal tracker angle.

## Data

Dataset: NREL Solar Radiation Research Laboratory (SRRL), Golden, CO.
- EKO ASI-16 all-sky imager (fisheye, 1-min cadence)
- Baseline Measurement System (GHI, DNI, DHI, 1-min)
- Training: 2018-2021, Validation: 2022, Testing: 2023-2024

Large data files are hosted on HuggingFace and excluded from this repository.
See `data/README.md` for layout details.

## Citation

Paper in preparation -- citation details will be added upon publication.

## License

MIT -- see [LICENSE](LICENSE).
