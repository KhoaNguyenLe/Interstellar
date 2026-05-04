# data/ -- NREL SRRL dataset files

All data files are gitignored. Download from HuggingFace or rebuild locally.

## Quick Start

```bash
# Download everything from HuggingFace
python src/scripts/download_data.py

# Or download just the preprocessed parquets
python src/scripts/download_data.py --subset preprocessed
```

## Directory Layout

```
data/
|-- images/              # Sky image tar archives (gitignored)
|   |-- nrel_images_2018_128.tar    # ~1.1 GB, 128x128 fisheye images
|-- meteorological/      # Raw NREL SRRL weather CSVs (gitignored)
|   |-- 20180101.csv ... 20181231.csv  # One per day, used for rebuilding
|-- preprocessed/        # Merged parquet files (gitignored)
|   |-- nrel_merged_2018_tar.parquet   # Training table with tar arcnames
```

## File Descriptions

| Path | Description |
| ---- | ----------- |
| `preprocessed/nrel_merged_2018_tar.parquet` | 2018 training table: irradiance, labels, features. Image columns contain tar archive member names. |
| `images/nrel_images_2018_128.tar` | ~1.1 GB archive of 128x128 sky images. Member names match arcnames in the parquet. |
| `meteorological/*.csv` | One CSV per day from NREL SRRL BMS. Used only when rebuilding parquets from scratch. |

## Usage

For PyTorch data loading, use `src.data`:

```python
from src.data import get_dataloaders

train_loader, val_loader = get_dataloaders(
    parquet_path="data/preprocessed/nrel_merged_2018_tar.parquet",
    tar_path="data/images/nrel_images_2018_128.tar",
)
```

For baselines, run from repo root:

```bash
python baselines/run_baselines.py
```

## Rebuilding from Scratch

Place raw weather CSVs in `meteorological/`, then:

```bash
python src/scripts/build_nrel_parquet.py
```
