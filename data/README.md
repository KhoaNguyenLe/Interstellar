# `data/` — raw and derived NREL files

Keep large binaries here (Box upload: parquet + tar + optional weather/index CSVs).

| Path | What it is |
|------|------------|
| **`merge_parquets/nrel_merged_2018_tar.parquet`** | 2018 training table: irradiance, labels, features; **image columns = tar arcnames** (not disk paths). Use with `data/nrel_images_2018_128.tar`. |
| **`merge_parquets/nrel_merged_2018_2021.parquet`** | Optional legacy merge: **absolute filesystem paths** (e.g. TACC). For laptops prefer the `_tar` parquet + tar. |
| **`nrel_images_2018_128.tar`** | ~1.1 GB archive of 128×128 sky images; member names match the arcnames in `nrel_merged_2018_tar.parquet`. |
| **`nrel_images_2018_128_index.csv`** | Optional manifest / index for building or checking the tar (used by build scripts). |
| **`nrel_images_2018_index.csv`** | Optional index for the larger 2018 image set naming. |
| **`weather/*.csv`** | One CSV per day: NREL SRRL weather for merging into parquets (used when **rebuilding** merges locally). |

**How to use (no rebuilding):** place the two merge files and the `.tar` as above, then run baselines from repo root (`python baselines/run_baselines_2018_tar.py`) or use `data_access/nrel_dataset.py` for PyTorch (see `data_access/README.md`).
