# `data_access/` — code that reads or builds the dataset

Add this folder to `PYTHONPATH` when importing modules from elsewhere, e.g.:

`PYTHONPATH=data_access python your_train_script.py`

| File | Purpose |
|------|---------|
| **`local_nrel_paths.py`** | Single place for default repo paths: `data/merge_parquets/...`, `data/nrel_images_2018_128.tar`. Import `repo_root()`, `default_parquet_2018_tar()`, etc. |
| **`tar_image_store.py`** | Opens the image `.tar` once, loads PIL images by **arcname** (string stored in parquet). Used by baselines B7 and `nrel_dataset`. |
| **`nrel_dataset.py`** | PyTorch `Dataset` + `get_dataloaders`: 6-channel image stack, aux features, `Optimal_Angle` / `Sky_Condition` labels. **Requires** `torch`, `torchvision` (install separately). Run sanity check: `python data_access/nrel_dataset.py` from repo root (needs `data/` files present). |
| **`inspect_nrel_merged_parquet.py`** | Prints schema/stats for a merged parquet vs expected columns. `python data_access/inspect_nrel_merged_parquet.py --path data/merge_parquets/....parquet` |
| **`build_nrel_parquet_tar.py`** | **Rebuild** the 2018 tar-indexed parquet from local weather, index CSV, and tar listing. Defaults `LOCAL_NREL` to this repo’s `data/` (override with env var). |
| **`build_nrel_parquet_with_optimal_angle.py`** | Reference **TACC-oriented** builder for the 4-year merge (paths inside file point at HPC layout unless you edit). |

**Typical flow:** collaborators only need `local_nrel_paths`, `tar_image_store`, and `nrel_dataset` for training; rebuild scripts are optional if you ship prebuilt parquets.
