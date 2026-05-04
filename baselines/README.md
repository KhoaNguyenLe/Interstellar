# `baselines/` — evaluation baselines (B4, B5, B7)

Run scripts **from the repository root** so default paths resolve to `data/...`.

| File | Purpose |
|------|---------|
| **`b4_sensor_only_perez.py`** | **B4:** optimal tracker angle from GHI/DNI/DHI only (Perez sweep); compares to **B1** astronomical tracking. Outputs CSV, metrics JSON, plot under `--output-dir`. |
| **`b5_smart_persistence.py`** | **B5:** CSI-based “smart persistence” rule vs B1; same output style as B4. |
| **`b7_red_blue_cloud_fraction.py`** | **B7:** R/B cloud fraction from sky images → horizontal vs B1; needs images via **`--tar`** or filesystem paths + `--remap-prefix`. |
| **`run_baselines_2018_tar.py`** | Runs B4 → B5 → B7 on `data/merge_parquets/nrel_merged_2018_tar.parquet` + `data/nrel_images_2018_128.tar`. |

**Examples**

```bash
pip install -r requirements.txt
python baselines/b4_sensor_only_perez.py --output-dir results
python baselines/run_baselines_2018_tar.py --output-dir results/2018_tar
python baselines/run_baselines_2018_tar.py --max-rows 5000 --max-rows-b7 500   # faster smoke test
```

**B1 / B2:** computed inside these scripts as comparators (astronomical tracking and always-horizontal POA), not separate executables.
