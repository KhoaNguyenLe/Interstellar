"""
Default paths for the local 2018 Box/TACC-free bundle:

  data/merge_parquets/nrel_merged_2018_tar.parquet  — tabular + tar arcnames
  data/nrel_images_2018_128.tar                     — 128×128 images

Repo root = parent of the `data_access/` directory.
"""

from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_parquet_2018_tar() -> Path:
    return repo_root() / "data" / "merge_parquets" / "nrel_merged_2018_tar.parquet"


def default_tar_2018_128() -> Path:
    return repo_root() / "data" / "nrel_images_2018_128.tar"


def legacy_parquet_4yr() -> Path:
    """Older full merge with TACC filesystem paths (optional)."""
    return repo_root() / "data" / "merge_parquets" / "nrel_merged_2018_2021.parquet"
