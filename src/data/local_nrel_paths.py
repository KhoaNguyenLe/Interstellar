"""
Default paths for the local 2018 data bundle:

  data/preprocessed/nrel_merged_2018_tar.parquet  -- tabular + tar arcnames
  data/images/nrel_images_2018_128.tar            -- 128x128 images

Repo root = two levels above this file (src/data/ -> repo root).
"""

from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_parquet_2018_tar() -> Path:
    return repo_root() / "data" / "preprocessed" / "nrel_merged_2018_tar.parquet"


def default_tar_2018_128() -> Path:
    return repo_root() / "data" / "images" / "nrel_images_2018_128.tar"
