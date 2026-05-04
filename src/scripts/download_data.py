"""
Download Interstellar dataset files from HuggingFace.

Usage:
    python src/scripts/download_data.py
    python src/scripts/download_data.py --subset preprocessed
    python src/scripts/download_data.py --subset images
"""

import argparse
import sys
from pathlib import Path

try:
    from huggingface_hub import hf_hub_download, snapshot_download
except ImportError:
    print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
    sys.exit(1)

# Update this once the HuggingFace repo is created
HF_REPO_ID = "KhoaNguyenLe/interstellar-nrel-srrl"
HF_REPO_TYPE = "dataset"

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def download_preprocessed():
    """Download preprocessed parquet files."""
    dest = DATA_DIR / "preprocessed"
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading preprocessed data to {dest} ...")
    hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        filename="preprocessed/nrel_merged_2018_tar.parquet",
        local_dir=DATA_DIR,
    )
    print("Done.")


def download_images():
    """Download sky image tar archives."""
    dest = DATA_DIR / "images"
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading image archives to {dest} ...")
    hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        filename="images/nrel_images_2018_128.tar",
        local_dir=DATA_DIR,
    )
    print("Done.")


def download_meteorological():
    """Download raw meteorological CSVs."""
    dest = DATA_DIR / "meteorological"
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading meteorological data to {dest} ...")
    hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        filename="meteorological/weather_2018.tar.gz",
        local_dir=DATA_DIR,
    )
    print("Done. Extract with: tar -xzf data/meteorological/weather_2018.tar.gz -C data/meteorological/")


def download_all():
    """Download everything."""
    download_preprocessed()
    download_images()
    download_meteorological()


def main():
    parser = argparse.ArgumentParser(description="Download Interstellar dataset from HuggingFace")
    parser.add_argument(
        "--subset",
        choices=["all", "preprocessed", "images", "meteorological"],
        default="all",
        help="Which subset to download (default: all)",
    )
    args = parser.parse_args()

    if args.subset == "all":
        download_all()
    elif args.subset == "preprocessed":
        download_preprocessed()
    elif args.subset == "images":
        download_images()
    elif args.subset == "meteorological":
        download_meteorological()


if __name__ == "__main__":
    main()
