"""Interstellar project configuration -- NREL SRRL site and tracker parameters."""

from pathlib import Path

# Repository root (parent of src/)
REPO_ROOT = Path(__file__).resolve().parents[1]

# --- NREL SRRL Site (Golden, CO) ---
LATITUDE = 39.742
LONGITUDE = -105.18
ALTITUDE = 1829  # meters
TIMEZONE = "MST"

# --- Single-Axis Tracker ---
AXIS_TILT = 0        # Horizontal axis
AXIS_AZIMUTH = 180   # N-S axis (pvlib convention: 180 = south-facing)
MAX_ANGLE = 90       # Maximum rotation in either direction
ANGLE_STEP = 1       # Sweep resolution in degrees

# --- Default Data Paths ---
DATA_DIR = REPO_ROOT / "data"
PREPROCESSED_DIR = DATA_DIR / "preprocessed"
METEOROLOGICAL_DIR = DATA_DIR / "meteorological"
IMAGES_DIR = DATA_DIR / "images"
RESULTS_DIR = REPO_ROOT / "results"

# Default files (2018 local bundle)
DEFAULT_PARQUET = PREPROCESSED_DIR / "nrel_merged_2018_tar.parquet"
DEFAULT_TAR = IMAGES_DIR / "nrel_images_2018_128.tar"
