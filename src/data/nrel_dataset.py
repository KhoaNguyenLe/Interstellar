"""
nrel_dataset.py

PyTorch Dataset for the sky-image tracker control project.

Each sample contains:
  - images     : 6 sky image products stacked as (18, 128, 128) tensor
                 [Projection_UE, Projection_NE, Raw_UE, Raw_NE,
                  Segmented_CDOC, Segmented_BRBG] × RGB
  - aux        : (11,) auxiliary feature vector
                 [Solar_Zenith, Solar_Azimuth, Solar_Elevation,
                  Clearsky_GHI, Clearsky_DNI, Clearsky_DHI,
                  CSI, Diffuse_Fraction,
                  Day_of_Year (sin), Day_of_Year (cos),
                  Minute_of_Day (sin), Minute_of_Day (cos)]
  - angle      : scalar float32  — Optimal_Angle  (regression label)
  - sky_class  : scalar int64    — Sky_Condition  (classification label)
                 0=clear, 1=partly_cloudy, 2=overcast, 3=unknown

Usage
-----
    from nrel_dataset import NRELDataset, get_dataloaders
    from tar_image_store import TarImageStore

    train_ds, val_ds = get_dataloaders(
        parquet_path = "data/merge_parquets/nrel_merged_2018_tar.parquet",
        tar_path     = "data/nrel_images_2018_128.tar",
        split        = "train",   # "train" | "val" | "all"
        val_months   = [11, 12],  # held-out months for local val
    )
"""

import math
import sys
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

# Sibling module import (works both as package and standalone script)
try:
    from .tar_image_store import TarImageStore
except ImportError:
    _data_dir = Path(__file__).resolve().parent
    if str(_data_dir) not in sys.path:
        sys.path.insert(0, str(_data_dir))
    from tar_image_store import TarImageStore  # noqa: E402

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ─── Sky condition label map ──────────────────────────────────────────────────
SKY_CLASS_MAP = {
    "clear":         0,
    "partly_cloudy": 1,
    "overcast":      2,
    "unknown":       3,
}

# ─── Image column order (determines channel order in the stacked tensor) ──────
# Maps human-readable image type names to their parquet column names.
# Each column stores the archive path to a 128×128 RGB image in the tar file.
IMAGE_TYPE_TO_COLUMN = {
    "Projection_UE":  "projection_ue_path",
    "Projection_NE":  "projection_ne_path",
    "Raw_UE":         "raw_ue_path",
    "Raw_NE":         "raw_ne_path",
    "Segmented_CDOC": "segmented_cdoc_path",
    "Segmented_BRBG": "segmented_brbg_path",
}

# Default for backward compatibility: all 6 image types (18 channels)
ALL_IMAGE_TYPES = list(IMAGE_TYPE_TO_COLUMN.keys())
IMAGE_COLUMNS = list(IMAGE_TYPE_TO_COLUMN.values())


def _resolve_image_columns(
    image_types: str | List[str] | None,
) -> List[str]:
    """
    Convert user-facing image type names to parquet column names.

    Parameters
    ----------
    image_types : str, list of str, or None
        Which sky-image products to include.  Valid names:
            "Raw_UE", "Raw_NE", "Projection_UE", "Projection_NE",
            "Segmented_CDOC", "Segmented_BRBG"
        A single string selects one type; a list selects several.
        None selects all 6 (backward compatible).

    Returns
    -------
    list of parquet column names, e.g. ["raw_ue_path"]
    """
    if image_types is None:
        return IMAGE_COLUMNS
    if isinstance(image_types, str):
        image_types = [image_types]
    cols = []
    for t in image_types:
        if t not in IMAGE_TYPE_TO_COLUMN:
            raise ValueError(
                f"Unknown image type {t!r}. "
                f"Valid types: {list(IMAGE_TYPE_TO_COLUMN.keys())}"
            )
        cols.append(IMAGE_TYPE_TO_COLUMN[t])
    return cols

# ─── Auxiliary feature columns ────────────────────────────────────────────────
# Day_of_Year and Minute_of_Day are encoded as sin/cos pairs (cyclical)
# so they don't have a discontinuity at year/day boundaries
SCALAR_AUX_COLUMNS = [
    "Solar_Zenith",
    "Solar_Azimuth",
    "Solar_Elevation",
    "Clearsky_GHI",
    "Clearsky_DNI",
    "Clearsky_DHI",
    "CSI",
    "Diffuse_Fraction",
]
# Total aux dim = 8 scalars + 2 (DoY sin/cos) + 2 (MoD sin/cos) = 12

# ─── Normalization stats for auxiliary features ───────────────────────────────
# Approximate ranges — computed from NREL SRRL climatology
# These keep all features in roughly [-1, 1] or [0, 1]
AUX_NORM = {
    "Solar_Zenith":    (90.0,  90.0),   # (mean, std) — centre at 90, scale by 90
    "Solar_Azimuth":   (180.0, 180.0),
    "Solar_Elevation": (30.0,  30.0),
    "Clearsky_GHI":    (400.0, 400.0),
    "Clearsky_DNI":    (500.0, 500.0),
    "Clearsky_DHI":    (150.0, 150.0),
    "CSI":             (0.5,   0.5),
    "Diffuse_Fraction":(0.5,   0.5),
}

# ─── Image transforms ─────────────────────────────────────────────────────────
# Images are already 128×128 in the tar. We normalise per-channel with
# ImageNet stats as a starting point (fine for transfer learning with
# pretrained backbones). Segmentation masks use the same pipeline for
# simplicity — revisit if you add a dedicated mask branch.

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

def _make_transforms(augment: bool) -> transforms.Compose:
    ops = [transforms.ToTensor()]  # HWC uint8 → CHW float32 [0,1]
    if augment:
        ops += [
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        ]
    ops.append(transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD))
    return transforms.Compose(ops)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
class NRELDataset(Dataset):
    """
    Parameters
    ----------
    parquet_path : str | Path
        Path to nrel_merged_2018_tar.parquet (or the full TACC parquet).
    tar_path : str | Path
        Path to nrel_images_2018_128.tar.
    indices : array-like, optional
        Row indices into the parquet to include. If None, use all rows.
    augment : bool
        Apply random augmentations (use True for training split only).
    daytime_only : bool
        If True, drop rows where GHI <= 10 W/m² (nighttime / near-zero).
    drop_unknown_sky : bool
        If True, drop rows with Sky_Condition == "unknown".
    compute_poa_curves : bool
        If True, precompute a POA-vs-angle lookup table for each sample
        using pvlib's Perez model.  This enables energy-based loss functions
        (POARegretLoss, HorizonRegretLoss) but adds a few seconds to init.
    poa_angle_step : int
        Spacing (in degrees) of the POA lookup grid.  Default 5° gives
        25 grid points from -60° to +60°, which is a good balance between
        interpolation accuracy (<0.3% error) and memory.
    image_types : str, list of str, or None
        Which sky-image products to load per timestamp.  Valid names:
            "Raw_UE", "Raw_NE", "Projection_UE", "Projection_NE",
            "Segmented_CDOC", "Segmented_BRBG"
        A single string selects one type (3 channels); a list selects
        several (3 channels each).  Default "Raw_UE" (3 channels).
        Pass None to load all 6 types (18 channels, legacy behaviour).
    action_thresholds : tuple of (float, float), optional
        (track_thresh, horiz_thresh) in degrees.  Used to derive discrete
        action labels: 0=track (|optimal - astro| < track_thresh),
        1=horizontal (|optimal| < horiz_thresh), 2=intermediate.
        Default (5.0, 5.0).
    """

    def __init__(
        self,
        parquet_path: str | Path,
        tar_path: str | Path,
        indices: Optional[np.ndarray] = None,
        augment: bool = False,
        daytime_only: bool = True,
        drop_unknown_sky: bool = True,
        image_types: str | List[str] | None = "Raw_UE",
        compute_poa_curves: bool = False,
        poa_angle_step: int = 5,
        action_thresholds: Tuple[float, float] = (5.0, 5.0),
    ):
        self.tar_path   = Path(tar_path)
        self.transform  = _make_transforms(augment)
        self._tar_store = None  # opened lazily per worker (see _get_store)

        # Load parquet
        df = pd.read_parquet(parquet_path)

        # Optional filters
        if daytime_only:
            df = df[df["GHI"] > 10].copy()
        if drop_unknown_sky:
            df = df[df["Sky_Condition"] != "unknown"].copy()

        # Apply index subset
        if indices is not None:
            df = df.iloc[indices].copy()

        df = df.reset_index(drop=True)
        self.df = df

        # Pre-extract numpy arrays for speed (avoids per-sample pandas overhead)
        self._aux = self._build_aux_array(df)
        self._angles     = df["Optimal_Angle"].to_numpy(dtype=np.float32)
        self._sky_labels = df["Sky_Condition"].map(SKY_CLASS_MAP).to_numpy(dtype=np.int64)

        # Resolve which image types to load and store column data
        self._image_columns = _resolve_image_columns(image_types)
        self.n_image_channels = len(self._image_columns) * 3
        self._img_cols = [df[c].tolist() for c in self._image_columns]

        # Optimal POA (always available — used by energy-based losses)
        self._optimal_poa = df["Optimal_POA"].to_numpy(dtype=np.float32)

        # POA-vs-angle lookup curves (opt-in, adds a few seconds)
        self._has_poa_curves = compute_poa_curves
        if compute_poa_curves:
            self._poa_curves, self.poa_angle_grid = self._build_poa_curves(
                df, angle_step=poa_angle_step,
            )
        else:
            self.poa_angle_grid = None
            self._poa_curves = None

        # Discrete action labels for classification loss
        self._action_labels = self._build_action_labels(
            df, thresholds=action_thresholds,
        )

    # ── Auxiliary feature array ───────────────────────────────────────────────
    def _build_aux_array(self, df: pd.DataFrame) -> np.ndarray:
        """
        Build (N, 12) float32 auxiliary feature array.
        Scalar features are z-score normalised.
        Day_of_Year and Minute_of_Day are sin/cos encoded.
        """
        parts = []

        # Normalised scalar features
        for col, (mean, std) in AUX_NORM.items():
            vals = df[col].to_numpy(dtype=np.float32)
            vals = np.nan_to_num(vals, nan=0.0)
            parts.append(((vals - mean) / std).reshape(-1, 1))

        # Cyclical encoding: Day of Year (period=365)
        doy = df["Day_of_Year"].to_numpy(dtype=np.float32)
        parts.append(np.sin(2 * math.pi * doy / 365).reshape(-1, 1))
        parts.append(np.cos(2 * math.pi * doy / 365).reshape(-1, 1))

        # Cyclical encoding: Minute of Day (period=1440)
        mod = df["Minute_of_Day"].to_numpy(dtype=np.float32)
        parts.append(np.sin(2 * math.pi * mod / 1440).reshape(-1, 1))
        parts.append(np.cos(2 * math.pi * mod / 1440).reshape(-1, 1))

        return np.concatenate(parts, axis=1).astype(np.float32)  # (N, 12)

    # ── POA curve precomputation ────────────────────────────────────────────
    def _build_poa_curves(
        self, df: pd.DataFrame, angle_step: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Precompute POA irradiance at a grid of tracker angles for every sample.

        This runs once at init time.  For each grid angle we call pvlib's
        get_total_irradiance with full numpy vectorisation (one call processes
        ALL N samples at that angle), so 25 angles × N samples takes only
        a few seconds.

        Returns
        -------
        poa_curves : (N, G) float32 array — POA at each grid angle
        angle_grid : (G,)   float32 array — the grid angles in degrees
        """
        from pvlib.irradiance import get_total_irradiance, get_extra_radiation

        angle_grid = np.arange(-60, 60 + angle_step, angle_step, dtype=np.float32)
        G = len(angle_grid)
        N = len(df)

        zenith  = df["Solar_Zenith"].to_numpy(dtype=float)
        azimuth = df["Solar_Azimuth"].to_numpy(dtype=float)
        ghi = df["GHI"].to_numpy(dtype=float)
        dni = df["DNI"].to_numpy(dtype=float)
        dhi = df["DHI"].to_numpy(dtype=float)
        times = pd.DatetimeIndex(pd.to_datetime(df["Datetime"]))
        dni_extra = get_extra_radiation(times).values

        curves = np.zeros((N, G), dtype=np.float32)
        for i, angle in enumerate(angle_grid):
            tilt = abs(float(angle))
            saz = 90.0 if angle < 0 else (270.0 if angle > 0 else 180.0)
            poa = get_total_irradiance(
                surface_tilt=tilt, surface_azimuth=saz,
                solar_zenith=zenith, solar_azimuth=azimuth,
                dni=dni, ghi=ghi, dhi=dhi, dni_extra=dni_extra,
                model="perez",
            )["poa_global"]
            poa = np.asarray(poa, dtype=np.float32)
            curves[:, i] = np.nan_to_num(poa, nan=0.0).clip(min=0.0)

        print(f"  POA curves: {N:,} samples × {G} angles "
              f"({angle_grid[0]:.0f}° to {angle_grid[-1]:.0f}°, "
              f"step {angle_step}°)")
        return curves, angle_grid

    # ── Action labels for classification ──────────────────────────────────────
    def _build_action_labels(
        self, df: pd.DataFrame, thresholds: Tuple[float, float] = (5.0, 5.0),
    ) -> np.ndarray:
        """
        Derive discrete action labels from the optimal and astronomical angles.

        Classes:
            0 = "track"        — optimal angle is within `track_thresh` of
                                 the astronomical angle (sun-tracking works fine)
            1 = "horizontal"   — optimal angle is within `horiz_thresh` of 0°
                                 (panel should go flat, typically overcast)
            2 = "intermediate" — optimal angle differs from both (edge cases:
                                 partly cloudy, transition periods)

        Parameters
        ----------
        df : DataFrame with Optimal_Angle and B1_Astro_Angle columns
        thresholds : (track_thresh, horiz_thresh) in degrees

        Returns
        -------
        (N,) int64 array of class labels
        """
        track_thresh, horiz_thresh = thresholds
        opt = df["Optimal_Angle"].to_numpy(dtype=np.float32)
        astro = df["B1_Astro_Angle"].to_numpy(dtype=np.float32)

        labels = np.full(len(df), 2, dtype=np.int64)        # default: intermediate
        labels[np.abs(opt - astro) < track_thresh] = 0      # track
        labels[np.abs(opt) < horiz_thresh] = 1               # horizontal
        return labels

    # ── Lazy tar opener (one per DataLoader worker) ───────────────────────────
    def _get_store(self):
        """
        Open the tar store lazily. Each DataLoader worker calls this on
        its first __getitem__, ensuring no shared file handles across processes.
        """
        if self._tar_store is None:
            self._tar_store = TarImageStore(self.tar_path)
        return self._tar_store

    # ── Dataset interface ─────────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        store = self._get_store()

        # Load and stack all 6 image products → (18, 128, 128)
        image_tensors = []
        for col_list in self._img_cols:
            arcname = col_list[idx]
            try:
                img = store.load_rgb(arcname)           # PIL RGB 128×128
            except Exception:
                # Fallback: black image if a file is somehow missing in tar
                img = _black_image()
            image_tensors.append(self.transform(img))   # (3, 128, 128)

        images = torch.cat(image_tensors, dim=0)        # (18, 128, 128)

        sample = {
            "images":       images,                                               # (18, 128, 128)
            "aux":          torch.from_numpy(self._aux[idx]),                     # (12,)
            "angle":        torch.tensor(self._angles[idx], dtype=torch.float32), # scalar
            "sky_class":    torch.tensor(self._sky_labels[idx], dtype=torch.long),# scalar
            "optimal_poa":  torch.tensor(self._optimal_poa[idx], dtype=torch.float32),
            "action_class": torch.tensor(self._action_labels[idx], dtype=torch.long),
        }
        if self._has_poa_curves:
            sample["poa_curve"] = torch.from_numpy(self._poa_curves[idx])  # (G,)
        return sample

    def __del__(self):
        if self._tar_store is not None:
            try:
                self._tar_store.close()
            except Exception:
                pass


def _black_image():
    from PIL import Image
    return Image.fromarray(np.zeros((128, 128, 3), dtype=np.uint8))


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: train/val split by month
# ─────────────────────────────────────────────────────────────────────────────
def get_dataloaders(
    parquet_path: str | Path,
    tar_path: str | Path,
    val_months: List[int] = [11, 12],
    batch_size: int = 32,
    num_workers: int = 4,
    daytime_only: bool = True,
    drop_unknown_sky: bool = True,
    image_types: str | List[str] | None = "Raw_UE",
    compute_poa_curves: bool = False,
    poa_angle_step: int = 5,
    sequential: bool = False,
    augment: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    Split the parquet by month into train/val DataLoaders.

    Parameters
    ----------
    parquet_path : path to the tar-indexed parquet
    tar_path     : path to nrel_images_2018_128.tar
    val_months   : list of month numbers to hold out for validation
                   (e.g. [11, 12] = Nov + Dec)
    batch_size   : samples per batch
    num_workers  : DataLoader worker processes (0 = main process only)
    image_types  : which sky-image products to load.  Default "Raw_UE"
                   (3 channels).  Pass a list for multiple types or None
                   for all 6 (18 channels).
    compute_poa_curves : if True, precompute POA lookup tables (needed for
                         POARegretLoss and HorizonRegretLoss)
    poa_angle_step : grid spacing in degrees for POA curves (default 5°)
    sequential : if True, train loader serves samples in temporal order
                 (required for HorizonRegretLoss). Default False (shuffled).
    augment : if True, apply random augmentations (flips, colour jitter) to
              training images. Default False.

    Returns
    -------
    train_loader, val_loader
    """
    df = pd.read_parquet(parquet_path)
    if daytime_only:
        df = df[df["GHI"] > 10]
    if drop_unknown_sky:
        df = df[df["Sky_Condition"] != "unknown"]
    df = df.reset_index(drop=True)

    months = pd.to_datetime(df["Datetime"]).dt.month
    val_mask   = months.isin(val_months)
    train_idx  = np.where(~val_mask)[0]
    val_idx    = np.where(val_mask)[0]

    ds_kwargs = dict(
        daytime_only=False, drop_unknown_sky=False,  # already filtered above
        image_types=image_types,
        compute_poa_curves=compute_poa_curves,
        poa_angle_step=poa_angle_step,
    )
    train_ds = NRELDataset(
        parquet_path, tar_path,
        indices=train_idx, augment=augment and not sequential,
        **ds_kwargs,
    )
    val_ds = NRELDataset(
        parquet_path, tar_path,
        indices=val_idx, augment=False,
        **ds_kwargs,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=not sequential,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    print(f"Train samples : {len(train_ds):,}  ({len(train_loader)} batches)")
    print(f"Val samples   : {len(val_ds):,}  ({len(val_loader)} batches)")

    return train_loader, val_loader


# ─────────────────────────────────────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from local_nrel_paths import default_parquet_2018_tar, default_tar_2018_128

    PARQUET = default_parquet_2018_tar()
    TAR = default_tar_2018_128()
    if not PARQUET.is_file():
        print(f"[ERROR] Missing parquet: {PARQUET}", file=sys.stderr)
        sys.exit(1)
    if not TAR.is_file():
        print(f"[ERROR] Missing tar: {TAR}", file=sys.stderr)
        sys.exit(1)

    print("Loading dataset...")
    ds = NRELDataset(PARQUET, TAR, augment=False)
    print(f"Total samples: {len(ds):,}")

    print("\nFetching sample 0...")
    sample = ds[0]
    print(f"  images    : {sample['images'].shape}   dtype={sample['images'].dtype}")
    print(f"  aux       : {sample['aux'].shape}       dtype={sample['aux'].dtype}")
    print(f"  angle     : {sample['angle'].item():.2f}°")
    print(f"  sky_class : {sample['sky_class'].item()}  "
          f"({list(SKY_CLASS_MAP.keys())[sample['sky_class'].item()]})")

    print("\nTesting DataLoader (2 batches)...")
    train_loader, val_loader = get_dataloaders(
        PARQUET, TAR,
        val_months=[11, 12],
        batch_size=8,
        num_workers=0,  # 0 for quick local test
    )
    for i, batch in enumerate(train_loader):
        print(f"  Batch {i}: images={batch['images'].shape} "
              f"aux={batch['aux'].shape} "
              f"angle={batch['angle'].shape} "
              f"sky_class={batch['sky_class'].shape}")
        if i == 1:
            break

    print("\nAll checks passed.")