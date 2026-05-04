"""
B7 Baseline: Red-blue cloud fraction

Research plan (Section 4):
  B7 Red-blue cloud fraction:
    R/B > 0.6 cloud mask → cloud fraction → threshold

This implementation uses sky images (no irradiance sensors beyond what's needed
to evaluate POA) to decide whether to deviate from astronomical tracking:
  1) For each image, compute per-pixel ratio r/(b+eps) (using RGB channels).
  2) Cloud mask: ratio > rb_pixel_threshold  (default 0.6 per plan)
  3) Cloud fraction = mean(mask)
  4) Control action:
        if cloud_fraction > cloud_fraction_threshold -> horizontal (angle = 0°)
        else -> astronomical tracking angle (B1)

For evaluation, we compute POA irradiance for B7 and compare vs B1 (astronomical)
using Perez transposition, requiring co-located irradiance (GHI/DNI/DHI) at the
same timestamps as images. This mirrors the repo's baseline style and keeps B7 a
purely "image-derived decision rule" baseline.

Inputs (default: merged NREL parquet from this project):
  - --parquet: tries data/merge_parquets/nrel_merged_2018_tar.parquet, then legacy
    data/merge_parquets/nrel_merged_2018_2021.parquet. Columns: Datetime, GHI/DNI/DHI + --image-column.
  - Tar bundle: for nrel_merged_2018_tar.parquet, image columns hold **tar arcnames**.
    Use --tar PATH or rely on auto data/nrel_images_2018_128.tar when present.
  - Filesystem bundle: TACC-style absolute paths → --remap-prefix OLD NEW and/or --image-root.
  - --images-dir + --data: directory of images aligned by filename timestamp to CSV.

Synthetic mode (explicit only):
  - --synthetic: generates fake images + irradiance for smoke tests.

Outputs (in --output-dir, default: results/):
  - b7_timeseries.csv          : angles, POA, cloud fraction time series
  - b7_metrics.json            : summary metrics
  - b7_vs_b1_comparison.png    : plot (angles, POA, cloud fraction)
"""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pvlib.irradiance import get_extra_radiation, get_total_irradiance
from pvlib.solarposition import get_solarposition
from pvlib.tracking import singleaxis

# ─── Site Configuration (NREL SRRL, Golden, CO) ─────────────────────────────
LATITUDE = 39.742
LONGITUDE = -105.18
ALTITUDE = 1829  # meters
# Match merged parquet / NREL weather export (MST).
TIMEZONE = "MST"

# ─── Tracker Configuration ────────────────────────────────────────────────
AXIS_TILT = 0
AXIS_AZIMUTH = 180
MAX_ANGLE = 90


def load_real_data(csv_path: str) -> pd.DataFrame:
    """Load BMS irradiance CSV with columns timestamp, ghi, dni, dhi (case-insensitive)."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    col_map = {}
    for col in df.columns:
        if "timestamp" in col or ("date" in col and "update" not in col) or "time" in col:
            col_map[col] = "timestamp"
        elif "ghi" in col or "global" in col:
            if "ghi" not in col_map.values():
                col_map[col] = "ghi"
        elif "dni" in col or "direct" in col:
            if "dni" not in col_map.values():
                col_map[col] = "dni"
        elif "dhi" in col or "diffuse" in col:
            if "dhi" not in col_map.values():
                col_map[col] = "dhi"

    df = df.rename(columns=col_map)
    required = {"timestamp", "ghi", "dni", "dhi"}
    missing = required - set(df.columns)
    if missing:
        print(f"[ERROR] Missing columns after mapping: {missing}")
        print(f"        Available columns: {list(df.columns)}")
        print(f"        Column mapping used: {col_map}")
        sys.exit(1)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize(TIMEZONE)
    df = df.set_index("timestamp")
    df = df[["ghi", "dni", "dhi"]].dropna()
    df = df.clip(lower=0)
    print(f"[INFO] Loaded {len(df)} irradiance records from {csv_path}")
    return df


def default_parquet_path() -> Path | None:
    root = Path(__file__).resolve().parents[1]
    p2018 = root / "data" / "merge_parquets" / "nrel_merged_2018_tar.parquet"
    if p2018.is_file():
        return p2018
    legacy = root / "data" / "merge_parquets" / "nrel_merged_2018_2021.parquet"
    if legacy.is_file():
        return legacy
    return None


def default_tar_path() -> Path | None:
    p = Path(__file__).resolve().parents[1] / "data" / "nrel_images_2018_128.tar"
    return p if p.is_file() else None


def _get_tar_image_store_class():
    """Import TarImageStore from data_access/ (script may be run as file, not package)."""
    data_dir = Path(__file__).resolve().parents[1] / "data_access"
    if str(data_dir) not in sys.path:
        sys.path.insert(0, str(data_dir))
    from tar_image_store import TarImageStore  # noqa: WPS433

    return TarImageStore


def resolve_image_path(
    raw: str,
    path_remaps: list[tuple[str, str]] | None = None,
    image_root: str | Path | None = None,
) -> Path:
    """
    Turn a path string from the parquet into a local filesystem path.

    - Expands ${VAR} and ~ in each prefix and in the path.
    - Applies --remap-prefix rules in order: if path starts with FROM, replace that
      prefix with TO (so TACC /work/.../NREL3 can point at a laptop copy).
    - If --image-root is set and the path is not absolute, joins (image_root / path).
    """
    s = os.path.expandvars(os.path.expanduser(str(raw).strip()))
    for old, new in path_remaps or ():
        old_e = os.path.expandvars(os.path.expanduser(old.rstrip("/")))
        new_e = os.path.expandvars(os.path.expanduser(new.rstrip("/")))
        if s.startswith(old_e):
            s = new_e + s[len(old_e) :]
    p = Path(s)
    if image_root is not None and not p.is_absolute():
        p = Path(os.path.expandvars(os.path.expanduser(str(image_root)))) / p
    return p


def load_parquet_rows_for_b7(
    parquet_path: str | Path,
    image_column: str = "projection_ue_path",
    max_rows: int | None = None,
    path_remaps: list[tuple[str, str]] | None = None,
    image_root: str | Path | None = None,
    tar_path: str | Path | None = None,
) -> tuple[pd.DatetimeIndex, list[Image.Image], pd.DataFrame]:
    """
    Load rows from merged parquet: image reference + GHI/DNI/DHI per Datetime.

    If ``tar_path`` is set, image column values are **tar arcnames** (e.g.
    ``20180101/20180101073000_Projection_UE.jpg``) loaded via TarImageStore.

    Otherwise values are filesystem paths (with optional --remap-prefix / --image-root).

    Returns (aligned_idx, list of PIL images, irradiance DataFrame).
    """
    path = Path(parquet_path)
    if not path.is_file():
        print(f"[ERROR] Parquet not found: {path}", file=sys.stderr)
        sys.exit(1)

    cols = ["Datetime", "GHI", "DNI", "DHI", image_column]
    try:
        df = pd.read_parquet(path, columns=cols)
    except Exception as e:
        print(f"[ERROR] Failed to read parquet {path}: {e}", file=sys.stderr)
        sys.exit(1)

    df = df.rename(columns={"GHI": "ghi", "DNI": "dni", "DHI": "dhi", image_column: "_image_path"})
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    if getattr(df["Datetime"].dt, "tz", None) is None:
        df["Datetime"] = df["Datetime"].dt.tz_localize(TIMEZONE)
    else:
        df["Datetime"] = df["Datetime"].dt.tz_convert(TIMEZONE)

    df = df.sort_values("Datetime").dropna(subset=["ghi", "dni", "dhi", "_image_path"])
    if max_rows is not None:
        df = df.head(int(max_rows))

    aligned_ts: list[pd.Timestamp] = []
    aligned_imgs: list[Image.Image] = []
    rows_irr: list[dict] = []
    skipped = 0

    if tar_path is not None:
        TarImageStore = _get_tar_image_store_class()
        store = TarImageStore(tar_path)
        try:
            for _, row in df.iterrows():
                arcname = str(row["_image_path"]).strip()
                if not arcname or arcname.lower() == "nan":
                    skipped += 1
                    continue
                if arcname not in store:
                    skipped += 1
                    continue
                try:
                    aligned_imgs.append(store.load_rgb(arcname))
                except Exception:
                    skipped += 1
                    continue
                ts = pd.Timestamp(row["Datetime"])
                aligned_ts.append(ts)
                rows_irr.append(
                    {
                        "ghi": float(row["ghi"]),
                        "dni": float(row["dni"]),
                        "dhi": float(row["dhi"]),
                    }
                )
        finally:
            store.close()
    else:
        for _, row in df.iterrows():
            img_path = resolve_image_path(str(row["_image_path"]), path_remaps, image_root)
            if not img_path.is_file():
                skipped += 1
                continue
            try:
                aligned_imgs.append(Image.open(img_path))
            except Exception:
                skipped += 1
                continue
            ts = pd.Timestamp(row["Datetime"])
            aligned_ts.append(ts)
            rows_irr.append(
                {
                    "ghi": float(row["ghi"]),
                    "dni": float(row["dni"]),
                    "dhi": float(row["dhi"]),
                }
            )

    if not aligned_ts:
        print(
            "[ERROR] No valid image rows loaded from parquet (missing files or unreadable).",
            file=sys.stderr,
        )
        sys.exit(1)

    aligned_idx = pd.DatetimeIndex(aligned_ts)
    aligned_irr = pd.DataFrame(rows_irr, index=aligned_idx)
    aligned_irr[["ghi", "dni", "dhi"]] = aligned_irr.clip(lower=0)
    print(f"[INFO] Loaded {len(aligned_idx)} image+irradiance rows from parquet (skipped {skipped})")
    return aligned_idx, aligned_imgs, aligned_irr


def rotation_angle_to_surface(rotation_angle: float):
    """Same convention as B4: rotation -> (surface_tilt, surface_azimuth)."""
    surface_tilt = abs(rotation_angle)
    if rotation_angle < 0:
        surface_azimuth = 90.0
    elif rotation_angle > 0:
        surface_azimuth = 270.0
    else:
        surface_azimuth = 180.0
    return surface_tilt, surface_azimuth


def compute_b1_astronomical_angles(solpos: pd.DataFrame) -> np.ndarray:
    """B1: pvlib singleaxis astronomical tracking."""
    zenith = solpos["apparent_zenith"].values
    azimuth = solpos["azimuth"].values
    tracker = singleaxis(
        apparent_zenith=zenith,
        solar_azimuth=azimuth,
        axis_tilt=AXIS_TILT,
        axis_azimuth=AXIS_AZIMUTH,
        max_angle=MAX_ANGLE,
        backtrack=False,
    )
    theta = tracker["tracker_theta"]
    if hasattr(theta, "fillna"):
        return theta.fillna(0).values
    return np.nan_to_num(np.asarray(theta, dtype=float), nan=0.0)


def compute_poa_for_angles(
    idx: pd.DatetimeIndex,
    solpos: pd.DataFrame,
    ghi: np.ndarray,
    dni: np.ndarray,
    dhi: np.ndarray,
    angles_deg: np.ndarray,
) -> np.ndarray:
    """Compute POA (Perez) for one angle per timestep."""
    dni_extra = get_extra_radiation(idx)
    zenith = solpos["apparent_zenith"].values
    azimuth = solpos["azimuth"].values

    poa = np.zeros(len(idx), dtype=float)
    for t in range(len(idx)):
        tilt, saz = rotation_angle_to_surface(float(angles_deg[t]))
        try:
            out = get_total_irradiance(
                surface_tilt=tilt,
                surface_azimuth=saz,
                solar_zenith=float(zenith[t]),
                solar_azimuth=float(azimuth[t]),
                dni=float(dni[t]),
                ghi=float(ghi[t]),
                dhi=float(dhi[t]),
                dni_extra=float(dni_extra.iloc[t]),
                model="perez",
            )
            poa[t] = float(out["poa_global"])
        except Exception:
            poa[t] = 0.0
    return poa


_TIMESTAMP_REGEX = re.compile(
    r"(?P<ts>\d{4}[-_]\d{2}[-_]\d{2}[ T_]\d{2}[-_]\d{2}[-_]\d{2})"
)


def parse_timestamp_from_filename(path: Path) -> pd.Timestamp:
    """
    Extract a timestamp from a filename.
    Accepts patterns like:
      2024-06-15_12-30-00.jpg
      2024_06_15 12_30_00.png
      2024-06-15T12-30-00.webp
    """
    m = _TIMESTAMP_REGEX.search(path.stem)
    if not m:
        raise ValueError(f"No timestamp found in filename: {path.name}")
    ts_raw = m.group("ts")
    ts_norm = (
        ts_raw.replace("_", "-")
        .replace("T", " ")
        .replace("-", "-", 2)  # no-op but keeps intent readable
    )
    # Normalize "YYYY-MM-DD HH-MM-SS" -> "YYYY-MM-DD HH:MM:SS"
    ts_norm = re.sub(r"(\d{4}-\d{2}-\d{2})-(\d{2})-(\d{2})-(\d{2})", r"\1 \2:\3:\4", ts_norm)
    ts_norm = ts_norm.replace("-", ":", 2) if " " in ts_norm and ts_norm.count(":") == 0 else ts_norm
    t = pd.to_datetime(ts_norm, errors="raise")
    if t.tzinfo is None:
        t = t.tz_localize(TIMEZONE)
    else:
        t = t.tz_convert(TIMEZONE)
    return t


def cloud_fraction_red_blue(image: Image.Image, rb_pixel_threshold: float = 0.6, eps: float = 1e-6) -> float:
    """Compute cloud fraction from R/B ratio thresholding."""
    img = image.convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    r = arr[:, :, 0]
    b = arr[:, :, 2]
    rb = r / (b + eps)
    mask = rb > rb_pixel_threshold
    return float(mask.mean())


@dataclass
class SyntheticSkyConfig:
    width: int = 128
    height: int = 128
    rb_clear: float = 0.35
    rb_cloud: float = 0.9
    cloudiness: float = 0.3  # fraction of pixels cloudy
    seed: int = 42


def generate_synthetic_sky_images(
    index: pd.DatetimeIndex,
    cfg: SyntheticSkyConfig,
) -> dict[pd.Timestamp, Image.Image]:
    """Generate synthetic RGB images whose R/B structure yields controllable cloud fraction."""
    rng = np.random.default_rng(cfg.seed)
    images: dict[pd.Timestamp, Image.Image] = {}

    for i, ts in enumerate(index):
        # Vary cloudiness over time a bit for realism
        cloudiness = np.clip(cfg.cloudiness + 0.2 * np.sin(i / 50.0), 0.0, 1.0)
        cloudy = rng.uniform(0, 1, size=(cfg.height, cfg.width)) < cloudiness

        # Construct pixels with approximate R/B ratios:
        # clear pixels: low R relative to B; cloudy pixels: higher R relative to B
        b = rng.uniform(0.4, 1.0, size=(cfg.height, cfg.width))
        r = np.where(
            cloudy,
            np.clip(b * cfg.rb_cloud, 0, 1),
            np.clip(b * cfg.rb_clear, 0, 1),
        )
        g = np.clip((r + b) / 2 + rng.normal(0, 0.03, size=(cfg.height, cfg.width)), 0, 1)

        arr = np.stack([r, g, b], axis=-1)
        img = Image.fromarray((arr * 255).astype(np.uint8), mode="RGB")
        images[ts] = img

    return images


def generate_synthetic_irradiance(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Simple synthetic irradiance aligned to index (uses solar position envelope)."""
    solpos = get_solarposition(index, LATITUDE, LONGITUDE, ALTITUDE)
    zenith = solpos["apparent_zenith"].values
    cos_z = np.clip(np.cos(np.radians(zenith)), 0, None)

    ghi_clear = 1050 * cos_z**1.2
    dni_clear = 950 * np.clip(cos_z**0.4, 0, 1)
    dhi_clear = ghi_clear - dni_clear * cos_z

    # Add mild variability
    rng = np.random.default_rng(7)
    scale = np.clip(0.75 + 0.25 * rng.normal(0, 0.5, size=len(index)), 0.2, 1.1)

    ghi = np.clip(ghi_clear * scale, 0, 1400)
    dni = np.clip(dni_clear * scale**1.5, 0, 1200)
    dhi = np.clip(ghi - dni * cos_z, 0, 800)

    night = zenith > 90
    ghi[night] = 0
    dni[night] = 0
    dhi[night] = 0

    return pd.DataFrame({"ghi": ghi, "dni": dni, "dhi": dhi}, index=index)


def align_images_to_irradiance(
    images: dict[pd.Timestamp, Image.Image],
    irradiance: pd.DataFrame,
    tolerance: str = "2min",
) -> tuple[pd.DatetimeIndex, list[Image.Image], pd.DataFrame]:
    """
    Match each image timestamp to nearest irradiance row within tolerance.
    Returns aligned index (image timestamps), images list, irradiance slice.
    """
    img_times = pd.DatetimeIndex(sorted(images.keys()))
    irr_times = irradiance.index
    tol = pd.Timedelta(tolerance)

    matched_rows = []
    matched_imgs: list[Image.Image] = []
    matched_ts = []

    for ts in img_times:
        # nearest index location
        pos = irr_times.get_indexer([ts], method="nearest")[0]
        if pos < 0:
            continue
        nearest = irr_times[pos]
        if abs(nearest - ts) <= tol:
            matched_rows.append(irradiance.loc[nearest])
            matched_imgs.append(images[ts])
            matched_ts.append(ts)

    if not matched_ts:
        raise ValueError("No image timestamps could be aligned to irradiance within tolerance.")

    aligned_irr = pd.DataFrame(matched_rows, index=pd.DatetimeIndex(matched_ts))
    return pd.DatetimeIndex(matched_ts), matched_imgs, aligned_irr


def metrics_summary(df: pd.DataFrame) -> dict:
    """Energy-gain style summary comparing B7 vs B1 (daytime only)."""
    day = df[df["ghi"] > 10].copy()
    if len(day) == 0:
        return {"error": "No daytime data found"}

    b7 = day["b7_poa"].sum()
    b1 = day["b1_poa"].sum()
    gain = (b7 - b1) / b1 * 100 if b1 > 0 else 0.0

    out = {
        "total_timesteps": int(len(day)),
        "total_energy_b1_Wh_m2": round(float(b1), 1),
        "total_energy_b7_Wh_m2": round(float(b7), 1),
        "energy_gain_b7_vs_b1_pct": round(float(gain), 3),
        "rb_pixel_threshold": float(day["rb_pixel_threshold"].iloc[0]),
        "cloud_fraction_threshold": float(day["cloud_fraction_threshold"].iloc[0]),
        "horizontal_fraction": round(float((day["b7_angle"] == 0).mean()), 3),
    }
    return out


def plot(df: pd.DataFrame, output_path: Path):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    # Mask low-irradiance / near-night periods so the plot focuses on meaningful
    # daytime behavior. We do NOT clip negative angles themselves because for a
    # single-axis tracker they are physically meaningful morning east-facing angles.
    day = df[df["ghi"] > 50].copy()
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle("B7 (R/B Cloud Fraction) vs B1 (Astronomical Tracking)", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.plot(day.index, day["cloud_fraction"], label="Cloud fraction", color="#1E88E5", lw=0.8, alpha=0.9)
    ax.axhline(
        day["cloud_fraction_threshold"].iloc[0],
        color="black",
        lw=0.8,
        alpha=0.5,
        linestyle="--",
        label="threshold",
    )
    ax.set_ylabel("Cloud fraction")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    ax = axes[1]
    ax.plot(day.index, day["b1_angle"], label="B1 angle", color="#7B1FA2", lw=0.8, alpha=0.7)
    ax.plot(day.index, day["b7_angle"], label="B7 angle", color="#00897B", lw=0.8, alpha=0.8)
    ax.set_ylabel("Angle (°)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    ax = axes[2]
    ax.plot(day.index, day["b1_poa"], label="B1 POA", color="#7B1FA2", lw=0.8, alpha=0.7)
    ax.plot(day.index, day["b7_poa"], label="B7 POA", color="#00897B", lw=0.8, alpha=0.8)
    ax.fill_between(
        day.index, day["b1_poa"], day["b7_poa"],
        where=day["b7_poa"] > day["b1_poa"], color="#00897B", alpha=0.15, label="B7 gain"
    )
    ax.set_ylabel("POA (W/m²)")
    ax.set_xlabel("Time")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Plot saved to {output_path}")


def load_images_from_dir(images_dir: Path) -> dict[pd.Timestamp, Image.Image]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
    if not paths:
        raise ValueError(f"No images found in {images_dir}")
    images: dict[pd.Timestamp, Image.Image] = {}
    for p in sorted(paths):
        ts = parse_timestamp_from_filename(p)
        images[ts] = Image.open(p)
    print(f"[INFO] Loaded {len(images)} images from {images_dir}")
    return images


def main():
    parser = argparse.ArgumentParser(description="B7 Baseline: R/B cloud fraction -> horizontal vs astronomical")
    parser.add_argument(
        "--parquet",
        type=str,
        default=None,
        help="Merged NREL parquet (Datetime, GHI, DNI, DHI, + --image-column). "
        "Default: 2018 tar-indexed parquet, then legacy 4-year merge if present.",
    )
    parser.add_argument(
        "--image-column",
        type=str,
        default="projection_ue_path",
        help="Parquet column: filesystem path or tar arcname (e.g. projection_ue_path).",
    )
    parser.add_argument(
        "--tar",
        type=str,
        default=None,
        help=(
            "Tar archive of 128×128 images (arcnames match parquet). "
            "If omitted and parquet is nrel_merged_2018_tar.parquet, uses "
            "data/nrel_images_2018_128.tar when that file exists."
        ),
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional: only process first N rows of parquet (after sort) for debugging.",
    )
    parser.add_argument(
        "--remap-prefix",
        nargs=2,
        metavar=("FROM", "TO"),
        action="append",
        default=None,
        help=(
            "Repeatable. Rewrite image path prefixes from parquet (e.g. TACC /work/... "
            "→ local mirror). Example: --remap-prefix /work/11156/vigmanjrekar/ls6 /Volumes/nrel_mirror"
        ),
    )
    parser.add_argument(
        "--image-root",
        type=str,
        default=None,
        help="If parquet paths are relative, prepend this directory (absolute paths ignore this).",
    )
    parser.add_argument("--images-dir", type=str, default=None, help="Directory of sky images (jpg/png/webp).")
    parser.add_argument("--data", type=str, default=None, help="Path to BMS CSV with ghi/dni/dhi (with --images-dir).")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for outputs.")
    parser.add_argument("--rb-pixel-threshold", type=float, default=0.6, help="R/B threshold for cloud mask (plan: 0.6).")
    parser.add_argument("--cloud-fraction-threshold", type=float, default=0.5, help="Cloud fraction threshold for horizontal action.")
    parser.add_argument("--align-tolerance", type=str, default="2min", help="Max allowed time delta when aligning images to irradiance.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic images + irradiance (smoke test) instead of parquet.",
    )
    parser.add_argument("--synthetic-minutes", type=int, default=6 * 60, help="With --synthetic: length in minutes.")
    parser.add_argument("--synthetic-freq", type=str, default="1min", help="With --synthetic: sampling frequency.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        print("[INFO] --synthetic: using generated images + irradiance.")
        idx = pd.date_range(
            start="2024-06-15 08:00:00",
            periods=args.synthetic_minutes,
            freq=args.synthetic_freq,
            tz=TIMEZONE,
        )
        images = generate_synthetic_sky_images(idx, SyntheticSkyConfig())
        irr = generate_synthetic_irradiance(idx)
        aligned_idx = idx
        aligned_imgs = [images[t] for t in aligned_idx]
        aligned_irr = irr
    elif args.images_dir is not None:
        images_dir = Path(args.images_dir)
        if not images_dir.exists():
            raise FileNotFoundError(f"--images-dir not found: {images_dir}")
        if args.data is None:
            raise ValueError("With --images-dir, you must provide --data (BMS CSV) for evaluation.")
        images = load_images_from_dir(images_dir)
        irr = load_real_data(args.data)
        aligned_idx, aligned_imgs, aligned_irr = align_images_to_irradiance(images, irr, tolerance=args.align_tolerance)
    else:
        pq_path = Path(args.parquet) if args.parquet else default_parquet_path()
        if pq_path is None or not pq_path.is_file():
            print(
                "[ERROR] No data source: provide --parquet, --images-dir+--data, or --synthetic.\n"
                "        Default parquet not found (tried 2018 tar + legacy).",
                file=sys.stderr,
            )
            sys.exit(1)

        tar_path: Path | None = None
        if args.tar:
            tar_path = Path(args.tar)
            if not tar_path.is_file():
                print(f"[ERROR] --tar not found: {tar_path}", file=sys.stderr)
                sys.exit(1)
        elif pq_path.name == "nrel_merged_2018_tar.parquet":
            auto_tar = default_tar_path()
            if auto_tar is not None:
                tar_path = auto_tar
                print(f"[INFO] Auto-selected --tar: {tar_path}")

        use_fs = tar_path is None
        if use_fs and args.remap_prefix:
            for a, b in args.remap_prefix:
                print(f"[INFO] Path remap: {a!r} -> {b!r}")
        if use_fs and args.image_root:
            print(f"[INFO] Image root (relative paths): {args.image_root!r}")
        if tar_path is not None:
            print(f"[INFO] Loading images from tar: {tar_path}")

        aligned_idx, aligned_imgs, aligned_irr = load_parquet_rows_for_b7(
            pq_path,
            image_column=args.image_column,
            max_rows=args.max_rows,
            path_remaps=args.remap_prefix if use_fs else None,
            image_root=args.image_root if use_fs else None,
            tar_path=tar_path,
        )

    print("[INFO] Computing solar positions...")
    solpos = get_solarposition(aligned_idx, LATITUDE, LONGITUDE, ALTITUDE)

    print("[INFO] Computing B1 astronomical angles...")
    b1_angle = compute_b1_astronomical_angles(solpos)

    print("[INFO] Computing cloud fraction from images (R/B)...")
    cloud_fracs = np.array(
        [cloud_fraction_red_blue(img, rb_pixel_threshold=args.rb_pixel_threshold) for img in aligned_imgs],
        dtype=float,
    )

    horiz = cloud_fracs > args.cloud_fraction_threshold
    b7_angle = np.where(horiz, 0.0, b1_angle)

    print("[INFO] Computing POA for B1 and B7 (Perez)...")
    ghi = aligned_irr["ghi"].values
    dni = aligned_irr["dni"].values
    dhi = aligned_irr["dhi"].values
    b1_poa = compute_poa_for_angles(aligned_idx, solpos, ghi, dni, dhi, b1_angle)
    b7_poa = compute_poa_for_angles(aligned_idx, solpos, ghi, dni, dhi, b7_angle)

    df = pd.DataFrame(
        {
            "ghi": ghi,
            "dni": dni,
            "dhi": dhi,
            "cloud_fraction": cloud_fracs,
            "b1_angle": b1_angle,
            "b7_angle": b7_angle,
            "b1_poa": b1_poa,
            "b7_poa": b7_poa,
            "rb_pixel_threshold": args.rb_pixel_threshold,
            "cloud_fraction_threshold": args.cloud_fraction_threshold,
        },
        index=aligned_idx,
    )

    metrics = metrics_summary(df)
    print("\n" + "=" * 60)
    print("  B7 BASELINE RESULTS")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:35s} : {v}")
    print("=" * 60)

    csv_path = output_dir / "b7_timeseries.csv"
    df.to_csv(csv_path)
    print(f"[INFO] Saved time series to {csv_path}")

    json_path = output_dir / "b7_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] Saved metrics to {json_path}")

    plot_path = output_dir / "b7_vs_b1_comparison.png"
    plot(df, plot_path)

    print("\n[DONE] B7 red/blue cloud-fraction baseline complete.")


if __name__ == "__main__":
    main()

