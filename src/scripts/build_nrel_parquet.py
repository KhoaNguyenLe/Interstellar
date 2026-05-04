"""
build_nrel_parquet_tar.py

Builds a LOCAL testing parquet for 2018 NREL data where image references
point into nrel_images_2018.tar instead of the TACC filesystem.

This is a drop-in companion to build_nrel_parquet.py (the TACC version).
Schema is IDENTICAL — only the image path columns differ:
  - On TACC : full absolute filesystem paths
  - Here    : tar arcnames  (e.g. "20180101/20180101073000_Projection_UE.jpg")
              resolved at read time by TarImageStore (see tar_image_store.py)

Prerequisites:
  1. nrel_images_2018.tar downloaded locally (from TACC)
  2. nrel_images_2018_index.csv downloaded locally (from TACC)
  3. Weather CSVs for 2018 available locally at LOCAL_WEATHER_DIR
  4. Image Data txt files available locally OR use --txt-from-tar (see below)

Usage:
    python build_nrel_parquet_tar.py

Output:
    <LOCAL_OUTPUT_DIR>/nrel_merged_2018_tar.parquet
"""

import os
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from pvlib.location import Location
from pvlib import solarposition
from pvlib.irradiance import get_total_irradiance, get_extra_radiation
from pvlib.tracking import singleaxis

# ─── Local paths -- edit these to match your machine ──────────────────────────
# Default: this repo's `data/` folder. Override with env LOCAL_NREL.
_REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_BASE = Path(os.environ.get("LOCAL_NREL", str(_REPO_ROOT / "data")))
LOCAL_TAR       = LOCAL_BASE / "images" / "nrel_images_2018.tar"
LOCAL_TAR_INDEX = LOCAL_BASE / "images" / "nrel_images_2018_index.csv"
LOCAL_WEATHER   = LOCAL_BASE / "meteorological"   # put 2018 weather CSVs here
LOCAL_TXT_DIR   = LOCAL_BASE / "NREL3"            # optional: local copy of txt files
                                                   # if absent, ASI columns are NaN
LOCAL_OUTPUT    = LOCAL_BASE / "preprocessed"
LOCAL_OUTPUT.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE     = LOCAL_OUTPUT / "nrel_merged_2018_tar.parquet"

# ─── Site configuration (NREL SRRL, Golden CO) ────────────────────────────────
# Canonical values in src/config.py; duplicated here for standalone execution.
LATITUDE   = 39.742
LONGITUDE  = -105.18
ALTITUDE   = 1829.0
TIMEZONE   = "MST"

loc = Location(latitude=LATITUDE, longitude=LONGITUDE, tz=TIMEZONE, altitude=ALTITUDE)

# ─── Tracker configuration ────────────────────────────────────────────────────
AXIS_TILT    = 0
AXIS_AZIMUTH = 180
MAX_ANGLE    = 90

YEAR = "2018"

IMAGE_SUFFIXES = {
    "projection_ue_path":  "Projection_UE.jpg",
    "projection_ne_path":  "Projection_NE.jpg",
    "raw_ue_path":         "Raw_UE.jpg",
    "raw_ne_path":         "Raw_NE.jpg",
    "segmented_cdoc_path": "Segmented_CDOC.png",
    "segmented_brbg_path": "Segmented_BRBG.png",
}


def _ensure_tz(times: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    if times.tz is None:
        return times.tz_localize(tz)
    return times.tz_convert(tz)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Image tabular data — paths from tar index
# ─────────────────────────────────────────────────────────────────────────────
def collect_image_tabular_from_tar() -> pd.DataFrame:
    """
    Reads the tar index CSV to know which timestamps exist.
    Image path columns store tar arcnames (e.g. "20180101/20180101073000_Projection_UE.jpg").
    ASI numerical values come from local txt files if available; otherwise NaN.
    Only rows with ALL 6 image types present in the tar are kept.
    """
    if not LOCAL_TAR_INDEX.exists():
        raise FileNotFoundError(
            f"Tar index not found: {LOCAL_TAR_INDEX}\n"
            f"Download nrel_images_2018_index.csv from TACC first."
        )

    index_df = pd.read_csv(LOCAL_TAR_INDEX)

    # Pivot: one row per (date, timestamp), one column per suffix
    pivot = index_df.pivot_table(
        index=["date", "timestamp"],
        columns="suffix",
        values="arcname",
        aggfunc="first",
    ).reset_index()

    # Check all required suffixes are present
    required = list(IMAGE_SUFFIXES.values())
    missing_cols = [s for s in required if s not in pivot.columns]
    if missing_cols:
        print(f"[WARN] These suffixes not found in index: {missing_cols}")

    # Keep only rows that have all 6 image types
    pivot = pivot.dropna(subset=[s for s in required if s in pivot.columns])

    rows = []
    for _, row in pivot.iterrows():
        ts_str = str(row["timestamp"])
        try:
            dt = datetime.strptime(ts_str, "%Y%m%d%H%M%S")
        except ValueError:
            continue

        # Build arcname entries for each image type
        path_entries = {
            col_name: row[suffix] if suffix in pivot.columns else None
            for col_name, suffix in IMAGE_SUFFIXES.items()
        }

        # Try to load ASI txt values from local copy
        asi_values = [np.nan] * 10
        if LOCAL_TXT_DIR.exists():
            date_str = str(row["date"])
            txt_path = LOCAL_TXT_DIR / date_str / f"{ts_str}_Image_Data.txt"
            if txt_path.exists():
                try:
                    asi_values = list(np.loadtxt(txt_path, delimiter=","))
                except Exception:
                    pass

        rows.append({
            "Datetime": dt,
            **path_entries,
            "ASI_File_Extension":        asi_values[0],
            "ASI_BRBG_Total_Cloud_Cover": asi_values[1],
            "ASI_CDOC_Total_Cloud_Cover": asi_values[2],
            "ASI_CDOC_Thick_Cloud_Cover": asi_values[3],
            "ASI_CDOC_Thin_Cloud_Cover":  asi_values[4],
            "ASI_Sun_Flag":               asi_values[5],
            "ASI_HCF_value":              asi_values[6],
            "ASI_Blue_Red_min":           asi_values[7],
            "ASI_Blue_Red_mid":           asi_values[8],
            "ASI_Blue_Red_max":           asi_values[9],
        })

    df = pd.DataFrame(rows)
    return df.sort_values("Datetime").reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Weather data (identical to TACC version)
# ─────────────────────────────────────────────────────────────────────────────
def load_weather() -> pd.DataFrame:
    if not LOCAL_WEATHER.exists():
        raise FileNotFoundError(
            f"Local weather dir not found: {LOCAL_WEATHER}\n"
            f"Download 2018 weather CSVs from TACC first."
        )

    dfs = []
    for f in sorted(LOCAL_WEATHER.glob("*.csv")):
        print(f"  Loading weather: {f.name}")
        df = pd.read_csv(f)
        base_date = pd.to_datetime(f.stem, format="%Y%m%d")
        df["Datetime"] = base_date + pd.to_timedelta(df["MST"], unit="m")
        df = df.rename(columns={
            "Global CMP22 (vent/cor) [W/m^2]":  "GHI",
            "Direct NIP [W/m^2]":                "DNI",
            "Diffuse CM22-1 (vent/cor) [W/m^2]": "DHI",
        })
        df = df[["Datetime", "GHI", "DNI", "DHI"]].copy()
        df[["GHI", "DNI", "DHI"]] = df[["GHI", "DNI", "DHI"]].clip(lower=0)
        dfs.append(df.astype({"GHI": "float32", "DNI": "float32", "DHI": "float32"}))

    return pd.concat(dfs, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Perez optimal angle + B1/B2  (identical logic to TACC version)
# ─────────────────────────────────────────────────────────────────────────────
def _rotation_to_surface_arrays(theta: np.ndarray):
    theta = np.asarray(theta, dtype=float)
    tilt  = np.abs(theta)
    az    = np.where(theta < 0, 90.0, np.where(theta > 0, 270.0, 180.0))
    return tilt, az


def _rotation_to_surface_scalar(angle: float):
    tilt = abs(angle)
    az   = 90.0 if angle < 0 else (270.0 if angle > 0 else 180.0)
    return tilt, az


def compute_optimal_angles_and_baselines(weather_indexed: pd.DataFrame, angle_step: int = 1) -> pd.DataFrame:
    times     = weather_indexed.index
    ghi       = weather_indexed["GHI"].to_numpy(dtype=float)
    dni       = weather_indexed["DNI"].to_numpy(dtype=float)
    dhi       = weather_indexed["DHI"].to_numpy(dtype=float)

    solpos    = solarposition.get_solarposition(times, LATITUDE, LONGITUDE, ALTITUDE)
    zenith    = solpos["apparent_zenith"].to_numpy(dtype=float)
    azimuth   = solpos["azimuth"].to_numpy(dtype=float)
    dni_extra = get_extra_radiation(times)

    candidate_angles = np.arange(-MAX_ANGLE, MAX_ANGLE + angle_step, angle_step, dtype=float)
    print(f"  Sweeping {len(candidate_angles)} angles × {len(times):,} timesteps...")

    best_poa   = np.full(len(times), -np.inf, dtype=float)
    best_angle = np.zeros(len(times), dtype=float)

    for i, angle in enumerate(candidate_angles):
        tilt, saz = _rotation_to_surface_scalar(float(angle))
        poa = get_total_irradiance(
            surface_tilt=tilt, surface_azimuth=saz,
            solar_zenith=zenith, solar_azimuth=azimuth,
            dni=dni, ghi=ghi, dhi=dhi, dni_extra=dni_extra,
            model="perez",
        )["poa_global"].to_numpy(dtype=float)
        poa = np.nan_to_num(poa, nan=0.0, posinf=0.0, neginf=0.0)
        better = poa > best_poa
        best_poa[better]   = poa[better]
        best_angle[better] = float(angle)
        if (i + 1) % 30 == 0 or i == len(candidate_angles) - 1:
            print(f"    ... {i + 1}/{len(candidate_angles)} angles done")

    # B2 horizontal
    poa_horizontal = get_total_irradiance(
        surface_tilt=0.0, surface_azimuth=180.0,
        solar_zenith=zenith, solar_azimuth=azimuth,
        dni=dni, ghi=ghi, dhi=dhi, dni_extra=dni_extra,
        model="perez",
    )["poa_global"].to_numpy(dtype=float)
    poa_horizontal = np.nan_to_num(poa_horizontal, nan=0.0, posinf=0.0, neginf=0.0)

    # B1 astronomical
    tracker = singleaxis(
        apparent_zenith=zenith, solar_azimuth=azimuth,
        axis_tilt=AXIS_TILT, axis_azimuth=AXIS_AZIMUTH,
        max_angle=MAX_ANGLE, backtrack=False,
    )
    theta = tracker["tracker_theta"]
    astro_angle = (
        theta.fillna(0).to_numpy(dtype=float) if hasattr(theta, "fillna")
        else np.nan_to_num(np.asarray(theta, dtype=float), nan=0.0)
    )
    astro_tilt, astro_saz = _rotation_to_surface_arrays(astro_angle)
    astro_poa = get_total_irradiance(
        surface_tilt=astro_tilt, surface_azimuth=astro_saz,
        solar_zenith=zenith, solar_azimuth=azimuth,
        dni=dni, ghi=ghi, dhi=dhi, dni_extra=dni_extra,
        model="perez",
    )["poa_global"].to_numpy(dtype=float)
    astro_poa = np.nan_to_num(astro_poa, nan=0.0, posinf=0.0, neginf=0.0)

    # Zero nighttime
    night = ghi < 10.0
    for arr in [best_angle, best_poa, astro_angle, astro_poa, poa_horizontal]:
        arr[night] = 0.0

    return pd.DataFrame({
        "Optimal_Angle":  best_angle.astype("float32"),
        "Optimal_POA":    best_poa.astype("float32"),
        "B1_Astro_Angle": astro_angle.astype("float32"),
        "B1_Astro_POA":   astro_poa.astype("float32"),
        "POA_Horizontal": poa_horizontal.astype("float32"),
    }, index=times)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Derived columns  (identical to TACC version)
# ─────────────────────────────────────────────────────────────────────────────
def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    times = _ensure_tz(pd.DatetimeIndex(df["Datetime"]), TIMEZONE)

    df["Day_of_Year"]   = times.dayofyear.astype("int16")
    df["Minute_of_Day"] = (times.hour * 60 + times.minute).astype("int16")

    cs = loc.get_clearsky(times)
    df["Clearsky_GHI"] = cs["ghi"].clip(lower=0).to_numpy(dtype="float32")
    df["Clearsky_DNI"] = cs["dni"].clip(lower=0).to_numpy(dtype="float32")
    df["Clearsky_DHI"] = cs["dhi"].clip(lower=0).to_numpy(dtype="float32")

    with np.errstate(invalid="ignore", divide="ignore"):
        csi = np.where(
            df["Clearsky_GHI"].to_numpy(dtype=float) > 1.0,
            df["GHI"].to_numpy(dtype=float) / df["Clearsky_GHI"].to_numpy(dtype=float),
            np.nan,
        )
    df["CSI"] = np.clip(csi, 0, 1.5).astype("float32")

    with np.errstate(invalid="ignore", divide="ignore"):
        diff_frac = np.where(
            df["GHI"].to_numpy(dtype=float) > 1.0,
            df["DHI"].to_numpy(dtype=float) / df["GHI"].to_numpy(dtype=float),
            np.nan,
        )
    df["Diffuse_Fraction"] = np.clip(diff_frac, 0, 1).astype("float32")

    conditions = [df["CSI"] > 0.7, (df["CSI"] > 0.4) & (df["CSI"] <= 0.7), df["CSI"] <= 0.4]
    df["Sky_Condition"] = np.select(conditions, ["clear", "partly_cloudy", "overcast"], default="unknown")

    solpos = solarposition.get_solarposition(times, LATITUDE, LONGITUDE, ALTITUDE)
    df["Solar_Zenith"]    = solpos["apparent_zenith"].to_numpy(dtype="float32")
    df["Solar_Azimuth"]   = solpos["azimuth"].to_numpy(dtype="float32")
    df["Solar_Elevation"] = solpos["apparent_elevation"].to_numpy(dtype="float32")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. Build
# ─────────────────────────────────────────────────────────────────────────────
def build_parquet(angle_step: int = 1):

    print("\n[1/5] Building image table from tar index...")
    df_image = collect_image_tabular_from_tar()
    print(f"      Rows: {len(df_image):,}")

    print("\n[2/5] Loading local weather data...")
    df_weather = load_weather()
    print(f"      Weather rows: {len(df_weather):,}")

    print("\n[3/5] Merging on Datetime (inner join)...")
    df = pd.merge(df_image, df_weather, on="Datetime", how="inner")
    print(f"      Rows after merge: {len(df):,}")

    print("\n[4/5] Computing B4 optimal angles + B1/B2 POA...")
    times_aware     = _ensure_tz(pd.DatetimeIndex(pd.to_datetime(df["Datetime"])), TIMEZONE)
    weather_indexed = df[["GHI", "DNI", "DHI"]].copy()
    weather_indexed.index = times_aware
    angle_df = compute_optimal_angles_and_baselines(weather_indexed, angle_step=angle_step)
    df = pd.concat([df.reset_index(drop=True), angle_df.reset_index(drop=True)], axis=1)

    print("\n[5/5] Adding derived columns...")
    df = add_derived_columns(df)

    col_order = [
        "Datetime",
        "projection_ue_path", "projection_ne_path",
        "raw_ue_path",        "raw_ne_path",
        "segmented_cdoc_path","segmented_brbg_path",
        "Optimal_Angle",      "Optimal_POA",
        "B1_Astro_Angle",     "B1_Astro_POA",
        "POA_Horizontal",
        "GHI", "DNI", "DHI",
        "Clearsky_GHI", "Clearsky_DNI", "Clearsky_DHI",
        "CSI", "Diffuse_Fraction", "Sky_Condition",
        "Solar_Zenith", "Solar_Azimuth", "Solar_Elevation",
        "Day_of_Year",  "Minute_of_Day",
        "ASI_Sun_Flag", "ASI_HCF_value",
        "ASI_BRBG_Total_Cloud_Cover", "ASI_CDOC_Total_Cloud_Cover",
        "ASI_CDOC_Thick_Cloud_Cover", "ASI_CDOC_Thin_Cloud_Cover",
        "ASI_Blue_Red_min", "ASI_Blue_Red_mid", "ASI_Blue_Red_max",
        "ASI_File_Extension",
    ]
    df = df[col_order]

    print(f"\nSaving → {OUTPUT_FILE}")
    df.to_parquet(OUTPUT_FILE, engine="pyarrow", index=False)

    day = df[df["GHI"] > 10]
    b4_gain = (day["Optimal_POA"].sum() - day["B1_Astro_POA"].sum()) / day["B1_Astro_POA"].sum() * 100
    print("\n" + "=" * 60)
    print("  PARQUET BUILD COMPLETE  (tar-indexed version)")
    print("=" * 60)
    print(f"  Rows       : {len(df):,}")
    print(f"  Columns    : {len(df.columns)}")
    print(f"  Date range : {df['Datetime'].min()} → {df['Datetime'].max()}")
    print(f"  Output     : {OUTPUT_FILE}")
    print(f"\n  Sky condition breakdown:")
    print(df["Sky_Condition"].value_counts().to_string())
    print(f"\n  Optimal angle stats (daytime):")
    print(f"    mean  : {day['Optimal_Angle'].mean():.2f}°")
    print(f"    std   : {day['Optimal_Angle'].std():.2f}°")
    print(f"    range : {day['Optimal_Angle'].min():.1f}° → {day['Optimal_Angle'].max():.1f}°")
    print(f"\n  B4 gain over B1: {b4_gain:.3f}%")
    print("=" * 60)


if __name__ == "__main__":
    build_parquet(angle_step=1)