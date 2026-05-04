import os
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
from pvlib.location import Location
from pvlib import solarposition
from pvlib.irradiance import get_total_irradiance, get_extra_radiation

# ---- PATHS ----
WORK_DIR = Path(os.environ.get("WORK", "/work/11156/vigmanjrekar/ls6"))
IMAGE_DIR = WORK_DIR / "data" / "raw" / "NREL3"
WEATHER_DIR = WORK_DIR / "data" / "weather"
OUTPUT_DIR = WORK_DIR / "data" / "merge_parquets"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "nrel_merged_2018_2021.parquet"

# ---- LOCATION (NREL SRRL, Golden CO) ----
loc = Location(
    latitude=39.74,
    longitude=-105.18,
    tz="MST",
    altitude=1828.8,
)

# ---- Tracker config (matches repo baselines) ----
AXIS_TILT = 0
AXIS_AZIMUTH = 180
MAX_ANGLE = 90


def rotation_angle_to_surface(rotation_angle: float):
    """
    Convert tracker rotation angle to (surface_tilt, surface_azimuth).
    Convention matches `baselines/b4_sensor_only_perez.py`.
    """
    surface_tilt = abs(rotation_angle)
    if rotation_angle < 0:
        surface_azimuth = 90.0
    elif rotation_angle > 0:
        surface_azimuth = 270.0
    else:
        surface_azimuth = 180.0
    return surface_tilt, surface_azimuth


def compute_optimal_angle_perez_sweep(
    times: pd.DatetimeIndex,
    ghi: np.ndarray,
    dni: np.ndarray,
    dhi: np.ndarray,
    solpos: pd.DataFrame,
    candidate_angles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute optimal single-axis tracker rotation angle by sweeping candidate angles
    and selecting the one that maximizes POA global irradiance (Perez model).

    Memory-efficient: does not store an (angles x times) matrix; maintains running max.
    Returns:
      optimal_angle_deg: (n_times,) float32
      max_poa:           (n_times,) float32
    """
    zenith = solpos["apparent_zenith"].to_numpy(dtype=float)
    azimuth = solpos["azimuth"].to_numpy(dtype=float)
    dni_extra = get_extra_radiation(times)

    best_poa = np.full(len(times), -np.inf, dtype=float)
    best_angle = np.zeros(len(times), dtype=float)

    for angle in candidate_angles:
        surface_tilt, surface_azimuth = rotation_angle_to_surface(float(angle))
        poa = get_total_irradiance(
            surface_tilt=surface_tilt,
            surface_azimuth=surface_azimuth,
            solar_zenith=zenith,
            solar_azimuth=azimuth,
            dni=dni,
            ghi=ghi,
            dhi=dhi,
            dni_extra=dni_extra,
            model="perez",
        )["poa_global"].to_numpy(dtype=float)

        # Replace NaNs (night, invalid geometry) with 0
        poa = np.nan_to_num(poa, nan=0.0, posinf=0.0, neginf=0.0)

        better = poa > best_poa
        best_poa[better] = poa[better]
        best_angle[better] = float(angle)

    # Nighttime: if GHI is tiny, set outputs to 0 / 0
    night = ghi < 10.0
    best_angle[night] = 0.0
    best_poa[night] = 0.0

    return best_angle.astype("float32"), best_poa.astype("float32")


# -------------------------------------
# Collect image tabular data + image paths
# -------------------------------------
def collect_image_tabular():
    rows = []

    required_suffixes = {
        "projection_ue_path": "Projection_UE.jpg",
        "projection_ne_path": "Projection_NE.jpg",
        "raw_ue_path": "Raw_UE.jpg",
        "raw_ne_path": "Raw_NE.jpg",
        "segmented_cdoc_path": "Segmented_CDOC.png",
        "segmented_brbg_path": "Segmented_BRBG.png",
    }

    for folder in sorted(IMAGE_DIR.iterdir()):
        if not folder.is_dir():
            continue

        for txt_file in folder.glob("*_Image_Data.txt"):
            timestamp = txt_file.stem.split("_")[0]

            # Resolve all required images for this timestamp
            paths = {k: (folder / f"{timestamp}_{suffix}") for k, suffix in required_suffixes.items()}
            if any(not p.exists() for p in paths.values()):
                continue

            try:
                dt = datetime.strptime(timestamp, "%Y%m%d%H%M%S")
                values = np.loadtxt(txt_file, delimiter=",")
                rows.append([dt] + [str(paths[k]) for k in required_suffixes.keys()] + list(values))
            except Exception:
                continue

    columns = [
        "Datetime",
        "projection_ue_path",
        "projection_ne_path",
        "raw_ue_path",
        "raw_ne_path",
        "segmented_cdoc_path",
        "segmented_brbg_path",
        "ASI_File_Extension",
        "ASI_BRBG_Total_Cloud_Cover",
        "ASI_CDOC_Total_Cloud_Cover",
        "ASI_CDOC_Thick_Cloud_Cover",
        "ASI_CDOC_Thin_Cloud_Cover",
        "ASI_Sun_Flag",
        "ASI_HCF_value",
        "ASI_Blue_Red_min",
        "ASI_Blue_Red_mid",
        "ASI_Blue_Red_max",
    ]

    return pd.DataFrame(rows, columns=columns).sort_values("Datetime").reset_index(drop=True)


# -------------------------------------
# Load weather data
# -------------------------------------
def load_weather():
    dfs = []

    for f in sorted(WEATHER_DIR.glob("*.csv")):
        print("Processing weather:", f.name)
        df = pd.read_csv(f)

        # Build datetime from filename (YYYYMMDD) + MST minute-of-day column
        base_date = pd.to_datetime(f.stem, format="%Y%m%d")
        df["Datetime"] = base_date + pd.to_timedelta(df["MST"], unit="m")

        df = df.rename(
            columns={
                "Global CMP22 (vent/cor) [W/m^2]": "GHI",
                "Direct NIP [W/m^2]": "DNI",
                "Diffuse CM22-1 (vent/cor) [W/m^2]": "DHI",
            }
        )

        df = df[["Datetime", "GHI", "DNI", "DHI"]].copy()
        df[["GHI", "DNI", "DHI"]] = df[["GHI", "DNI", "DHI"]].clip(lower=0)

        dfs.append(
            df.astype(
                {
                    "GHI": "float32",
                    "DNI": "float32",
                    "DHI": "float32",
                }
            )
        )

    return pd.concat(dfs, ignore_index=True)


# -------------------------------------
# Add all derived columns + Optimal Angle (B4 Perez sweep)
# -------------------------------------
def add_derived_columns(df: pd.DataFrame, angle_step: int = 1):
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    times = pd.DatetimeIndex(df["Datetime"]).tz_localize("MST")

    # --- Temporal features ---
    df["Day_of_Year"] = times.dayofyear.astype("int16")
    df["Minute_of_Day"] = (times.hour * 60 + times.minute).astype("int16")

    # --- Clear-sky irradiance (Ineichen model) ---
    cs = loc.get_clearsky(times)
    df["Clearsky_GHI"] = cs["ghi"].clip(lower=0).values.astype("float32")
    df["Clearsky_DNI"] = cs["dni"].clip(lower=0).values.astype("float32")
    df["Clearsky_DHI"] = cs["dhi"].clip(lower=0).values.astype("float32")

    # --- Clear-Sky Index (CSI) ---
    with np.errstate(invalid="ignore", divide="ignore"):
        csi = np.where(
            df["Clearsky_GHI"].values > 1.0,
            df["GHI"].values / df["Clearsky_GHI"].values,
            np.nan,
        )
    df["CSI"] = np.clip(csi, 0, 1.5).astype("float32")

    # --- Diffuse Fraction (DHI / GHI) ---
    with np.errstate(invalid="ignore", divide="ignore"):
        diff_frac = np.where(
            df["GHI"].values > 1.0,
            df["DHI"].values / df["GHI"].values,
            np.nan,
        )
    df["Diffuse_Fraction"] = np.clip(diff_frac, 0, 1).astype("float32")

    # --- Sky Condition label (for stratified evaluation) ---
    conditions = [
        df["CSI"] > 0.7,
        (df["CSI"] > 0.4) & (df["CSI"] <= 0.7),
        df["CSI"] <= 0.4,
    ]
    choices = ["clear", "partly_cloudy", "overcast"]
    df["Sky_Condition"] = np.select(conditions, choices, default="unknown")

    # --- Solar position (auxiliary model inputs) ---
    solpos = solarposition.get_solarposition(times, loc.latitude, loc.longitude, loc.altitude)
    df["Solar_Zenith"] = solpos["apparent_zenith"].values.astype("float32")
    df["Solar_Azimuth"] = solpos["azimuth"].values.astype("float32")
    df["Solar_Elevation"] = solpos["apparent_elevation"].values.astype("float32")

    # --- Optimal Angle via Perez sweep (B4 label + baseline) ---
    angles = np.arange(-MAX_ANGLE, MAX_ANGLE + angle_step, angle_step, dtype=float)
    opt_angle, max_poa = compute_optimal_angle_perez_sweep(
        times=times,
        ghi=df["GHI"].to_numpy(dtype=float),
        dni=df["DNI"].to_numpy(dtype=float),
        dhi=df["DHI"].to_numpy(dtype=float),
        solpos=solpos,
        candidate_angles=angles,
    )
    df["Optimal_Angle"] = opt_angle
    df["Max_POA"] = max_poa

    return df


# -------------------------------------
# Merge & build
# -------------------------------------
def build_parquet(angle_step: int = 1):
    print("Collecting image tabular data + image paths...")
    df_image = collect_image_tabular()
    print(f"  Image rows collected: {len(df_image)}")

    print("Loading weather data...")
    df_weather = load_weather()
    print(f"  Weather rows loaded: {len(df_weather)}")

    print("Merging on Datetime (inner join)...")
    df = pd.merge(df_image, df_weather, on="Datetime", how="inner")
    print(f"  Rows after merge: {len(df)}")

    print("Adding derived columns (clearsky, CSI, diffuse fraction, solar position, Optimal_Angle)...")
    df = add_derived_columns(df, angle_step=angle_step)

    # ---- Final column order ----
    col_order = [
        # Identity
        "Datetime",
        "projection_ue_path",
        "projection_ne_path",
        "raw_ue_path",
        "raw_ne_path",
        "segmented_cdoc_path",
        "segmented_brbg_path",

        # Ground-truth label (Perez sweep)
        "Optimal_Angle",
        "Max_POA",

        # Measured irradiance
        "GHI",
        "DNI",
        "DHI",

        # Clear-sky irradiance
        "Clearsky_GHI",
        "Clearsky_DNI",
        "Clearsky_DHI",

        # Derived sky state
        "CSI",
        "Diffuse_Fraction",
        "Sky_Condition",

        # Solar geometry (auxiliary model inputs)
        "Solar_Zenith",
        "Solar_Azimuth",
        "Solar_Elevation",

        # Temporal features (auxiliary model inputs)
        "Day_of_Year",
        "Minute_of_Day",

        # ASI image-derived features
        "ASI_Sun_Flag",
        "ASI_HCF_value",
        "ASI_BRBG_Total_Cloud_Cover",
        "ASI_CDOC_Total_Cloud_Cover",
        "ASI_CDOC_Thick_Cloud_Cover",
        "ASI_CDOC_Thin_Cloud_Cover",
        "ASI_Blue_Red_min",
        "ASI_Blue_Red_mid",
        "ASI_Blue_Red_max",
        "ASI_File_Extension",
    ]
    df = df[col_order]

    print(f"Saving parquet to {OUTPUT_FILE}...")
    df.to_parquet(OUTPUT_FILE, engine="pyarrow", index=False)

    print("\n✓ Done. Final parquet summary:")
    print(f"  Rows    : {len(df):,}")
    print(f"  Columns : {len(df.columns)}")
    print(f"  Date range: {df['Datetime'].min()} → {df['Datetime'].max()}")
    print(f"  Missing Optimal_Angle: {df['Optimal_Angle'].isna().sum():,} (should be 0 except possible all-night rows)")
    print(f"  Sky condition counts:\n{df['Sky_Condition'].value_counts().to_string()}")


if __name__ == "__main__":
    # You can bump angle_step to 2 or 5 if you need speed over granularity.
    build_parquet(angle_step=1)

