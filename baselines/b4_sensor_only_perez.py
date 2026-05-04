"""
This script computes the optimal single-axis tracker rotation angle at each
timestep using co-located irradiance sensor data (GHI, DNI, DHI) and the Perez
transposition model. This serves as:

  1. The ground-truth label generator for supervised ML models (Section 3.2)
  2. The B4 "sensor-only Perez" baseline (Section 4)

The key idea: for every timestep, sweep candidate rotation angles from -90° to
+90° in 1° increments, compute POA irradiance at each via Perez, and pick the
angle that maximizes POA. This is vectorized across all timesteps for speed.

Also computes B1 (astronomical tracking) for comparison.

Usage:
    # With synthetic data (for testing the pipeline):
    python b4_sensor_only_perez.py

    # With real NREL BMS CSV data:
    python b4_sensor_only_perez.py --data path/to/bms_data.csv

Output:
    - results/b4_optimal_angles.csv       : Optimal angle per timestep
    - results/b4_vs_b1_comparison.png     : Visual comparison plot
    - results/b4_metrics.json             : Evaluation metrics
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
from pvlib.irradiance import get_total_irradiance, get_extra_radiation
from pvlib.solarposition import get_solarposition
from pvlib.tracking import singleaxis

# ─── Site Configuration (NREL SRRL, Golden, CO) ─────────────────────────────
# Canonical values in src/config.py; duplicated here for standalone execution.
LATITUDE = 39.742
LONGITUDE = -105.18
ALTITUDE = 1829  # meters
TIMEZONE = "MST"

# ─── Tracker Configuration ──────────────────────────────────────────────────
AXIS_TILT = 0       # Horizontal axis
AXIS_AZIMUTH = 180   # N-S axis (pvlib convention: 180 = south-facing axis)
MAX_ANGLE = 90       # Maximum rotation in either direction
ANGLE_STEP = 1       # Sweep resolution in degrees

# ─── Candidate angles to sweep ──────────────────────────────────────────────
CANDIDATE_ANGLES = np.arange(-MAX_ANGLE, MAX_ANGLE + ANGLE_STEP, ANGLE_STEP)


# =============================================================================
# Data Loading
# =============================================================================

def load_real_data(csv_path: str) -> pd.DataFrame:
    """
    Load real NREL SRRL BMS data from a CSV file.

    Expected columns (case-insensitive, will be normalized):
        - timestamp or date/time : datetime index
        - ghi                    : Global Horizontal Irradiance (W/m²)
        - dni                    : Direct Normal Irradiance (W/m²)
        - dhi                    : Diffuse Horizontal Irradiance (W/m²)

    Adjust column name mapping below to match your actual BMS export format.
    """
    df = pd.read_csv(csv_path)

    # Normalize column names to lowercase
    df.columns = [c.strip().lower() for c in df.columns]

    # ── Map columns ──────────────────────────────────────────────────────
    # NREL MIDC exports vary in naming. Adjust this mapping as needed.
    col_map = {}
    for col in df.columns:
        if "timestamp" in col or "date" in col or "time" in col:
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

    # Parse timestamps and localize to site timezone
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize(TIMEZONE)
    df = df.set_index("timestamp")

    # Keep only irradiance columns, drop NaNs, clip negatives
    df = df[["ghi", "dni", "dhi"]].dropna()
    df = df.clip(lower=0)

    print(f"[INFO] Loaded {len(df)} records from {csv_path}")
    print(f"       Date range: {df.index[0]} to {df.index[-1]}")
    return df


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_parquet_candidates() -> list[Path]:
    """Prefer local 2018 tar-indexed parquet, then legacy 4-year merge."""
    return [
        _repo_root() / "data" / "merge_parquets" / "nrel_merged_2018_tar.parquet",
        _repo_root() / "data" / "merge_parquets" / "nrel_merged_2018_2021.parquet",
    ]


def load_parquet_irradiance(parquet_path: str | Path) -> pd.DataFrame:
    """Load Datetime, GHI, DNI, DHI; index tz-aware MST."""
    path = Path(parquet_path)
    if not path.is_file():
        print(f"[ERROR] Parquet not found: {path}", file=sys.stderr)
        sys.exit(1)
    try:
        df = pd.read_parquet(path, columns=["Datetime", "GHI", "DNI", "DHI"])
    except Exception as e:
        print(f"[ERROR] Failed to read parquet {path}: {e}", file=sys.stderr)
        sys.exit(1)
    df = df.rename(columns={"GHI": "ghi", "DNI": "dni", "DHI": "dhi"})
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    if getattr(df["Datetime"].dt, "tz", None) is None:
        df["Datetime"] = df["Datetime"].dt.tz_localize(TIMEZONE)
    else:
        df["Datetime"] = df["Datetime"].dt.tz_convert(TIMEZONE)
    df = df.set_index("Datetime").sort_index()
    df = df[["ghi", "dni", "dhi"]].dropna()
    df = df.clip(lower=0)
    print(f"[INFO] Loaded {len(df)} irradiance records from parquet {path}")
    print(f"       Date range: {df.index[0]} to {df.index[-1]}")
    return df


def generate_synthetic_data(
    start: str = "2024-06-15",
    days: int = 3,
    freq: str = "1min",
) -> pd.DataFrame:
    """
    Generate synthetic irradiance data for pipeline testing.

    Produces realistic-looking GHI, DNI, DHI patterns:
      - Day 1: Clear sky
      - Day 2: Partly cloudy (random fluctuations)
      - Day 3: Overcast (low DNI, high diffuse fraction)
    """
    times = pd.date_range(
        start=start, periods=days * 24 * 60, freq=freq, tz=TIMEZONE
    )

    # Get solar position for clear-sky envelope
    solpos = get_solarposition(times, LATITUDE, LONGITUDE, ALTITUDE)
    zenith = solpos["apparent_zenith"].values
    cos_z = np.clip(np.cos(np.radians(zenith)), 0, None)

    # Clear-sky envelope (simplified Ineichen-like)
    ghi_clear = 1050 * cos_z ** 1.2
    dni_clear = 950 * np.clip(cos_z ** 0.4, 0, 1)
    dhi_clear = ghi_clear - dni_clear * cos_z

    # Day boundaries
    day_of_period = (times - times[0]).days

    rng = np.random.default_rng(42)

    ghi = np.zeros_like(ghi_clear)
    dni = np.zeros_like(dni_clear)
    dhi = np.zeros_like(dhi_clear)

    for d in range(days):
        mask = day_of_period == d
        if d == 0:
            # Clear day
            ghi[mask] = ghi_clear[mask]
            dni[mask] = dni_clear[mask]
            dhi[mask] = dhi_clear[mask]
        elif d == 1:
            # Partly cloudy — random cloud transients
            cloud = rng.uniform(0.3, 1.0, size=mask.sum())
            # Smooth the cloud signal
            kernel = np.ones(10) / 10
            cloud = np.convolve(cloud, kernel, mode="same")
            ghi[mask] = ghi_clear[mask] * cloud
            dni[mask] = dni_clear[mask] * cloud ** 2  # DNI drops faster
            dhi[mask] = ghi[mask] - dni[mask] * cos_z[mask]
        else:
            # Overcast — mostly diffuse
            ghi[mask] = ghi_clear[mask] * 0.35
            dni[mask] = ghi_clear[mask] * 0.02
            dhi[mask] = ghi[mask] - dni[mask] * cos_z[mask]

    # Clip negatives & nighttime
    ghi = np.clip(ghi, 0, 1400)
    dni = np.clip(dni, 0, 1200)
    dhi = np.clip(dhi, 0, 800)

    # Zero out nighttime (zenith > 90°)
    night = zenith > 90
    ghi[night] = 0
    dni[night] = 0
    dhi[night] = 0

    df = pd.DataFrame({"ghi": ghi, "dni": dni, "dhi": dhi}, index=times)
    print(f"[INFO] Generated {len(df)} synthetic records ({days} days)")
    print(f"       Day 0: Clear | Day 1: Partly cloudy | Day 2: Overcast")
    return df


# =============================================================================
# Core Computation: Optimal Angle via Perez Sweep
# =============================================================================

def rotation_angle_to_surface(rotation_angle: float):
    """
    Convert a single-axis tracker rotation angle to surface tilt and azimuth.

    For a N-S horizontal single-axis tracker (axis_azimuth=180), pvlib uses:
      - rotation_angle < 0 → panel faces EAST  (surface_azimuth = 90°)
      - rotation_angle > 0 → panel faces WEST  (surface_azimuth = 270°)
      - rotation_angle = 0 → panel is HORIZONTAL (tilt = 0°)

    Parameters
    ----------
    rotation_angle : float
        Tracker rotation angle in degrees (pvlib convention).

    Returns
    -------
    surface_tilt : float
    surface_azimuth : float
    """
    surface_tilt = abs(rotation_angle)
    if rotation_angle < 0:
        surface_azimuth = 90.0   # East-facing
    elif rotation_angle > 0:
        surface_azimuth = 270.0  # West-facing
    else:
        surface_azimuth = 180.0  # Horizontal — azimuth doesn't matter at tilt=0
    return surface_tilt, surface_azimuth


def compute_optimal_angle_perez(
    irradiance_df: pd.DataFrame,
    solpos: pd.DataFrame,
    candidate_angles: np.ndarray = CANDIDATE_ANGLES,
) -> pd.DataFrame:
    """
    For each timestep, sweep all candidate tracker rotation angles and find
    the one that maximizes plane-of-array (POA) global irradiance using the
    Perez transposition model.

    Vectorized: each candidate angle is evaluated across ALL timesteps at once.

    Parameters
    ----------
    irradiance_df : pd.DataFrame
        Must contain columns 'ghi', 'dni', 'dhi'. Index = DatetimeIndex.
    solpos : pd.DataFrame
        Solar position with 'apparent_zenith' and 'azimuth' columns.
    candidate_angles : np.ndarray
        Array of rotation angles to evaluate (degrees).

    Returns
    -------
    pd.DataFrame with columns:
        - optimal_angle : Best rotation angle (degrees)
        - max_poa       : Maximum POA irradiance at optimal angle (W/m²)
        - astro_angle   : Astronomical tracking angle (B1 baseline)
        - astro_poa     : POA irradiance at astronomical tracking angle
        - poa_horizontal: POA irradiance at 0° (B2 baseline)
        - diffuse_frac  : DHI/GHI diffuse fraction
    """
    n_times = len(irradiance_df)
    n_angles = len(candidate_angles)

    print(f"[INFO] Computing Perez POA for {n_angles} angles × {n_times} timesteps...")

    # Get extraterrestrial DNI for Perez model
    dni_extra = get_extra_radiation(irradiance_df.index)

    # Pre-extract arrays for speed
    ghi = irradiance_df["ghi"].values
    dni = irradiance_df["dni"].values
    dhi = irradiance_df["dhi"].values
    zenith = solpos["apparent_zenith"].values
    azimuth = solpos["azimuth"].values

    # ── Vectorized sweep: compute POA for all angles ─────────────────────
    # Shape: (n_angles, n_times)
    poa_matrix = np.full((n_angles, n_times), np.nan)

    for i, angle in enumerate(candidate_angles):
        surface_tilt, surface_azimuth = rotation_angle_to_surface(angle)

        try:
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
            )
            poa_matrix[i, :] = poa["poa_global"].values
        except Exception as e:
            # Some edge cases (nighttime, extreme zenith) may cause issues
            print(f"  [WARN] Angle {angle}°: {e}")
            poa_matrix[i, :] = 0.0

        # Progress indicator
        if (i + 1) % 30 == 0 or i == n_angles - 1:
            print(f"  ... {i + 1}/{n_angles} angles computed")

    # Replace NaN with 0 (nighttime / invalid)
    poa_matrix = np.nan_to_num(poa_matrix, nan=0.0)

    # ── Find optimal angle per timestep ──────────────────────────────────
    best_idx = np.argmax(poa_matrix, axis=0)
    optimal_angles = candidate_angles[best_idx]
    max_poa = poa_matrix[best_idx, np.arange(n_times)]

    # ── B1 baseline: astronomical tracking ───────────────────────────────
    tracker = singleaxis(
        apparent_zenith=zenith,
        solar_azimuth=azimuth,
        axis_tilt=AXIS_TILT,
        axis_azimuth=AXIS_AZIMUTH,
        max_angle=MAX_ANGLE,
        backtrack=False,
    )
    # Handle both pandas Series and numpy array returns across pvlib versions
    theta = tracker["tracker_theta"]
    if hasattr(theta, "fillna"):
        astro_angle = theta.fillna(0).values
    else:
        astro_angle = np.nan_to_num(np.asarray(theta, dtype=float), nan=0.0)

    # Compute POA at astronomical tracking angle
    astro_poa = np.zeros(n_times)
    for t in range(n_times):
        tilt, az = rotation_angle_to_surface(astro_angle[t])
        try:
            poa = get_total_irradiance(
                surface_tilt=tilt,
                surface_azimuth=az,
                solar_zenith=zenith[t],
                solar_azimuth=azimuth[t],
                dni=dni[t],
                ghi=ghi[t],
                dhi=dhi[t],
                dni_extra=dni_extra.iloc[t],
                model="perez",
            )
            astro_poa[t] = poa["poa_global"]
        except:
            astro_poa[t] = 0.0

    # ── POA at horizontal (B2 = 0° angle) ────────────────────────────────
    horiz_idx = np.where(candidate_angles == 0)[0][0]
    poa_horizontal = poa_matrix[horiz_idx, :]

    # ── Diffuse fraction ─────────────────────────────────────────────────
    with np.errstate(divide="ignore", invalid="ignore"):
        diffuse_frac = np.where(ghi > 10, dhi / ghi, np.nan)

    # ── Assemble results ─────────────────────────────────────────────────
    results = pd.DataFrame(
        {
            "optimal_angle": optimal_angles,
            "max_poa": max_poa,
            "astro_angle": astro_angle,
            "astro_poa": astro_poa,
            "poa_horizontal": poa_horizontal,
            "ghi": ghi,
            "dni": dni,
            "dhi": dhi,
            "diffuse_frac": diffuse_frac,
        },
        index=irradiance_df.index,
    )

    return results


# =============================================================================
# Evaluation
# =============================================================================

def compute_metrics(results: pd.DataFrame) -> dict:
    """
    Compute evaluation metrics comparing B4 (sensor-only Perez) vs B1 (astro).

    Returns dict with:
      - angle_mae          : Mean absolute angle error
      - energy_gain_pct    : % energy gain of B4 over B1
      - cloudy_gain_pct    : % energy gain on cloudy timesteps (diffuse_frac > 0.6)
      - clear_gain_pct     : % gain on clear timesteps (diffuse_frac < 0.3)
      - overcast_gain_pct  : % gain on overcast timesteps (diffuse_frac > 0.8)
    """
    # Daytime only (GHI > 10 W/m²)
    day = results[results["ghi"] > 10].copy()

    if len(day) == 0:
        return {"error": "No daytime data found"}

    # Angle MAE: how far is astronomical tracking from optimal?
    angle_mae = np.mean(np.abs(day["optimal_angle"] - day["astro_angle"]))

    # Energy totals (sum of POA irradiance as proxy for energy)
    total_b4 = day["max_poa"].sum()
    total_b1 = day["astro_poa"].sum()
    total_b2 = day["poa_horizontal"].sum()

    energy_gain_b4_vs_b1 = (total_b4 - total_b1) / total_b1 * 100

    # Stratified by sky condition (using diffuse fraction)
    metrics = {
        "total_timesteps": len(day),
        "angle_mae_deg": round(float(angle_mae), 2),
        "total_energy_b1_Wh_m2": round(float(total_b1), 1),
        "total_energy_b4_Wh_m2": round(float(total_b4), 1),
        "total_energy_b2_Wh_m2": round(float(total_b2), 1),
        "energy_gain_b4_vs_b1_pct": round(float(energy_gain_b4_vs_b1), 3),
    }

    # Stratified gains
    conditions = {
        "clear": day["diffuse_frac"] < 0.3,
        "partly_cloudy": (day["diffuse_frac"] >= 0.3) & (day["diffuse_frac"] < 0.7),
        "overcast": day["diffuse_frac"] >= 0.7,
    }

    for name, mask in conditions.items():
        subset = day[mask]
        if len(subset) > 0:
            b4_sum = subset["max_poa"].sum()
            b1_sum = subset["astro_poa"].sum()
            gain = (b4_sum - b1_sum) / b1_sum * 100 if b1_sum > 0 else 0
            metrics[f"{name}_count"] = int(len(subset))
            metrics[f"{name}_gain_pct"] = round(float(gain), 3)
            metrics[f"{name}_angle_mae"] = round(
                float(np.mean(np.abs(subset["optimal_angle"] - subset["astro_angle"]))),
                2,
            )
        else:
            metrics[f"{name}_count"] = 0

    return metrics


# =============================================================================
# Visualization
# =============================================================================

def plot_results(results: pd.DataFrame, output_path: str):
    """Generate a multi-panel comparison plot of B4 vs B1."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    # Daytime only
    day = results[results["ghi"] > 10].copy()

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(
        "B4 (Sensor-Only Perez) vs B1 (Astronomical Tracking)",
        fontsize=14,
        fontweight="bold",
    )

    # Panel 1: Irradiance components
    ax = axes[0]
    ax.plot(day.index, day["ghi"], label="GHI", color="#FFB300", alpha=0.8, lw=0.8)
    ax.plot(day.index, day["dni"], label="DNI", color="#E53935", alpha=0.8, lw=0.8)
    ax.plot(day.index, day["dhi"], label="DHI", color="#1E88E5", alpha=0.8, lw=0.8)
    ax.set_ylabel("Irradiance (W/m²)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Measured Irradiance Components", fontsize=11)
    ax.grid(True, alpha=0.3)

    # Panel 2: Optimal angle vs astronomical angle
    ax = axes[1]
    ax.plot(
        day.index, day["astro_angle"],
        label="B1: Astronomical", color="#7B1FA2", alpha=0.7, lw=0.8,
    )
    ax.plot(
        day.index, day["optimal_angle"],
        label="B4: Perez Optimal", color="#00897B", alpha=0.8, lw=0.8,
    )
    ax.set_ylabel("Rotation Angle (°)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Tracker Rotation Angle: B4 vs B1", fontsize=11)
    ax.grid(True, alpha=0.3)

    # Panel 3: POA irradiance comparison
    ax = axes[2]
    ax.plot(
        day.index, day["astro_poa"],
        label="B1 POA", color="#7B1FA2", alpha=0.7, lw=0.8,
    )
    ax.plot(
        day.index, day["max_poa"],
        label="B4 POA (optimal)", color="#00897B", alpha=0.8, lw=0.8,
    )
    ax.fill_between(
        day.index,
        day["astro_poa"],
        day["max_poa"],
        where=day["max_poa"] > day["astro_poa"],
        color="#00897B",
        alpha=0.15,
        label="B4 gain",
    )
    ax.set_ylabel("POA Irradiance (W/m²)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Plane-of-Array Irradiance", fontsize=11)
    ax.grid(True, alpha=0.3)

    # Panel 4: Diffuse fraction + angle deviation
    ax = axes[3]
    angle_diff = np.abs(day["optimal_angle"] - day["astro_angle"])
    color_map = ax.scatter(
        day.index, angle_diff,
        c=day["diffuse_frac"], cmap="RdYlBu_r",
        s=2, alpha=0.6, vmin=0, vmax=1,
    )
    ax.set_ylabel("|Optimal − Astro| (°)")
    ax.set_xlabel("Time")
    ax.set_title("Angle Deviation Colored by Diffuse Fraction", fontsize=11)
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(color_map, ax=ax, pad=0.01)
    cbar.set_label("Diffuse Fraction (DHI/GHI)", fontsize=9)

    # Format x-axis
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Plot saved to {output_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="B4 Baseline: Sensor-Only Perez Optimal Tracker Angle"
    )
    parser.add_argument(
        "--parquet",
        type=str,
        default=None,
        help="Merged parquet (Datetime, GHI, DNI, DHI). If omitted, tries "
        "data/merge_parquets/nrel_merged_2018_tar.parquet then data/merge_parquets/nrel_merged_2018_2021.parquet.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="NREL BMS CSV (alternative to --parquet).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Ignore parquet/CSV and use synthetic irradiance.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=3,
        help="Synthetic days (only with --synthetic).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional: use only first N rows after sort (debug / faster runs).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save output files.",
    )
    parser.add_argument(
        "--angle-step",
        type=int,
        default=1,
        help="Angle sweep resolution in degrees (default: 1).",
    )
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load or generate data ────────────────────────────────────────────
    if args.synthetic:
        print("[INFO] --synthetic: using generated irradiance.")
        irradiance_df = generate_synthetic_data(days=args.days)
    elif args.data:
        irradiance_df = load_real_data(args.data)
    elif args.parquet:
        irradiance_df = load_parquet_irradiance(args.parquet)
    else:
        chosen = None
        for p in default_parquet_candidates():
            if p.is_file():
                chosen = p
                break
        if chosen is not None:
            print(f"[INFO] Using default parquet: {chosen}")
            irradiance_df = load_parquet_irradiance(chosen)
        else:
            print("[INFO] No --parquet/--data; using synthetic data.")
            irradiance_df = generate_synthetic_data(days=args.days)

    if args.max_rows is not None:
        irradiance_df = irradiance_df.iloc[: int(args.max_rows)].copy()
        print(f"[INFO] Truncated to max_rows={args.max_rows}")

    # ── Compute solar position ───────────────────────────────────────────
    print("[INFO] Computing solar positions...")
    solpos = get_solarposition(
        irradiance_df.index, LATITUDE, LONGITUDE, ALTITUDE
    )

    # ── Compute optimal angles via Perez sweep ───────────────────────────
    angles = np.arange(-MAX_ANGLE, MAX_ANGLE + args.angle_step, args.angle_step)
    results = compute_optimal_angle_perez(irradiance_df, solpos, angles)

    # ── Evaluate ─────────────────────────────────────────────────────────
    metrics = compute_metrics(results)

    print("\n" + "=" * 60)
    print("  B4 BASELINE RESULTS")
    print("=" * 60)
    for key, val in metrics.items():
        print(f"  {key:35s} : {val}")
    print("=" * 60)

    # ── Save outputs ─────────────────────────────────────────────────────
    csv_path = output_dir / "b4_optimal_angles.csv"
    results.to_csv(csv_path)
    print(f"\n[INFO] Results saved to {csv_path}")

    json_path = output_dir / "b4_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] Metrics saved to {json_path}")

    # ── Plot ──────────────────────────────────────────────────────────────
    plot_path = output_dir / "b4_vs_b1_comparison.png"
    plot_results(results, str(plot_path))

    print("\n[DONE] B4 sensor-only Perez baseline complete.")


if __name__ == "__main__":
    main()
