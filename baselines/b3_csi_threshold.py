"""
B3 Baseline: CSI Threshold Switch

Decision rule:
    - Compute the Clear-Sky Index (CSI) at each timestep:
          CSI = GHI_measured / GHI_clearsky
    - If CSI < 0.4  → go horizontal  (rotation angle = 0°)
    - If CSI >= 0.4  → track the sun astronomically (same as B1)

Rationale:
    Under heavy cloud cover the sky irradiance is predominantly diffuse.
    A horizontal panel captures diffuse radiation equally from all directions,
    so tracking the sun adds no benefit and can even reduce yield.  A simple
    CSI threshold gives a zero-cost heuristic that any plant controller can
    implement without ML or additional sensors beyond a pyranometer.

Usage:
    # With synthetic data (for testing the pipeline):
    python b3_csi_threshold.py

    # With real NREL BMS CSV data:
    python b3_csi_threshold.py --data path/to/bms_data.csv

Output:
    - results/b3_csi_results.csv        : Per-timestep angles and CSI values
    - results/b3_vs_baselines.png       : Visual comparison plot
    - results/b3_metrics.json           : Evaluation metrics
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
from pvlib.location import Location
from pvlib.solarposition import get_solarposition
from pvlib.tracking import singleaxis

# ─── Site Configuration (NREL SRRL, Golden, CO) ─────────────────────────────
# Canonical values in src/config.py; duplicated here for standalone execution.
LATITUDE = 39.742
LONGITUDE = -105.18
ALTITUDE = 1829  # meters
TIMEZONE = "MST"  # NREL BMS data uses MST (no daylight saving)

# ─── Tracker Configuration ──────────────────────────────────────────────────
AXIS_TILT = 0       # Horizontal axis
AXIS_AZIMUTH = 180   # N-S axis (pvlib convention: 180 = south-facing axis)
MAX_ANGLE = 90       # Maximum rotation in either direction

# ─── CSI Threshold ──────────────────────────────────────────────────────────
DEFAULT_CSI_THRESHOLD = 0.4


# =============================================================================
# Data Loading  (shared patterns with B4)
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
            kernel = np.ones(10) / 10
            cloud = np.convolve(cloud, kernel, mode="same")
            ghi[mask] = ghi_clear[mask] * cloud
            dni[mask] = dni_clear[mask] * cloud ** 2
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
# Clear-Sky Model & CSI Computation
# =============================================================================

def compute_clearsky_ghi(times: pd.DatetimeIndex) -> pd.Series:
    """
    Compute clear-sky GHI using the pvlib Ineichen model for the NREL SRRL site.

    Returns a Series of clear-sky GHI values aligned to the input timestamps.
    """
    site = Location(LATITUDE, LONGITUDE, TIMEZONE, ALTITUDE, name="NREL SRRL")
    cs = site.get_clearsky(times, model="ineichen")
    return cs["ghi"]


def compute_csi(ghi_measured: pd.Series, ghi_clearsky: pd.Series) -> pd.Series:
    """
    Compute the Clear-Sky Index (CSI) = GHI_measured / GHI_clearsky.

    CSI ≈ 1.0 → clear sky  (tracking is beneficial)
    CSI < 0.4 → heavy cloud (horizontal is better)
    CSI > 1.0 → cloud enhancement (possible, clipped to 1.5 for sanity)

    Values where GHI_clearsky is near zero (nighttime) are set to NaN.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        csi = np.where(ghi_clearsky > 10, ghi_measured / ghi_clearsky, np.nan)
    # Clip to reasonable range
    csi = np.clip(csi, 0, 1.5)
    return pd.Series(csi, index=ghi_measured.index, name="csi")


# =============================================================================
# Tracker Geometry  (shared with B4)
# =============================================================================

def rotation_angle_to_surface(rotation_angle: float):
    """
    Convert a single-axis tracker rotation angle to surface tilt and azimuth.

    For a N-S horizontal single-axis tracker (axis_azimuth=180), pvlib uses:
      - rotation_angle < 0 → panel faces EAST  (surface_azimuth = 90°)
      - rotation_angle > 0 → panel faces WEST  (surface_azimuth = 270°)
      - rotation_angle = 0 → panel is HORIZONTAL (tilt = 0°)
    """
    surface_tilt = abs(rotation_angle)
    if rotation_angle < 0:
        surface_azimuth = 90.0   # East-facing
    elif rotation_angle > 0:
        surface_azimuth = 270.0  # West-facing
    else:
        surface_azimuth = 180.0  # Horizontal — azimuth doesn't matter at tilt=0
    return surface_tilt, surface_azimuth


# =============================================================================
# Core Computation: B3 CSI Threshold Switch
# =============================================================================

def compute_b3_angles(
    irradiance_df: pd.DataFrame,
    solpos: pd.DataFrame,
    csi: pd.Series,
    csi_threshold: float = DEFAULT_CSI_THRESHOLD,
) -> pd.DataFrame:
    """
    Compute B3 tracker angle at each timestep using CSI threshold logic.

    Decision rule:
        if CSI < csi_threshold  → rotation_angle = 0° (horizontal)
        if CSI >= csi_threshold → rotation_angle = astronomical tracking (B1)

    Also computes B1 (astronomical tracking) and B4 (Perez optimal) for
    reference comparison, plus POA irradiance at each strategy's angle.

    Parameters
    ----------
    irradiance_df : pd.DataFrame
        Must contain columns 'ghi', 'dni', 'dhi'. Index = DatetimeIndex.
    solpos : pd.DataFrame
        Solar position with 'apparent_zenith' and 'azimuth' columns.
    csi : pd.Series
        Clear-Sky Index per timestep.
    csi_threshold : float
        CSI below this → horizontal. Default 0.4.

    Returns
    -------
    pd.DataFrame with columns:
        - csi             : Clear-Sky Index
        - b1_angle        : Astronomical tracking angle (degrees)
        - b3_angle        : B3 decision angle (degrees)
        - b3_decision     : 'horizontal' or 'track'
        - b1_poa          : POA at B1 angle (W/m²)
        - b3_poa          : POA at B3 angle (W/m²)
        - poa_horizontal  : POA at 0° (W/m²)
        - diffuse_frac    : DHI/GHI
    """
    n_times = len(irradiance_df)
    print(f"[INFO] Computing B3 angles for {n_times} timesteps "
          f"(CSI threshold = {csi_threshold})...")

    # Get extraterrestrial DNI for Perez model
    dni_extra = get_extra_radiation(irradiance_df.index)

    # Pre-extract arrays
    ghi = irradiance_df["ghi"].values
    dni = irradiance_df["dni"].values
    dhi = irradiance_df["dhi"].values
    zenith = solpos["apparent_zenith"].values
    azimuth = solpos["azimuth"].values

    # ── B1: Astronomical tracking ────────────────────────────────────────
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
        b1_angle = theta.fillna(0).values
    else:
        b1_angle = np.nan_to_num(np.asarray(theta, dtype=float), nan=0.0)

    # ── B3 decision: threshold on CSI ────────────────────────────────────
    csi_values = csi.values
    go_horizontal = np.where(np.isnan(csi_values), True, csi_values < csi_threshold)
    b3_angle = np.where(go_horizontal, 0.0, b1_angle)
    b3_decision = np.where(go_horizontal, "horizontal", "track")

    # ── Compute POA for each strategy ────────────────────────────────────
    print("[INFO] Computing POA irradiance for B1, B3, and horizontal...")

    def _poa_at_angle(angle_array):
        """Compute POA irradiance for an array of per-timestep angles."""
        poa_out = np.zeros(n_times)
        for t in range(n_times):
            tilt, az = rotation_angle_to_surface(angle_array[t])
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
                poa_out[t] = poa["poa_global"]
            except Exception:
                poa_out[t] = 0.0
        return poa_out

    b1_poa = _poa_at_angle(b1_angle)
    b3_poa = _poa_at_angle(b3_angle)

    # Horizontal (0° for every timestep)
    poa_horizontal = _poa_at_angle(np.zeros(n_times))

    # ── Diffuse fraction ─────────────────────────────────────────────────
    with np.errstate(divide="ignore", invalid="ignore"):
        diffuse_frac = np.where(ghi > 10, dhi / ghi, np.nan)

    # ── Assemble results ─────────────────────────────────────────────────
    results = pd.DataFrame(
        {
            "csi": csi_values,
            "b1_angle": b1_angle,
            "b3_angle": b3_angle,
            "b3_decision": b3_decision,
            "b1_poa": b1_poa,
            "b3_poa": b3_poa,
            "poa_horizontal": poa_horizontal,
            "ghi": ghi,
            "dni": dni,
            "dhi": dhi,
            "diffuse_frac": diffuse_frac,
        },
        index=irradiance_df.index,
    )

    # Summary
    n_day = (ghi > 10).sum()
    n_horiz = (go_horizontal & (ghi > 10)).sum()
    n_track = n_day - n_horiz
    print(f"[INFO] Daytime timesteps: {n_day}")
    print(f"       → Horizontal decisions: {n_horiz} "
          f"({n_horiz / n_day * 100:.1f}%)")
    print(f"       → Track decisions:      {n_track} "
          f"({n_track / n_day * 100:.1f}%)")

    return results


# =============================================================================
# Evaluation
# =============================================================================

def compute_metrics(results: pd.DataFrame) -> dict:
    """
    Compute evaluation metrics for B3 vs B1, B2 (horizontal), and report
    energy gains/losses.

    Returns dict with stratified metrics by sky condition.
    """
    # Daytime only (GHI > 10 W/m²)
    day = results[results["ghi"] > 10].copy()

    if len(day) == 0:
        return {"error": "No daytime data found"}

    # Energy totals (sum of POA irradiance as proxy for energy)
    total_b1 = day["b1_poa"].sum()
    total_b3 = day["b3_poa"].sum()
    total_b2 = day["poa_horizontal"].sum()

    energy_gain_b3_vs_b1 = (total_b3 - total_b1) / total_b1 * 100 if total_b1 > 0 else 0
    energy_gain_b3_vs_b2 = (total_b3 - total_b2) / total_b2 * 100 if total_b2 > 0 else 0

    # Angle MAE between B3 and B1
    angle_mae = np.mean(np.abs(day["b3_angle"] - day["b1_angle"]))

    # Decision stats
    n_horiz = (day["b3_decision"] == "horizontal").sum()
    n_track = (day["b3_decision"] == "track").sum()

    metrics = {
        "total_daytime_timesteps": int(len(day)),
        "n_horizontal_decisions": int(n_horiz),
        "n_track_decisions": int(n_track),
        "horizontal_pct": round(float(n_horiz / len(day) * 100), 1),
        "angle_mae_b3_vs_b1_deg": round(float(angle_mae), 2),
        "total_energy_b1_Wh_m2": round(float(total_b1), 1),
        "total_energy_b2_Wh_m2": round(float(total_b2), 1),
        "total_energy_b3_Wh_m2": round(float(total_b3), 1),
        "energy_gain_b3_vs_b1_pct": round(float(energy_gain_b3_vs_b1), 3),
        "energy_gain_b3_vs_b2_pct": round(float(energy_gain_b3_vs_b2), 3),
    }

    # Stratified gains by sky condition (using diffuse fraction)
    conditions = {
        "clear": day["diffuse_frac"] < 0.3,
        "partly_cloudy": (day["diffuse_frac"] >= 0.3) & (day["diffuse_frac"] < 0.7),
        "overcast": day["diffuse_frac"] >= 0.7,
    }

    for name, mask in conditions.items():
        subset = day[mask]
        if len(subset) > 0:
            b3_sum = subset["b3_poa"].sum()
            b1_sum = subset["b1_poa"].sum()
            gain = (b3_sum - b1_sum) / b1_sum * 100 if b1_sum > 0 else 0
            n_h = (subset["b3_decision"] == "horizontal").sum()
            metrics[f"{name}_count"] = int(len(subset))
            metrics[f"{name}_n_horizontal"] = int(n_h)
            metrics[f"{name}_gain_b3_vs_b1_pct"] = round(float(gain), 3)
            metrics[f"{name}_angle_mae"] = round(
                float(np.mean(np.abs(subset["b3_angle"] - subset["b1_angle"]))),
                2,
            )
        else:
            metrics[f"{name}_count"] = 0

    return metrics


# =============================================================================
# Visualization
# =============================================================================

def plot_results(results: pd.DataFrame, output_path: str, csi_threshold: float):
    """Generate a multi-panel comparison plot for B3."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    # Daytime only
    day = results[results["ghi"] > 10].copy()

    fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)
    fig.suptitle(
        f"B3 (CSI Threshold Switch, τ = {csi_threshold}) vs B1 (Astronomical)",
        fontsize=14,
        fontweight="bold",
    )

    # Panel 1: CSI with threshold line
    ax = axes[0]
    ax.scatter(
        day.index, day["csi"],
        c=day["csi"], cmap="RdYlGn", s=2, alpha=0.6, vmin=0, vmax=1.2,
    )
    ax.axhline(
        y=csi_threshold, color="#E53935", linestyle="--", lw=1.5,
        label=f"Threshold (τ = {csi_threshold})",
    )
    ax.fill_between(
        day.index, 0, csi_threshold,
        color="#E53935", alpha=0.08, label="→ Horizontal",
    )
    ax.fill_between(
        day.index, csi_threshold, 1.5,
        color="#43A047", alpha=0.06, label="→ Track sun",
    )
    ax.set_ylabel("Clear-Sky Index")
    ax.set_ylim(0, 1.5)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Clear-Sky Index & Decision Regions", fontsize=11)
    ax.grid(True, alpha=0.3)

    # Panel 2: Tracker angle comparison
    ax = axes[1]
    ax.plot(
        day.index, day["b1_angle"],
        label="B1: Astronomical", color="#7B1FA2", alpha=0.7, lw=0.8,
    )
    ax.plot(
        day.index, day["b3_angle"],
        label="B3: CSI Switch", color="#FF6F00", alpha=0.8, lw=0.8,
    )
    ax.axhline(y=0, color="gray", linestyle=":", lw=0.5)
    ax.set_ylabel("Rotation Angle (°)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Tracker Rotation Angle: B3 vs B1", fontsize=11)
    ax.grid(True, alpha=0.3)

    # Panel 3: POA irradiance comparison
    ax = axes[2]
    ax.plot(
        day.index, day["b1_poa"],
        label="B1 POA", color="#7B1FA2", alpha=0.7, lw=0.8,
    )
    ax.plot(
        day.index, day["b3_poa"],
        label="B3 POA", color="#FF6F00", alpha=0.8, lw=0.8,
    )
    ax.plot(
        day.index, day["poa_horizontal"],
        label="B2 POA (horizontal)", color="#78909C", alpha=0.5, lw=0.6,
        linestyle="--",
    )
    # Shade where B3 beats B1
    ax.fill_between(
        day.index,
        day["b1_poa"],
        day["b3_poa"],
        where=day["b3_poa"] > day["b1_poa"],
        color="#FF6F00",
        alpha=0.15,
        label="B3 gain over B1",
    )
    # Shade where B1 beats B3
    ax.fill_between(
        day.index,
        day["b3_poa"],
        day["b1_poa"],
        where=day["b1_poa"] > day["b3_poa"],
        color="#7B1FA2",
        alpha=0.10,
        label="B1 gain over B3",
    )
    ax.set_ylabel("POA Irradiance (W/m²)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Plane-of-Array Irradiance", fontsize=11)
    ax.grid(True, alpha=0.3)

    # Panel 4: Irradiance components
    ax = axes[3]
    ax.plot(day.index, day["ghi"], label="GHI", color="#FFB300", alpha=0.8, lw=0.8)
    ax.plot(day.index, day["dni"], label="DNI", color="#E53935", alpha=0.8, lw=0.8)
    ax.plot(day.index, day["dhi"], label="DHI", color="#1E88E5", alpha=0.8, lw=0.8)
    ax.set_ylabel("Irradiance (W/m²)")
    ax.set_xlabel("Time")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Measured Irradiance Components", fontsize=11)
    ax.grid(True, alpha=0.3)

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
        description="B3 Baseline: CSI Threshold Switch Tracker Control"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to NREL BMS CSV file. If not provided, uses synthetic data.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=3,
        help="Number of synthetic days to generate (only used without --data).",
    )
    parser.add_argument(
        "--csi-threshold",
        type=float,
        default=DEFAULT_CSI_THRESHOLD,
        help=f"CSI threshold for horizontal switch (default: {DEFAULT_CSI_THRESHOLD}).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save output files.",
    )
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csi_threshold = args.csi_threshold

    # ── Load or generate data ────────────────────────────────────────────
    if args.data:
        irradiance_df = load_real_data(args.data)
    else:
        print("[INFO] No --data path provided. Using synthetic data for testing.")
        irradiance_df = generate_synthetic_data(days=args.days)

    # ── Compute solar position ───────────────────────────────────────────
    print("[INFO] Computing solar positions...")
    solpos = get_solarposition(
        irradiance_df.index, LATITUDE, LONGITUDE, ALTITUDE
    )

    # ── Compute clear-sky GHI and CSI ────────────────────────────────────
    print("[INFO] Computing clear-sky GHI (Ineichen model)...")
    ghi_clearsky = compute_clearsky_ghi(irradiance_df.index)
    csi = compute_csi(irradiance_df["ghi"], ghi_clearsky)

    # ── Compute B3 angles ────────────────────────────────────────────────
    results = compute_b3_angles(irradiance_df, solpos, csi, csi_threshold)

    # ── Evaluate ─────────────────────────────────────────────────────────
    metrics = compute_metrics(results)

    print("\n" + "=" * 60)
    print("  B3 BASELINE RESULTS")
    print("=" * 60)
    for key, val in metrics.items():
        print(f"  {key:35s} : {val}")
    print("=" * 60)

    # ── Save outputs ─────────────────────────────────────────────────────
    csv_path = output_dir / "b3_csi_results.csv"
    results.to_csv(csv_path)
    print(f"\n[INFO] Results saved to {csv_path}")

    json_path = output_dir / "b3_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] Metrics saved to {json_path}")

    # ── Plot ──────────────────────────────────────────────────────────────
    plot_path = output_dir / "b3_vs_baselines.png"
    plot_results(results, str(plot_path), csi_threshold)

    print(f"\n[DONE] B3 CSI threshold switch baseline complete "
          f"(τ = {csi_threshold}).")


if __name__ == "__main__":
    main()
