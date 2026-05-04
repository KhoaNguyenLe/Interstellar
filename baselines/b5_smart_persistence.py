"""
B5 Baseline: Smart persistence (clear-sky index persists forward)

Research plan (Section 4):
  B5 Smart persistence: Current clear-sky index persists forward

Exact persistence definition (forecast horizon h):
  - At time (t - h), the best guess for CSI(t) is CSI(t - h).
    i.e., CSI persists forward unchanged across the horizon.

In this repo, we use that persisted CSI forecast as a simple tracker-control rule:
  1) Compute clear-sky index CSI(t) = GHI(t) / GHI_clear(t) using pvlib Ineichen.
  2) Forecast CSI at time t from h steps earlier:
        CSI_hat(t) = CSI(t - h)
  3) Decide action at time t:
        if CSI_hat(t) < csi_threshold -> go horizontal (angle = 0°)
        else -> track sun (astronomical single-axis tracking angle, B1)

We compute achieved POA irradiance for B5 using the Perez transposition model and
compare energy vs B1 (astronomical). The first h timesteps have no CSI_hat (no
history) and are excluded from evaluation metrics.

Inputs (default: merged NREL parquet from this project):
  - --parquet: prefers data/merge_parquets/nrel_merged_2018_tar.parquet, else legacy
    data/merge_parquets/nrel_merged_2018_2021.parquet. Columns: Datetime, GHI, DNI, DHI
  - --data: legacy BMS CSV (timestamp/ghi/dni/dhi mapping)
  - --synthetic: tiny synthetic run for smoke tests only

Outputs (in --output-dir, default: results/):
  - b5_timeseries.csv          : angles + POA time series
  - b5_metrics.json            : summary metrics
  - b5_vs_b1_comparison.png    : plot (angles, POA, CSI)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pvlib.irradiance import get_extra_radiation, get_total_irradiance
from pvlib.solarposition import get_solarposition
from pvlib.tracking import singleaxis

# ─── Site Configuration (NREL SRRL, Golden, CO) ─────────────────────────────
LATITUDE = 39.742
LONGITUDE = -105.18
ALTITUDE = 1829  # meters
# Match merged parquet / NREL weather export (minute-of-day in MST).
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
    print(f"[INFO] Loaded {len(df)} records from {csv_path}")
    return df


def default_parquet_path() -> Path | None:
    """Prefer local 2018 tar-indexed bundle, then legacy 4-year parquet."""
    root = Path(__file__).resolve().parents[1]
    p2018 = root / "data" / "merge_parquets" / "nrel_merged_2018_tar.parquet"
    if p2018.is_file():
        return p2018
    legacy = root / "data" / "merge_parquets" / "nrel_merged_2018_2021.parquet"
    if legacy.is_file():
        return legacy
    return None


def load_parquet_irradiance(parquet_path: str | Path) -> pd.DataFrame:
    """
    Load GHI/DNI/DHI from merged training parquet (build_nrel_parquet output).

    Expected columns: Datetime, GHI, DNI, DHI
    Index: tz-aware DatetimeIndex in MST (localized if naive).
    """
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
    return df


def generate_synthetic_data(start: str = "2024-06-15", days: int = 3, freq: str = "1min") -> pd.DataFrame:
    """Synthetic GHI/DNI/DHI generator matching the B4 script patterns."""
    from pvlib.solarposition import get_solarposition as _get_solarposition

    times = pd.date_range(start=start, periods=days * 24 * 60, freq=freq, tz=TIMEZONE)
    solpos = _get_solarposition(times, LATITUDE, LONGITUDE, ALTITUDE)
    zenith = solpos["apparent_zenith"].values
    cos_z = np.clip(np.cos(np.radians(zenith)), 0, None)

    ghi_clear = 1050 * cos_z**1.2
    dni_clear = 950 * np.clip(cos_z**0.4, 0, 1)
    dhi_clear = ghi_clear - dni_clear * cos_z

    day_of_period = (times - times[0]).days
    rng = np.random.default_rng(42)

    ghi = np.zeros_like(ghi_clear)
    dni = np.zeros_like(dni_clear)
    dhi = np.zeros_like(dhi_clear)

    for d in range(days):
        mask = day_of_period == d
        if d == 0:
            ghi[mask] = ghi_clear[mask]
            dni[mask] = dni_clear[mask]
            dhi[mask] = dhi_clear[mask]
        elif d == 1:
            cloud = rng.uniform(0.3, 1.0, size=mask.sum())
            kernel = np.ones(10) / 10
            cloud = np.convolve(cloud, kernel, mode="same")
            ghi[mask] = ghi_clear[mask] * cloud
            dni[mask] = dni_clear[mask] * cloud**2
            dhi[mask] = ghi[mask] - dni[mask] * cos_z[mask]
        else:
            ghi[mask] = ghi_clear[mask] * 0.35
            dni[mask] = ghi_clear[mask] * 0.02
            dhi[mask] = ghi[mask] - dni[mask] * cos_z[mask]

    ghi = np.clip(ghi, 0, 1400)
    dni = np.clip(dni, 0, 1200)
    dhi = np.clip(dhi, 0, 800)
    night = zenith > 90
    ghi[night] = 0
    dni[night] = 0
    dhi[night] = 0

    print(f"[INFO] Generated {len(times)} synthetic records ({days} days)")
    return pd.DataFrame({"ghi": ghi, "dni": dni, "dhi": dhi}, index=times)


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


def compute_csi(index: pd.DatetimeIndex, ghi: pd.Series) -> pd.Series:
    """
    Compute clear-sky index using Ineichen clear-sky GHI, with nighttime /
    near-night conditions masked out so CSI does not spike and skew plots.

    Any timestep with:
      - very low clear-sky GHI, or
      - very low measured GHI
    is treated as nighttime and returns NaN CSI.
    """
    from pvlib.location import Location

    loc = Location(LATITUDE, LONGITUDE, tz=TIMEZONE, altitude=ALTITUDE)
    cs = loc.get_clearsky(index, model="ineichen")
    ghi_clear = cs["ghi"].astype(float)

    # Night / near-night mask: clear-sky envelope or actual GHI too small
    night_mask = (ghi_clear < 50.0) | (ghi < 10.0)
    ghi_clear = ghi_clear.mask(night_mask)

    csi = ghi / ghi_clear
    csi = csi.clip(lower=0)
    csi[night_mask] = np.nan
    return csi


def metrics_summary(df: pd.DataFrame) -> dict:
    """Energy-gain style summary comparing B5 vs B1 (daytime only)."""
    day = df[(df["ghi"] > 10) & df["csi_hat"].notna()].copy()
    if len(day) == 0:
        return {"error": "No daytime data found"}

    b5 = day["b5_poa"].sum()
    b1 = day["b1_poa"].sum()
    b2 = day["b2_poa"].sum()
    gain = (b5 - b1) / b1 * 100 if b1 > 0 else 0.0

    # Condition stratification using *actual* CSI (not persisted)
    conditions = {
        "clear": day["csi"] > 0.7,
        "partly_cloudy": (day["csi"] <= 0.7) & (day["csi"] >= 0.4),
        "overcast": day["csi"] < 0.4,
    }
    out = {
        "total_timesteps": int(len(day)),
        "total_energy_b1_Wh_m2": round(float(b1), 1),
        "total_energy_b5_Wh_m2": round(float(b5), 1),
        "total_energy_b2_Wh_m2": round(float(b2), 1),
        "energy_gain_b5_vs_b1_pct": round(float(gain), 3),
        "horizon_steps": int(day["horizon_steps"].iloc[0]),
        "csi_threshold": float(day["csi_threshold"].iloc[0]),
    }

    # CSI persistence forecast error (daytime, where CSI_hat exists)
    csi_err = (day["csi"] - day["csi_hat"]).astype(float)
    out["csi_mae"] = round(float(np.mean(np.abs(csi_err))), 4)
    out["csi_rmse"] = round(float(np.sqrt(np.mean(csi_err**2))), 4)

    for name, mask in conditions.items():
        sub = day[mask]
        out[f"{name}_count"] = int(len(sub))
        if len(sub) == 0:
            continue
        b5s = sub["b5_poa"].sum()
        b1s = sub["b1_poa"].sum()
        out[f"{name}_gain_pct"] = round(float((b5s - b1s) / b1s * 100 if b1s > 0 else 0.0), 3)

    return out


def plot(df: pd.DataFrame, output_path: Path):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    day = df[df["ghi"] > 10].copy()
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle("B5 (Smart Persistence) vs B1 (Astronomical Tracking)", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.plot(day.index, day["ghi"], label="GHI", color="#FFB300", lw=0.8, alpha=0.8)
    ax.set_ylabel("GHI (W/m²)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    ax = axes[1]
    ax.plot(day.index, day["b1_angle"], label="B1 angle", color="#7B1FA2", lw=0.8, alpha=0.7)
    ax.plot(day.index, day["b5_angle"], label="B5 angle", color="#00897B", lw=0.8, alpha=0.8)
    ax.set_ylabel("Angle (°)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    ax = axes[2]
    ax.plot(
        day.index,
        day["b1_poa"],
        label="B1 POA (tracking)",
        color="#7B1FA2",
        lw=0.9,
        alpha=0.8,
    )
    ax.plot(
        day.index,
        day["b5_poa"],
        label="B5 POA (smart persistence)",
        color="#00897B",
        lw=0.9,
        alpha=0.9,
    )
    ax.plot(
        day.index,
        day["b2_poa"],
        label="B2 POA (horizontal)",
        color="#006064",
        lw=0.9,
        alpha=0.8,
        linestyle="--",
    )
    ax.fill_between(
        day.index,
        day["b1_poa"],
        day["b5_poa"],
        where=day["b5_poa"] > day["b1_poa"],
        color="#00897B",
        alpha=0.15,
        label="B5 gain vs B1",
    )
    ax.set_ylabel("POA (W/m²)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    ax = axes[3]
    ax.plot(day.index, day["csi"], label="CSI (actual)", color="#1E88E5", lw=0.8, alpha=0.9)
    ax.plot(day.index, day["csi_hat"], label="CSI_hat (persisted)", color="#E53935", lw=0.8, alpha=0.75)
    ax.axhline(day["csi_threshold"].iloc[0], color="black", lw=0.8, alpha=0.5, linestyle="--", label="threshold")
    ax.set_ylabel("CSI")
    ax.set_xlabel("Time")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Plot saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="B5 Baseline: Smart persistence (CSI persists forward)")
    parser.add_argument(
        "--parquet",
        type=str,
        default=None,
        help="Merged NREL parquet (Datetime, GHI, DNI, DHI). Default: 2018 tar-indexed, then legacy 4-year if present.",
    )
    parser.add_argument("--data", type=str, default=None, help="Legacy BMS CSV (optional alternative to parquet).")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic irradiance (smoke test) instead of parquet/CSV.",
    )
    parser.add_argument("--days", type=int, default=3, help="Synthetic days (only with --synthetic).")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for outputs.")
    parser.add_argument("--horizon-steps", type=int, default=1, help="Persistence lag in timesteps (default: 1).")
    parser.add_argument("--csi-threshold", type=float, default=0.4, help="CSI threshold for horizontal action.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional: only first N rows after load (faster local tests).",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        irr = generate_synthetic_data(days=args.days)
    elif args.data:
        irr = load_real_data(args.data)
    else:
        pq_path = Path(args.parquet) if args.parquet else default_parquet_path()
        if pq_path is not None and pq_path.is_file():
            irr = load_parquet_irradiance(pq_path)
        else:
            print(
                "[ERROR] No data source: provide --parquet, --data, or --synthetic.\n"
                f"        Default parquet not found (tried 2018 tar + legacy).",
                file=sys.stderr,
            )
            sys.exit(1)

    if args.max_rows is not None:
        irr = irr.iloc[: int(args.max_rows)].copy()
        print(f"[INFO] Truncated to max_rows={args.max_rows}")

    print("[INFO] Computing solar positions...")
    solpos = get_solarposition(irr.index, LATITUDE, LONGITUDE, ALTITUDE)

    print("[INFO] Computing B1 astronomical tracking angles...")
    b1_angle = compute_b1_astronomical_angles(solpos)

    print("[INFO] Computing clear-sky index (CSI)...")
    csi = compute_csi(irr.index, irr["ghi"])
    # Exact persistence: CSI(t) is forecast as CSI(t-h) (no fill / no peeking).
    csi_hat = csi.shift(args.horizon_steps)

    print("[INFO] Building B5 control action from persisted CSI...")
    # Where CSI_hat is unavailable (first h steps), default to B1 tracking.
    horiz = (csi_hat < args.csi_threshold) & csi_hat.notna()
    b5_angle = np.where(horiz.values, 0.0, b1_angle)

    print("[INFO] Computing POA for B1 and B5 (Perez)...")
    ghi = irr["ghi"].values
    dni = irr["dni"].values
    dhi = irr["dhi"].values
    b1_poa = compute_poa_for_angles(irr.index, solpos, ghi, dni, dhi, b1_angle)
    b5_poa = compute_poa_for_angles(irr.index, solpos, ghi, dni, dhi, b5_angle)
    # B2: always horizontal (0°) for direct comparison
    b2_angles = np.zeros_like(b1_angle, dtype=float)
    b2_poa = compute_poa_for_angles(irr.index, solpos, ghi, dni, dhi, b2_angles)

    df = pd.DataFrame(
        {
            "ghi": ghi,
            "dni": dni,
            "dhi": dhi,
            "csi": csi.values,
            "csi_hat": csi_hat.values,
            "b1_angle": b1_angle,
            "b5_angle": b5_angle,
            "b1_poa": b1_poa,
            "b5_poa": b5_poa,
            "b2_poa": b2_poa,
            "horizon_steps": args.horizon_steps,
            "csi_threshold": args.csi_threshold,
        },
        index=irr.index,
    )

    metrics = metrics_summary(df)
    print("\n" + "=" * 60)
    print("  B5 BASELINE RESULTS")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:35s} : {v}")
    print("=" * 60)

    csv_path = output_dir / "b5_timeseries.csv"
    df.to_csv(csv_path)
    print(f"[INFO] Saved time series to {csv_path}")

    json_path = output_dir / "b5_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] Saved metrics to {json_path}")

    plot_path = output_dir / "b5_vs_b1_comparison.png"
    plot(df, plot_path)

    print("\n[DONE] B5 smart persistence baseline complete.")


if __name__ == "__main__":
    main()

