"""
Inspect a merged NREL training parquet and compare columns to the expected
schema from the research plan + build_nrel_parquet (B4 label, B1/B2 POA, derived features).

Requires: pyarrow (pip install pyarrow)

Usage (from repo root):
  python data_access/inspect_nrel_merged_parquet.py
  python data_access/inspect_nrel_merged_parquet.py --path data/merge_parquets/nrel_merged_2018_2021.parquet
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

# Expected columns from the "best" merge script (research-plan-aligned).
EXPECTED_COLUMNS = [
    "Datetime",
    "projection_ue_path",
    "projection_ne_path",
    "raw_ue_path",
    "raw_ne_path",
    "segmented_cdoc_path",
    "segmented_brbg_path",
    "Optimal_Angle",
    "Optimal_POA",
    "B1_Astro_Angle",
    "B1_Astro_POA",
    "POA_Horizontal",
    "GHI",
    "DNI",
    "DHI",
    "Clearsky_GHI",
    "Clearsky_DNI",
    "Clearsky_DHI",
    "CSI",
    "Diffuse_Fraction",
    "Sky_Condition",
    "Solar_Zenith",
    "Solar_Azimuth",
    "Solar_Elevation",
    "Day_of_Year",
    "Minute_of_Day",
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


def default_parquet_path() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    return repo_root / "data" / "merge_parquets" / "nrel_merged_2018_2021.parquet"


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect merged NREL parquet vs expected schema")
    parser.add_argument(
        "--path",
        type=Path,
        default=None,
        help="Path to parquet (default: <repo>/nrel_merged_2018_2021.parquet)",
    )
    args = parser.parse_args()
    path = args.path or default_parquet_path()

    if not path.is_file():
        print(f"[ERROR] File not found: {path}", file=sys.stderr)
        return 1

    try:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError:
        print("[ERROR] pyarrow is required. Install: pip install pyarrow", file=sys.stderr)
        return 1

    pf = pq.ParquetFile(path)
    schema_names = pf.schema_arrow.names
    expected_set = set(EXPECTED_COLUMNS)
    actual_set = set(schema_names)

    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)

    print("=" * 60)
    print("  NREL MERGED PARQUET INSPECTION")
    print("=" * 60)
    print(f"  Path       : {path}")
    print(f"  Rows       : {pf.metadata.num_rows:,}")
    print(f"  Columns    : {len(schema_names)}")
    print(f"  Row groups : {pf.num_row_groups}")

    if missing:
        print(f"\n  [WARN] Missing vs expected schema ({len(missing)}):")
        for c in missing:
            print(f"    - {c}")
    if extra:
        print(f"\n  [INFO] Extra columns not in expected list ({len(extra)}):")
        for c in extra:
            print(f"    + {c}")
    if not missing and not extra:
        print("\n  [OK] Column names match expected list exactly.")

    print("\n  Schema (types):")
    for field in pf.schema_arrow:
        print(f"    {field.name}: {field.type}")

    # Load columns needed for stats (full column read; OK for ~100k–1M rows)
    load_cols = [
        c
        for c in (
            "Datetime",
            "GHI",
            "Optimal_Angle",
            "Optimal_POA",
            "B1_Astro_POA",
            "POA_Horizontal",
            "Sky_Condition",
        )
        if c in actual_set
    ]
    t = pq.read_table(path, columns=load_cols)

    if "Datetime" in load_cols:
        dt_col = t.column("Datetime")
        print(f"\n  Datetime min: {pc.min(dt_col).as_py()}")
        print(f"  Datetime max: {pc.max(dt_col).as_py()}")

    print("\n  Null counts (loaded columns):")
    for name in load_cols:
        n = t.column(name).null_count
        if n:
            print(f"    {name}: {n}")

    if "Sky_Condition" in load_cols:
        vals = t.column("Sky_Condition").to_pylist()
        print("\n  Sky_Condition:")
        for k, v in Counter(vals).most_common():
            print(f"    {k!r}: {v:,}")

    if all(c in load_cols for c in ("GHI", "Optimal_Angle", "Optimal_POA", "B1_Astro_POA")):
        ghi = t.column("GHI")
        mask = pc.greater(ghi, 10.0)
        day_n = int(pc.sum(pc.cast(mask, "int64")).as_py())
        print(f"\n  Daytime rows (GHI > 10): {day_n:,} / {t.num_rows:,}")

        oa = pc.filter(t.column("Optimal_Angle"), mask)
        if len(oa) > 0:
            print("\n  Optimal_Angle (daytime):")
            print(f"    min   : {pc.min(oa).as_py()}")
            print(f"    max   : {pc.max(oa).as_py()}")
            print(f"    mean  : {pc.mean(oa).as_py():.4f}")

        opt_poa = pc.filter(t.column("Optimal_POA"), mask)
        b1_poa = pc.filter(t.column("B1_Astro_POA"), mask)
        s4 = pc.sum(opt_poa).as_py()
        s1 = pc.sum(b1_poa).as_py()
        if s1 and s1 > 0:
            print(f"\n  B4 vs B1 (sum POA, daytime): {(s4 - s1) / s1 * 100:.3f}%")

        if "POA_Horizontal" in load_cols:
            b2_poa = pc.filter(t.column("POA_Horizontal"), mask)
            s2 = pc.sum(b2_poa).as_py()
            if s1 and s1 > 0:
                print(f"  B2 vs B1 (sum POA, daytime): {(s2 - s1) / s1 * 100:.3f}%")

    print("=" * 60)
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())
