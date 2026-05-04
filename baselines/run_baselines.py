#!/usr/bin/env python3
"""
Run B4, B5, and B7 against the local 2018 bundle:

  data/merge_parquets/nrel_merged_2018_tar.parquet
  data/nrel_images_2018_128.tar

Usage (from repo root):
  python baselines/run_baselines_2018_tar.py
  python baselines/run_baselines_2018_tar.py --output-dir results/2018_tar --max-rows-b7 2000
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run B4/B5/B7 on 2018 tar-indexed NREL data.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root (default: parent of baselines/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: <repo>/results/2018_tar).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional: pass --max-rows to B4 and B5 (truncate after load).",
    )
    parser.add_argument(
        "--max-rows-b7",
        type=int,
        default=None,
        help="Optional: pass --max-rows to B7 only (image loop; use for quick tests).",
    )
    parser.add_argument(
        "--skip-b7",
        action="store_true",
        help="Run only B4 and B5 (no image tar).",
    )
    args = parser.parse_args()

    repo = args.repo_root.resolve() if args.repo_root else Path(__file__).resolve().parents[1]
    out = args.output_dir.resolve() if args.output_dir else repo / "results" / "2018_tar"
    out.mkdir(parents=True, exist_ok=True)

    parquet = repo / "data" / "merge_parquets" / "nrel_merged_2018_tar.parquet"
    tar_path = repo / "data" / "nrel_images_2018_128.tar"

    if not parquet.is_file():
        print(f"[ERROR] Parquet not found: {parquet}", file=sys.stderr)
        return 1
    if not args.skip_b7 and not tar_path.is_file():
        print(f"[ERROR] Tar not found: {tar_path}", file=sys.stderr)
        return 1

    b4 = repo / "baselines" / "b4_sensor_only_perez.py"
    b5 = repo / "baselines" / "b5_smart_persistence.py"
    b7 = repo / "baselines" / "b7_red_blue_cloud_fraction.py"
    for script in (b4, b5, b7):
        if not script.is_file():
            print(f"[ERROR] Missing baseline script: {script}", file=sys.stderr)
            return 1

    def run(cmd: list[str], label: str) -> int:
        print("\n" + "=" * 60)
        print(f"  {label}")
        print("=" * 60)
        r = subprocess.run(cmd, cwd=str(repo), env={**os.environ, "PYTHONUNBUFFERED": "1"})
        if r.returncode != 0:
            print(f"[ERROR] {label} failed with exit code {r.returncode}", file=sys.stderr)
        return r.returncode

    pq_s = str(parquet)
    common_max = []
    if args.max_rows is not None:
        common_max = ["--max-rows", str(args.max_rows)]

    rc = run(
        [sys.executable, str(b4), "--parquet", pq_s, "--output-dir", str(out), *common_max],
        "B4 (sensor-only / optimal angle vs B1)",
    )
    if rc != 0:
        return rc

    rc = run(
        [sys.executable, str(b5), "--parquet", pq_s, "--output-dir", str(out), *common_max],
        "B5 (smart persistence)",
    )
    if rc != 0:
        return rc

    if args.skip_b7:
        print("\n[INFO] Skipped B7 (--skip-b7).")
        return 0

    b7_cmd = [
        sys.executable,
        str(b7),
        "--parquet",
        pq_s,
        "--tar",
        str(tar_path),
        "--output-dir",
        str(out),
    ]
    if args.max_rows_b7 is not None:
        b7_cmd.extend(["--max-rows", str(args.max_rows_b7)])
    elif args.max_rows is not None:
        b7_cmd.extend(["--max-rows", str(args.max_rows)])

    rc = run(b7_cmd, "B7 (R/B cloud fraction; reads images from tar)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
