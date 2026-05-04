"""
download_nrel_historical.py

Parallel downloader for NREL SRRL historical data:
  - ASI-16 sky images (10-min frequency, 2017-09 to present)
  - TSI-880 sky images (10-min frequency, 2004 to present)
  - BMS meteorological data (1-min frequency, 1981 to present)
  - ASI-16 numerical data (cloud cover, sun flag, etc.)

Designed for deployment on Jetstream2 (16 cores, 60 GB RAM).
Uses joblib for parallelism across date/image downloads.

NREL MIDC endpoints (verified May 2026):
  - Images: https://midcdmz.nlr.gov/apps/imagerphoto.pl?site=SRRLASI;y=YYYY;m=MM;d=DD;hr=HH;mn=MM;sc=00;ext=1112;type=T
  - BMS data: https://midcdmz.nlr.gov/apps/data_api.pl?site=BMS&begin=YYYYMMDD&end=YYYYMMDD
  - ASI data: https://midcdmz.nlr.gov/apps/data_api.pl?site=SRRLASI&begin=YYYYMMDD&end=YYYYMMDD

Usage:
    # Download everything for 2018 (images + meteo + ASI numerical):
    python download_nrel_historical.py --start 2018-01-01 --end 2018-12-31 --n-jobs 14

    # Only ASI-16 images, all types:
    python download_nrel_historical.py --start 2018-01-01 --end 2024-12-31 --tasks images --cameras ASI --n-jobs 16

    # Only meteorological + ASI numerical data:
    python download_nrel_historical.py --start 2017-09-27 --end 2024-12-31 --tasks meteo asi-data --n-jobs 8

    # Dry run:
    python download_nrel_historical.py --start 2018-01-01 --end 2018-01-31 --dry-run

Prerequisites:
    pip install joblib requests tqdm pandas

Output structure:
    <out-dir>/
    +-- images/
    |   +-- ASI/
    |   |   +-- YYYYMMDD/
    |   |       +-- YYYYMMDD_HHMM_raw_ne.jpg
    |   |       +-- YYYYMMDD_HHMM_raw_ue.jpg
    |   |       +-- YYYYMMDD_HHMM_segmented_cdoc.jpg
    |   |       +-- YYYYMMDD_HHMM_segmented_brbg.jpg
    |   +-- TSI/
    |       +-- YYYYMMDD/
    |           +-- YYYYMMDD_HHMM_raw.jpg
    |           +-- YYYYMMDD_HHMM_cloud.jpg
    +-- meteorological/
    |   +-- YYYYMMDD.csv
    +-- asi_numerical/
        +-- YYYYMMDD.csv
"""

import argparse
import hashlib
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests
from joblib import Parallel, delayed
from tqdm import tqdm

# -- NREL MIDC base URL (redirected from nrel.gov to nlr.gov as of 2025) --
MIDC_BASE = "https://midcdmz.nlr.gov"

# -- Image endpoint --
# Parameters: site, y, m, d, hr, mn, sc, ext, type
# ASI-16 site: SRRLASI
#   type=0: Raw, normal exposure
#   type=1: Raw, normal exposure (alt)
#   type=2: Raw, normal exposure (used in gallery)
#   type=3: Raw, under exposure
#   type=4: Segmented BRBG (~16KB PNG)
#   type=5: Segmented CDOC (~130KB)
# TSI-880 site: SRRL
#   type=0: Raw sky image
#   type=1: Cloud processed image
IMAGER_PHOTO_URL = f"{MIDC_BASE}/apps/imagerphoto.pl"

# -- Data API --
DATA_API_URL = f"{MIDC_BASE}/apps/data_api.pl"

# -- ASI-16 image types to download --
ASI_IMAGE_TYPES = {
    "raw_ne":          {"type": 2, "ext": 1112},  # Raw, normal exposure
    "raw_ue":          {"type": 3, "ext": 1112},  # Raw, under exposure
    "segmented_brbg":  {"type": 4, "ext": 1112},  # BRBG cloud segmentation
    "segmented_cdoc":  {"type": 5, "ext": 1112},  # CDOC cloud segmentation
}

# -- TSI-880 image types --
TSI_IMAGE_TYPES = {
    "raw":   {"type": 0, "ext": 0},  # Raw sky image
    "cloud": {"type": 1, "ext": 0},  # Cloud processed
}

# -- Image capture times (every 10 minutes, daytime only MST) --
# ASI-16 captures from ~04:30 to ~19:20 MST depending on season.
# We generate all possible 10-min slots; missing images return tiny error responses.
IMAGE_TIMES_10MIN = [
    (h, m) for h in range(4, 20) for m in range(0, 60, 10)
]

# -- Rate limiting --
REQUEST_DELAY = 0.05  # seconds between requests per worker (be polite)
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0
REQUEST_TIMEOUT = 30

# -- Nighttime placeholder (blank image, skip these) --
BLANK_IMAGE_HASHES = {
    "604c77fd179dd033f129c4397a8095eb",  # Known blank from real-time scraper
}
# Images smaller than this are likely error pages, not real images
MIN_IMAGE_SIZE = 500  # bytes


def _set_request_delay(delay):
    global REQUEST_DELAY
    REQUEST_DELAY = delay


def _session():
    """Create a requests session."""
    s = requests.Session()
    s.headers.update({
        "User-Agent": "NREL-SRRL-Research-Downloader/1.0 (academic-research)",
    })
    return s


def _retry_get(session, url, timeout=REQUEST_TIMEOUT, stream=False):
    """GET with exponential backoff retries."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(url, timeout=timeout, stream=stream)
            resp.raise_for_status()
            return resp
        except requests.RequestException:
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(RETRY_BACKOFF ** (attempt + 1))
    return None


# ---------------------------------------------------------------------------
# ASI-16 and TSI-880 image downloads
# ---------------------------------------------------------------------------

def _build_image_url(site, year, month, day, hour, minute, img_type, ext):
    """Build the imagerphoto.pl URL for a single image."""
    return (
        f"{IMAGER_PHOTO_URL}?site={site}"
        f";y={year};m={month:02d};d={day:02d}"
        f";hr={hour:02d};mn={minute:02d};sc=00"
        f";ext={ext};type={img_type}"
    )


def download_asi_images_for_day(day_date, out_dir, image_types=None):
    """
    Download all ASI-16 images for a single day.
    Returns dict with counts: {downloaded, skipped, errors, no_image}.
    """
    if image_types is None:
        image_types = ASI_IMAGE_TYPES

    session = _session()
    date_str = day_date.strftime("%Y%m%d")
    day_dir = out_dir / "images" / "ASI" / date_str
    day_dir.mkdir(parents=True, exist_ok=True)

    # Check completion marker
    marker = day_dir / ".complete"
    if marker.exists():
        return {"downloaded": 0, "skipped": 0, "errors": 0, "status": "already_complete"}

    downloaded = 0
    skipped = 0
    errors = 0
    no_image = 0

    for hour, minute in IMAGE_TIMES_10MIN:
        for name, params in image_types.items():
            filename = f"{date_str}_{hour:02d}{minute:02d}_{name}.jpg"
            filepath = day_dir / filename

            if filepath.exists() and filepath.stat().st_size > MIN_IMAGE_SIZE:
                skipped += 1
                continue

            url = _build_image_url(
                "SRRLASI", day_date.year, day_date.month, day_date.day,
                hour, minute, params["type"], params["ext"],
            )

            try:
                resp = _retry_get(session, url)
                content = resp.content

                # Skip tiny responses (error pages) and known blanks
                if len(content) < MIN_IMAGE_SIZE:
                    no_image += 1
                    continue

                md5 = hashlib.md5(content).hexdigest()
                if md5 in BLANK_IMAGE_HASHES:
                    no_image += 1
                    continue

                with open(filepath, "wb") as f:
                    f.write(content)
                downloaded += 1

            except requests.RequestException:
                errors += 1

            time.sleep(REQUEST_DELAY)

    # Mark complete if no errors
    if errors == 0:
        marker.write_text(f"completed {datetime.now().isoformat()}\n")

    return {"downloaded": downloaded, "skipped": skipped, "errors": errors, "no_image": no_image, "status": "ok"}


def download_tsi_images_for_day(day_date, out_dir, image_types=None):
    """
    Download all TSI-880 images for a single day.
    Returns dict with counts.
    """
    if image_types is None:
        image_types = TSI_IMAGE_TYPES

    session = _session()
    date_str = day_date.strftime("%Y%m%d")
    day_dir = out_dir / "images" / "TSI" / date_str
    day_dir.mkdir(parents=True, exist_ok=True)

    marker = day_dir / ".complete"
    if marker.exists():
        return {"downloaded": 0, "skipped": 0, "errors": 0, "status": "already_complete"}

    downloaded = 0
    skipped = 0
    errors = 0
    no_image = 0

    for hour, minute in IMAGE_TIMES_10MIN:
        for name, params in image_types.items():
            filename = f"{date_str}_{hour:02d}{minute:02d}_{name}.jpg"
            filepath = day_dir / filename

            if filepath.exists() and filepath.stat().st_size > MIN_IMAGE_SIZE:
                skipped += 1
                continue

            url = _build_image_url(
                "SRRL", day_date.year, day_date.month, day_date.day,
                hour, minute, params["type"], params["ext"],
            )

            try:
                resp = _retry_get(session, url)
                content = resp.content

                if len(content) < MIN_IMAGE_SIZE:
                    no_image += 1
                    continue

                md5 = hashlib.md5(content).hexdigest()
                if md5 in BLANK_IMAGE_HASHES:
                    no_image += 1
                    continue

                with open(filepath, "wb") as f:
                    f.write(content)
                downloaded += 1

            except requests.RequestException:
                errors += 1

            time.sleep(REQUEST_DELAY)

    if errors == 0:
        marker.write_text(f"completed {datetime.now().isoformat()}\n")

    return {"downloaded": downloaded, "skipped": skipped, "errors": errors, "no_image": no_image, "status": "ok"}


# ---------------------------------------------------------------------------
# Meteorological and ASI numerical data downloads
# ---------------------------------------------------------------------------

def download_meteo_for_day(day_date, out_dir):
    """
    Download BMS meteorological data for a single day via data_api.pl.
    Returns (success, message).
    """
    session = _session()
    date_str = day_date.strftime("%Y%m%d")
    meteo_dir = out_dir / "meteorological"
    meteo_dir.mkdir(parents=True, exist_ok=True)
    filepath = meteo_dir / f"{date_str}.csv"

    if filepath.exists() and filepath.stat().st_size > 100:
        return (True, "skipped_exists")

    url = f"{DATA_API_URL}?site=BMS&begin={date_str}&end={date_str}"

    try:
        resp = _retry_get(session, url)
        content = resp.text

        if not content.strip() or len(content) < 50:
            return (False, "empty_response")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return (True, str(filepath))

    except requests.RequestException as e:
        return (False, str(e))


def download_asi_data_for_day(day_date, out_dir):
    """
    Download ASI-16 numerical data (cloud cover, sun flag, etc.) for a single day.
    Returns (success, message).
    """
    session = _session()
    date_str = day_date.strftime("%Y%m%d")
    asi_dir = out_dir / "asi_numerical"
    asi_dir.mkdir(parents=True, exist_ok=True)
    filepath = asi_dir / f"{date_str}.csv"

    if filepath.exists() and filepath.stat().st_size > 100:
        return (True, "skipped_exists")

    url = f"{DATA_API_URL}?site=SRRLASI&begin={date_str}&end={date_str}"

    try:
        resp = _retry_get(session, url)
        content = resp.text

        if not content.strip() or len(content) < 50:
            return (False, "empty_response")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return (True, str(filepath))

    except requests.RequestException as e:
        return (False, str(e))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def generate_date_range(start_date, end_date):
    """Generate list of dates from start to end (inclusive)."""
    days = (end_date - start_date).days + 1
    return [start_date + timedelta(days=i) for i in range(days)]


def run_image_download(cameras, dates, out_dir, n_jobs):
    """Download images for specified camera types across all dates."""
    # Build task list
    tasks = []
    for cam in cameras:
        for d in dates:
            if cam == "ASI":
                tasks.append(("ASI", d))
            elif cam == "TSI":
                tasks.append(("TSI", d))

    total = len(tasks)
    print(f"\n{'='*60}")
    print(f"  IMAGE DOWNLOAD")
    print(f"  Cameras: {cameras}")
    print(f"  Date range: {dates[0]} to {dates[-1]} ({len(dates)} days)")
    print(f"  Total day-camera tasks: {total}")
    print(f"  Workers: {n_jobs}")
    print(f"  Images per ASI day: up to {len(IMAGE_TIMES_10MIN) * len(ASI_IMAGE_TYPES)} files")
    print(f"  Images per TSI day: up to {len(IMAGE_TIMES_10MIN) * len(TSI_IMAGE_TYPES)} files")
    print(f"{'='*60}\n")

    def _worker(cam, d):
        if cam == "ASI":
            return (d.isoformat(), cam, download_asi_images_for_day(d, out_dir))
        else:
            return (d.isoformat(), cam, download_tsi_images_for_day(d, out_dir))

    results = Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(_worker)(cam, d)
        for cam, d in tqdm(tasks, desc="Image days")
    )

    # Summarize
    total_downloaded = 0
    total_skipped = 0
    total_errors = 0
    total_no_image = 0
    already_complete = 0

    for date_str, cam, counts in results:
        total_downloaded += counts.get("downloaded", 0)
        total_skipped += counts.get("skipped", 0)
        total_errors += counts.get("errors", 0)
        total_no_image += counts.get("no_image", 0)
        if counts.get("status") == "already_complete":
            already_complete += 1

    print(f"\n  Image download summary:")
    print(f"    New downloads: {total_downloaded}")
    print(f"    Skipped (existing): {total_skipped}")
    print(f"    Already complete days: {already_complete}")
    print(f"    No image (nighttime/missing): {total_no_image}")
    print(f"    Errors: {total_errors}")

    if total_errors > 0:
        err_log = out_dir / "image_errors.log"
        with open(err_log, "a") as f:
            for date_str, cam, counts in results:
                if counts.get("errors", 0) > 0:
                    f.write(f"{date_str} {cam}: {counts['errors']} errors\n")
        print(f"    Error log: {err_log}")


def run_meteo_download(dates, out_dir, n_jobs):
    """Download BMS meteorological data for all dates."""
    print(f"\n{'='*60}")
    print(f"  BMS METEOROLOGICAL DATA DOWNLOAD")
    print(f"  Date range: {dates[0]} to {dates[-1]} ({len(dates)} days)")
    print(f"  Workers: {n_jobs}")
    print(f"{'='*60}\n")

    results = Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(download_meteo_for_day)(d, out_dir)
        for d in tqdm(dates, desc="Meteo days")
    )

    successes = sum(1 for ok, _ in results if ok)
    failures = [(dates[i].isoformat(), msg) for i, (ok, msg) in enumerate(results) if not ok]

    print(f"\n  Meteo download summary:")
    print(f"    Successful: {successes}/{len(dates)}")
    print(f"    Failed: {len(failures)}")

    if failures:
        fail_log = out_dir / "meteo_failures.log"
        with open(fail_log, "w") as f:
            for d, msg in failures:
                f.write(f"{d}: {msg}\n")
        print(f"    Failure log: {fail_log}")


def run_asi_data_download(dates, out_dir, n_jobs):
    """Download ASI-16 numerical data for all dates."""
    print(f"\n{'='*60}")
    print(f"  ASI-16 NUMERICAL DATA DOWNLOAD")
    print(f"  Date range: {dates[0]} to {dates[-1]} ({len(dates)} days)")
    print(f"  Workers: {n_jobs}")
    print(f"{'='*60}\n")

    results = Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(download_asi_data_for_day)(d, out_dir)
        for d in tqdm(dates, desc="ASI data days")
    )

    successes = sum(1 for ok, _ in results if ok)
    failures = [(dates[i].isoformat(), msg) for i, (ok, msg) in enumerate(results) if not ok]

    print(f"\n  ASI numerical data summary:")
    print(f"    Successful: {successes}/{len(dates)}")
    print(f"    Failed: {len(failures)}")

    if failures:
        fail_log = out_dir / "asi_data_failures.log"
        with open(fail_log, "w") as f:
            for d, msg in failures:
                f.write(f"{d}: {msg}\n")
        print(f"    Failure log: {fail_log}")


def main():
    parser = argparse.ArgumentParser(
        description="Download NREL SRRL historical images and meteorological data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full download for 2018 (all data types):
  python download_nrel_historical.py --start 2018-01-01 --end 2018-12-31

  # Only ASI-16 images on 16-core Jetstream2:
  python download_nrel_historical.py --start 2018-01-01 --end 2024-12-31 \\
      --tasks images --cameras ASI --n-jobs 16

  # Only TSI-880 images:
  python download_nrel_historical.py --start 2004-01-01 --end 2024-12-31 \\
      --tasks images --cameras TSI --n-jobs 14

  # Meteo + ASI numerical data only:
  python download_nrel_historical.py --start 2017-09-27 --end 2024-12-31 \\
      --tasks meteo asi-data --n-jobs 8

  # Dry run:
  python download_nrel_historical.py --start 2018-01-01 --end 2018-01-31 --dry-run

Notes:
  - ASI-16 images available from 2017-09-27 onward
  - TSI-880 images available from 2004 onward
  - BMS meteorological data available from 1981 onward
  - Each ASI day has up to 384 images (96 timeslots x 4 types)
  - Each TSI day has up to 192 images (96 timeslots x 2 types)
  - Completed days are marked with .complete files and skipped on re-run
  - For 16-core / 60 GB RAM Jetstream2, recommended: --n-jobs 12-14
        """,
    )
    parser.add_argument("--start", required=True, type=str, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, type=str, help="End date (YYYY-MM-DD, inclusive)")
    parser.add_argument("--out-dir", type=str, default="./data/nrel_raw",
                        help="Output directory (default: ./data/nrel_raw)")
    parser.add_argument("--tasks", nargs="+", default=["images", "meteo", "asi-data"],
                        choices=["images", "meteo", "asi-data"],
                        help="Data types to download (default: all)")
    parser.add_argument("--cameras", nargs="+", default=["ASI", "TSI"],
                        choices=["ASI", "TSI"],
                        help="Camera types for image download (default: both)")
    parser.add_argument("--n-jobs", type=int, default=12,
                        help="Parallel workers (default: 12). Jetstream2 16-core: use 12-14.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show plan without downloading.")
    parser.add_argument("--request-delay", type=float, default=REQUEST_DELAY,
                        help=f"Per-request delay in seconds (default: {REQUEST_DELAY})")
    parser.add_argument("--asi-types", nargs="+", default=None,
                        choices=list(ASI_IMAGE_TYPES.keys()),
                        help="Subset of ASI image types (default: all 4)")

    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    out_dir = Path(args.out_dir).resolve()

    _set_request_delay(args.request_delay)

    dates = generate_date_range(start, end)

    # Estimate data volume
    asi_imgs_per_day = len(IMAGE_TIMES_10MIN) * len(ASI_IMAGE_TYPES)  # ~384
    tsi_imgs_per_day = len(IMAGE_TIMES_10MIN) * len(TSI_IMAGE_TYPES)  # ~192
    # Average ASI image ~110KB, TSI ~14KB
    est_asi_gb = len(dates) * asi_imgs_per_day * 110 / 1024 / 1024 if "ASI" in args.cameras else 0
    est_tsi_gb = len(dates) * tsi_imgs_per_day * 14 / 1024 / 1024 if "TSI" in args.cameras else 0

    print(f"\n{'='*60}")
    print(f"  NREL SRRL Historical Data Downloader")
    print(f"{'='*60}")
    print(f"  Start:   {start}")
    print(f"  End:     {end}")
    print(f"  Days:    {len(dates)}")
    print(f"  Tasks:   {args.tasks}")
    if "images" in args.tasks:
        print(f"  Cameras: {args.cameras}")
        print(f"  Est. ASI volume: ~{est_asi_gb:.1f} GB (raw, before nighttime filter)")
        print(f"  Est. TSI volume: ~{est_tsi_gb:.1f} GB")
    print(f"  Output:  {out_dir}")
    print(f"  Workers: {args.n_jobs}")
    print(f"{'='*60}")

    if args.dry_run:
        print("\n  [DRY RUN] No data will be downloaded.\n")
        if "images" in args.tasks:
            for cam in args.cameras:
                n = len(dates) * (asi_imgs_per_day if cam == "ASI" else tsi_imgs_per_day)
                print(f"  {cam}: up to {n:,} images across {len(dates)} days")
        if "meteo" in args.tasks:
            print(f"  Meteo: {len(dates)} daily CSV files")
        if "asi-data" in args.tasks:
            print(f"  ASI numerical: {len(dates)} daily CSV files")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    # Save run config for reproducibility
    config_log = out_dir / "download_config.log"
    with open(config_log, "a") as f:
        f.write(f"\n--- Run {datetime.now().isoformat()} ---\n")
        f.write(f"  start={start} end={end} tasks={args.tasks}\n")
        f.write(f"  cameras={args.cameras} n_jobs={args.n_jobs}\n")

    if "meteo" in args.tasks:
        run_meteo_download(dates, out_dir, min(args.n_jobs, 8))

    if "asi-data" in args.tasks:
        run_asi_data_download(dates, out_dir, min(args.n_jobs, 8))

    if "images" in args.tasks:
        run_image_download(args.cameras, dates, out_dir, args.n_jobs)

    print(f"\nAll done. Output at: {out_dir}")


if __name__ == "__main__":
    main()
