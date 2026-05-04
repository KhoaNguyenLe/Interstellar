"""
download_nrel_historical.py

Parallel downloader for NREL SRRL historical data:
  - ASI-16 sky images (10-min frequency, 2017-09 to present)
  - TSI-880 sky images (10-min frequency, historical archive)
  - BMS meteorological data (1-min frequency, 1981 to present)

Designed for deployment on Jetstream2 (16 cores, 60 GB RAM).
Uses joblib for parallelism across date/image downloads.

Usage:
    python download_nrel_historical.py --start 2018-01-01 --end 2024-12-31 --out-dir ./data/nrel_raw
    python download_nrel_historical.py --start 2018-01-01 --end 2018-12-31 --tasks images meteo --n-jobs 16
    python download_nrel_historical.py --start 2018-01-01 --end 2018-12-31 --cameras ASI TSI --n-jobs 12

Prerequisites:
    pip install joblib requests beautifulsoup4 tqdm pandas

Output structure:
    <out-dir>/
    ├── images/
    │   ├── ASI/
    │   │   └── YYYYMMDD/
    │   │       └── <image_filename>.jpg
    │   └── TSI/
    │       └── YYYYMMDD/
    │           └── <image_filename>.jpg
    └── meteorological/
        └── YYYYMMDD.csv
"""

import argparse
import hashlib
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from joblib import Parallel, delayed
from tqdm import tqdm

# -- NREL MIDC endpoints --
MIDC_BASE = "https://midcdmz.nrel.gov"
BMS_DATA_API = f"{MIDC_BASE}/apps/data_api.pl"
IMAGE_GALLERY_URL = f"{MIDC_BASE}/apps/imagergallery.pl"

# The ASI-16 image gallery serves a page per day listing image links.
# We parse that page to discover individual image URLs.
# TSI-880 follows the same gallery structure with type=TSI.
CAMERA_TYPES = {
    "ASI": "ASI",   # EKO ASI-16 All Sky Imager
    "TSI": "TSI",   # YES TSI-880 Total Sky Imager
}

# BMS site identifier
BMS_SITE = "BMS"

# Rate limiting: be polite to NREL servers
REQUEST_DELAY = 0.1  # seconds between requests per worker
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0  # exponential backoff base (seconds)
REQUEST_TIMEOUT = 30  # seconds

# Nighttime placeholder hash (skip these)
BLANK_IMAGE_MD5 = "604c77fd179dd033f129c4397a8095eb"


def _session():
    """Create a requests session with retry headers."""
    s = requests.Session()
    s.headers.update({
        "User-Agent": "NREL-SRRL-Research-Downloader/1.0 (academic research)",
    })
    return s


def _retry_get(session, url, timeout=REQUEST_TIMEOUT, stream=False):
    """GET with exponential backoff retries."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(url, timeout=timeout, stream=stream)
            resp.raise_for_status()
            return resp
        except (requests.RequestException, requests.HTTPError) as e:
            if attempt == MAX_RETRIES - 1:
                raise
            wait = RETRY_BACKOFF ** (attempt + 1)
            time.sleep(wait)
    return None


# ---------------------------------------------------------------------------
# Image gallery scraping
# ---------------------------------------------------------------------------

def discover_image_urls_for_day(camera_type, day_date, session=None):
    """
    Scrape the NREL MIDC image gallery page for a given day and camera type.
    Returns a list of absolute image URLs found on the page.

    The gallery page URL pattern:
        https://midcdmz.nrel.gov/apps/imagergallery.pl?site=SRRL&type=ASI&date=YYYYMMDD
    """
    if session is None:
        session = _session()

    date_str = day_date.strftime("%Y%m%d")
    gallery_url = (
        f"{IMAGE_GALLERY_URL}?site=SRRL&type={camera_type}&date={date_str}"
    )

    try:
        resp = _retry_get(session, gallery_url)
    except requests.RequestException:
        return []

    # Parse image URLs from HTML response.
    # NREL gallery pages typically contain <img> or <a> tags with links to
    # full-resolution images. We look for common patterns:
    #   - href=".../*.jpg"
    #   - src=".../*.jpg" or src=".../*.png"
    html = resp.text

    # Try BeautifulSoup if available, fall back to regex
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")

        image_urls = set()
        # Look for links to images
        for tag in soup.find_all("a", href=True):
            href = tag["href"]
            if _is_image_url(href):
                image_urls.add(_make_absolute(href))

        # Also check img src attributes for full-res links
        for tag in soup.find_all("img", src=True):
            src = tag["src"]
            if _is_image_url(src) and "thumb" not in src.lower():
                image_urls.add(_make_absolute(src))

    except ImportError:
        # Regex fallback
        pattern = r'(?:href|src)=["\']([^"\']*\.(?:jpg|jpeg|png))["\']'
        matches = re.findall(pattern, html, re.IGNORECASE)
        image_urls = set()
        for m in matches:
            if "thumb" not in m.lower():
                image_urls.add(_make_absolute(m))

    return sorted(image_urls)


def _is_image_url(url):
    """Check if URL points to an image file."""
    lower = url.lower()
    return any(lower.endswith(ext) for ext in (".jpg", ".jpeg", ".png"))


def _make_absolute(url):
    """Convert relative URL to absolute."""
    if url.startswith("http"):
        return url
    if url.startswith("//"):
        return "https:" + url
    if url.startswith("/"):
        return MIDC_BASE + url
    return MIDC_BASE + "/" + url


# ---------------------------------------------------------------------------
# Image download
# ---------------------------------------------------------------------------

def download_images_for_day(camera_type, day_date, out_dir, session=None):
    """
    Download all images for a given camera type and date.
    Returns (n_downloaded, n_skipped, n_errors).
    """
    if session is None:
        session = _session()

    date_str = day_date.strftime("%Y%m%d")
    day_dir = out_dir / "images" / camera_type / date_str
    day_dir.mkdir(parents=True, exist_ok=True)

    # Check if day already fully downloaded (marker file)
    marker = day_dir / ".complete"
    if marker.exists():
        return (0, 0, 0, "skipped_complete")

    image_urls = discover_image_urls_for_day(camera_type, day_date, session)

    if not image_urls:
        return (0, 0, 0, "no_images")

    downloaded = 0
    skipped = 0
    errors = 0

    for url in image_urls:
        filename = url.split("/")[-1].split("?")[0]
        filepath = day_dir / filename

        if filepath.exists():
            skipped += 1
            continue

        try:
            resp = _retry_get(session, url, stream=True)
            content = resp.content

            # Skip blank/nighttime placeholder images
            md5 = hashlib.md5(content).hexdigest()
            if md5 == BLANK_IMAGE_MD5:
                skipped += 1
                continue

            with open(filepath, "wb") as f:
                f.write(content)
            downloaded += 1

        except Exception:
            errors += 1

        time.sleep(REQUEST_DELAY)

    # Mark day as complete if no errors
    if errors == 0 and downloaded + skipped > 0:
        marker.write_text(f"completed {datetime.now().isoformat()}\n")

    return (downloaded, skipped, errors, "ok")


def download_images_worker(camera_type, day_date, out_dir):
    """Worker function for joblib -- creates its own session."""
    session = _session()
    return (
        day_date.isoformat(),
        camera_type,
        download_images_for_day(camera_type, day_date, out_dir, session),
    )


# ---------------------------------------------------------------------------
# Meteorological data download
# ---------------------------------------------------------------------------

def download_meteo_for_day(day_date, out_dir, session=None):
    """
    Download BMS meteorological data for a single day.
    Returns (success: bool, filepath or error message).
    """
    if session is None:
        session = _session()

    date_str = day_date.strftime("%Y%m%d")
    meteo_dir = out_dir / "meteorological"
    meteo_dir.mkdir(parents=True, exist_ok=True)

    filepath = meteo_dir / f"{date_str}.csv"

    if filepath.exists() and filepath.stat().st_size > 100:
        return (True, "skipped_exists")

    begin = day_date.strftime("%Y%m%d")
    end = day_date.strftime("%Y%m%d")
    api_url = f"{BMS_DATA_API}?site={BMS_SITE}&begin={begin}&end={end}"

    try:
        resp = _retry_get(session, api_url)
        content = resp.text

        # Validate: should contain CSV headers
        if not content.strip() or len(content) < 50:
            return (False, "empty_response")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        return (True, str(filepath))

    except Exception as e:
        return (False, str(e))


def download_meteo_worker(day_date, out_dir):
    """Worker function for joblib."""
    session = _session()
    time.sleep(REQUEST_DELAY)
    return (day_date.isoformat(), download_meteo_for_day(day_date, out_dir, session))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def generate_date_range(start_date, end_date):
    """Generate list of dates from start to end (inclusive)."""
    days = (end_date - start_date).days + 1
    return [start_date + timedelta(days=i) for i in range(days)]


def run_image_download(cameras, dates, out_dir, n_jobs):
    """Download images for all camera types and dates in parallel."""
    # Build task list: (camera, date) pairs
    tasks = [(cam, d) for cam in cameras for d in dates]
    total = len(tasks)

    print(f"\n{'='*60}")
    print(f"  IMAGE DOWNLOAD")
    print(f"  Cameras: {cameras}")
    print(f"  Date range: {dates[0]} to {dates[-1]} ({len(dates)} days)")
    print(f"  Total tasks: {total}")
    print(f"  Workers: {n_jobs}")
    print(f"{'='*60}\n")

    results = Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(download_images_worker)(cam, d, out_dir)
        for cam, d in tqdm(tasks, desc="Downloading images")
    )

    # Summarize
    total_downloaded = 0
    total_skipped = 0
    total_errors = 0
    no_image_days = 0

    for date_str, cam, (dl, sk, er, status) in results:
        total_downloaded += dl
        total_skipped += sk
        total_errors += er
        if status == "no_images":
            no_image_days += 1

    print(f"\n  Image download complete:")
    print(f"    Downloaded: {total_downloaded}")
    print(f"    Skipped (existing): {total_skipped}")
    print(f"    Errors: {total_errors}")
    print(f"    Days with no images: {no_image_days}")


def run_meteo_download(dates, out_dir, n_jobs):
    """Download meteorological data for all dates in parallel."""
    print(f"\n{'='*60}")
    print(f"  METEOROLOGICAL DATA DOWNLOAD")
    print(f"  Date range: {dates[0]} to {dates[-1]} ({len(dates)} days)")
    print(f"  Workers: {n_jobs}")
    print(f"{'='*60}\n")

    results = Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(download_meteo_worker)(d, out_dir)
        for d in tqdm(dates, desc="Downloading meteo data")
    )

    successes = sum(1 for _, (ok, _) in results if ok)
    failures = [(d, msg) for d, (ok, msg) in results if not ok]

    print(f"\n  Meteo download complete:")
    print(f"    Successful: {successes}/{len(dates)}")
    print(f"    Failed: {len(failures)}")

    if failures:
        fail_log = out_dir / "meteo_failures.log"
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
  # Download everything (ASI + TSI images + meteo) for 2018:
  python download_nrel_historical.py --start 2018-01-01 --end 2018-12-31

  # Only ASI-16 images, 16 parallel workers:
  python download_nrel_historical.py --start 2018-01-01 --end 2024-12-31 --tasks images --cameras ASI --n-jobs 16

  # Only meteorological data:
  python download_nrel_historical.py --start 2017-09-27 --end 2024-12-31 --tasks meteo --n-jobs 8

  # Dry run (just show what would be downloaded):
  python download_nrel_historical.py --start 2018-01-01 --end 2018-01-31 --dry-run
        """,
    )
    parser.add_argument(
        "--start", required=True, type=str,
        help="Start date (YYYY-MM-DD). ASI-16 available from 2017-09-27.",
    )
    parser.add_argument(
        "--end", required=True, type=str,
        help="End date (YYYY-MM-DD, inclusive).",
    )
    parser.add_argument(
        "--out-dir", type=str, default="./data/nrel_raw",
        help="Output directory (default: ./data/nrel_raw).",
    )
    parser.add_argument(
        "--tasks", nargs="+", default=["images", "meteo"],
        choices=["images", "meteo"],
        help="Which data to download (default: both).",
    )
    parser.add_argument(
        "--cameras", nargs="+", default=["ASI", "TSI"],
        choices=["ASI", "TSI"],
        help="Camera types to download (default: both ASI and TSI).",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=12,
        help="Number of parallel workers (default: 12). For 16-core Jetstream2, use 12-16.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be downloaded without actually downloading.",
    )
    parser.add_argument(
        "--request-delay", type=float, default=REQUEST_DELAY,
        help=f"Delay between requests per worker in seconds (default: {REQUEST_DELAY}).",
    )

    args = parser.parse_args()

    # Parse dates
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    out_dir = Path(args.out_dir).resolve()

    global REQUEST_DELAY
    REQUEST_DELAY = args.request_delay

    dates = generate_date_range(start, end)

    print(f"\nNREL SRRL Historical Data Downloader")
    print(f"  Start: {start}")
    print(f"  End:   {end}")
    print(f"  Days:  {len(dates)}")
    print(f"  Tasks: {args.tasks}")
    if "images" in args.tasks:
        print(f"  Cameras: {args.cameras}")
    print(f"  Output: {out_dir}")
    print(f"  Workers: {args.n_jobs}")
    print(f"  Request delay: {REQUEST_DELAY}s")

    if args.dry_run:
        print("\n  [DRY RUN] No data will be downloaded.")
        if "images" in args.tasks:
            n_img_tasks = len(args.cameras) * len(dates)
            print(f"  Would download images for {n_img_tasks} camera-day combinations.")
        if "meteo" in args.tasks:
            print(f"  Would download meteo data for {len(dates)} days.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    if "images" in args.tasks:
        run_image_download(args.cameras, dates, out_dir, args.n_jobs)

    if "meteo" in args.tasks:
        run_meteo_download(dates, out_dir, args.n_jobs)

    print(f"\nDone. Output at: {out_dir}")


if __name__ == "__main__":
    main()
