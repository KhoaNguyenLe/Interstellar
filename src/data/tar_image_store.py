"""
tar_image_store.py

Drop-in image loader for the tar-indexed parquet.
Keeps the tar open for the lifetime of the store so repeated reads don't
pay an open() cost per image. Thread-safe via a lock (safe with PyTorch
DataLoader num_workers > 0 as long as each worker instantiates its own store).

Usage
-----
    from tar_image_store import TarImageStore

    store = TarImageStore("nrel_images_2018.tar")

    # Read one image by its arcname (the value stored in the parquet column)
    img = store.load("20180101/20180101073000_Projection_UE.jpg")
    # → PIL Image, ready for transforms

    # Or load all image types for one row at once
    row = parquet_df.iloc[42]
    images = store.load_row(row)
    # → {"projection_ue": PIL Image, "projection_ne": PIL Image, ...}

    store.close()

    # Context manager form (recommended)
    with TarImageStore("nrel_images_2018.tar") as store:
        img = store.load(arcname)
"""

import tarfile
import threading
from io import BytesIO
from pathlib import Path
from typing import Dict, Optional

from PIL import Image

# Maps parquet column name → image type label used in load_row output
PARQUET_PATH_COLUMNS = {
    "projection_ue_path":  "projection_ue",
    "projection_ne_path":  "projection_ne",
    "raw_ue_path":         "raw_ue",
    "raw_ne_path":         "raw_ne",
    "segmented_cdoc_path": "segmented_cdoc",
    "segmented_brbg_path": "segmented_brbg",
}


class TarImageStore:
    """
    Lazy, thread-safe reader for images packed in a flat/structured tar archive.
    The tar stays open for the lifetime of this object; close() releases the handle.
    """

    def __init__(self, tar_path: str | Path):
        self.tar_path = Path(tar_path)
        if not self.tar_path.exists():
            raise FileNotFoundError(f"Tar archive not found: {self.tar_path}")

        self._tar  = tarfile.open(self.tar_path, "r")
        self._lock = threading.Lock()

        # Pre-build a name→member index for O(1) lookups
        # (tarfile's default getmember does a linear scan)
        self._index: Dict[str, tarfile.TarInfo] = {
            m.name: m for m in self._tar.getmembers() if m.isfile()
        }
        print(f"[TarImageStore] Opened {self.tar_path.name} — {len(self._index):,} files indexed")

    # ── Core read ─────────────────────────────────────────────────────────────
    def load(self, arcname: str) -> Image.Image:
        """
        Load a single image by its arcname.

        Parameters
        ----------
        arcname : str
            The value stored in the parquet image path column, e.g.
            "20180101/20180101073000_Projection_UE.jpg"

        Returns
        -------
        PIL.Image.Image  (RGB or RGBA depending on format)
        """
        if arcname not in self._index:
            raise KeyError(f"Image not found in tar: '{arcname}'")

        with self._lock:
            member = self._index[arcname]
            f      = self._tar.extractfile(member)
            if f is None:
                raise IOError(f"Could not extract member: {arcname}")
            data = f.read()

        img = Image.open(BytesIO(data))
        img.load()   # force decode while BytesIO is still in scope
        return img

    def load_rgb(self, arcname: str) -> Image.Image:
        """Same as load() but always returns an RGB image (no alpha channel)."""
        return self.load(arcname).convert("RGB")

    # ── Convenience: load all images for one parquet row ─────────────────────
    def load_row(
        self,
        row,
        columns: Optional[list] = None,
        as_rgb: bool = True,
    ) -> Dict[str, Image.Image]:
        """
        Load all (or a subset of) image products for a single parquet row.

        Parameters
        ----------
        row     : pandas Series — one row from the parquet DataFrame
        columns : list of parquet column names to load; default = all 6
        as_rgb  : if True, convert all images to RGB

        Returns
        -------
        dict  e.g. {"projection_ue": <PIL Image>, "raw_ue": <PIL Image>, ...}
        """
        cols = columns or list(PARQUET_PATH_COLUMNS.keys())
        out  = {}
        for col in cols:
            if col not in row.index:
                continue
            arcname = row[col]
            if not arcname or (isinstance(arcname, float)):
                continue  # NaN / missing
            img = self.load_rgb(arcname) if as_rgb else self.load(arcname)
            label = PARQUET_PATH_COLUMNS.get(col, col)
            out[label] = img
        return out

    # ── Membership check ──────────────────────────────────────────────────────
    def __contains__(self, arcname: str) -> bool:
        return arcname in self._index

    def __len__(self) -> int:
        return len(self._index)

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    def close(self):
        self._tar.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        return f"TarImageStore('{self.tar_path.name}', {len(self._index):,} files)"