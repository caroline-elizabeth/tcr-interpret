"""Download the pinned VDJdb release and extract the flat table.

The release tag and SHA256 are pinned so the numbers reported in the README stay
reproducible. Raw data lands in data/ and is gitignored -- it is never committed.

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

# --- pinned release -----------------------------------------------------------
# VDJdb release 2026-11-06. The checksum below was taken from the SHA256SUMS
# asset published alongside this release and verified against the download.
RELEASE_TAG = "2026-11-06"
ASSET_NAME = f"vdjdb-{RELEASE_TAG}.zip"
ASSET_URL = (
    "https://github.com/antigenomics/vdjdb-db/releases/download/"
    f"{RELEASE_TAG}/{ASSET_NAME}"
)
ASSET_SHA256 = "dbafcd6e05911703a835026853845e08f8efd3324e9012842cbc0d6910ed7860"

# The flat, pre-joined table inside the archive. Note that this release does NOT
# ship the classic flat `vdjdb.slim.txt`; it is a normalised multi-table layout
# plus this pre-joined parquet. Column names are snake_case, not dot-separated.
MEMBER = f"vdjdb-{RELEASE_TAG}/vdjdb.parquet"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ZIP_PATH = DATA_DIR / ASSET_NAME
PARQUET_PATH = DATA_DIR / "vdjdb.parquet"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if ZIP_PATH.exists() and sha256(ZIP_PATH) == ASSET_SHA256:
        print(f"[ok] {ASSET_NAME} already present and checksum matches")
    else:
        print(f"[..] downloading {ASSET_URL}")
        print("     (~162 MB, this takes a minute)")
        urllib.request.urlretrieve(ASSET_URL, ZIP_PATH)

        got = sha256(ZIP_PATH)
        if got != ASSET_SHA256:
            raise SystemExit(
                "SHA256 mismatch -- refusing to continue.\n"
                f"  expected: {ASSET_SHA256}\n"
                f"  got:      {got}\n"
                "The pinned release may have been re-cut upstream. Do not work "
                "around this; the reported numbers assume the pinned bytes."
            )
        print(f"[ok] checksum verified: {got}")

    print(f"[..] extracting {MEMBER}")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        names = zf.namelist()
        if MEMBER not in names:
            raise SystemExit(
                f"Expected member {MEMBER!r} not found in archive.\n"
                f"Archive contains: {names}\n"
                "The release layout has changed; stop and re-check the schema."
            )
        with zf.open(MEMBER) as src, open(PARQUET_PATH, "wb") as dst:
            dst.write(src.read())

    size_mb = PARQUET_PATH.stat().st_size / 1e6
    print(f"[ok] wrote {PARQUET_PATH} ({size_mb:.1f} MB)")
    print("\nNext: python scripts/build_dataset.py")


if __name__ == "__main__":
    sys.exit(download())
