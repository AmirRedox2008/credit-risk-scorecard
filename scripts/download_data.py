"""Download the Home Credit Default Risk dataset from Kaggle.

Prerequisites:
    pip install kaggle
    put your kaggle.json API token in ~/.kaggle/ (chmod 600)

Usage:
    python scripts/download_data.py
"""

import sys
import zipfile
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
COMPETITION = "home-credit-default-risk"
REQUIRED = ["application_train.csv", "application_test.csv"]


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("kaggle package missing. Run: pip install kaggle")
        return 1

    already = [f for f in REQUIRED if (RAW_DIR / f).exists()]
    if len(already) == len(REQUIRED):
        print("All required files already present in", RAW_DIR)
        return 0

    api = KaggleApi()
    api.authenticate()
    print(f"Downloading competition files: {COMPETITION} -> {RAW_DIR}")
    api.competition_download_files(COMPETITION, path=RAW_DIR, quiet=False)

    archive = RAW_DIR / f"{COMPETITION}.zip"
    if archive.exists():
        print("Extracting...")
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                if name.endswith(".csv"):
                    zf.extract(name, RAW_DIR)
        archive.unlink()
    print("Done. Files in data/raw/:")
    for f in sorted(RAW_DIR.glob("*.csv")):
        print("  -", f.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
