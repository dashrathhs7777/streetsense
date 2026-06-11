"""Download the ESC-50 dataset into ``data/ESC-50``.

ESC-50 is ~600MB. This clones the official repo (which bundles audio + meta)
via git. If git is unavailable, it falls back to downloading the zip.

    python scripts/download_data.py
"""

from __future__ import annotations

import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

# Make ``src`` importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402

ESC50_GIT_URL = "https://github.com/karolpiczak/ESC-50.git"
ESC50_ZIP_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"


def already_downloaded() -> bool:
    return config.ESC50_META_CSV.exists() and config.ESC50_AUDIO_DIR.exists()


def clone_with_git() -> bool:
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", ESC50_GIT_URL, str(config.ESC50_DIR)],
            check=True,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"git clone failed ({exc}); falling back to zip download.")
        return False


def download_zip() -> None:
    config.ensure_dirs()
    zip_path = config.DATA_DIR / "esc50.zip"
    print(f"Downloading {ESC50_ZIP_URL} ...")
    urllib.request.urlretrieve(ESC50_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(config.DATA_DIR)
    extracted = config.DATA_DIR / "ESC-50-master"
    if extracted.exists():
        extracted.rename(config.ESC50_DIR)
    zip_path.unlink(missing_ok=True)


def main() -> None:
    config.ensure_dirs()
    if already_downloaded():
        print(f"ESC-50 already present at {config.ESC50_DIR}")
        return
    if not clone_with_git():
        download_zip()
    if already_downloaded():
        print(f"ESC-50 ready at {config.ESC50_DIR}")
    else:
        raise SystemExit("ESC-50 download did not produce expected files.")


if __name__ == "__main__":
    main()
