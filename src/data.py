"""Dataset loading: read ESC-50 metadata, map to 5 classes, load audio clips.

The ESC-50 ``meta/esc50.csv`` has columns: filename, fold, target, category,
esc10, src_file, take. We only need ``filename`` and ``category``.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from . import config


def label_for_category(category: str) -> str:
    """Map an ESC-50 category to one of our 5 class names."""
    return category if category in config.TARGET_CLASSES else "ambient"


def load_metadata(meta_csv: Path | None = None) -> pd.DataFrame:
    """Load ESC-50 metadata and add ``label`` (string) and ``target_5`` (int).

    Returns a DataFrame with at least: filename, category, label, target_5.
    """
    meta_csv = Path(meta_csv) if meta_csv else config.ESC50_META_CSV
    if not meta_csv.exists():
        raise FileNotFoundError(
            f"ESC-50 metadata not found at {meta_csv}. "
            "Run `python scripts/download_data.py` first."
        )
    df = pd.read_csv(meta_csv)
    df["label"] = df["category"].map(label_for_category)
    df["target_5"] = df["label"].map(config.LABEL_MAP)
    return df


def load_audio(
    filepath: str | Path,
    duration: float = config.CLIP_DURATION,
    sr: int = config.SAMPLE_RATE,
) -> np.ndarray:
    """Load an audio file as 16kHz mono float32, padded/trimmed to ``duration``.

    YAMNet expects a 1-D float32 array at 16kHz. Clips shorter than the target
    length are zero-padded at the end; longer clips are truncated.
    """
    audio, _ = librosa.load(str(filepath), sr=sr, mono=True)
    target_length = int(sr * duration)
    if len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))
    else:
        audio = audio[:target_length]
    return audio.astype(np.float32)


def class_distribution(df: pd.DataFrame) -> pd.Series:
    """Count clips per mapped label (handy sanity check after loading)."""
    return df["label"].value_counts()
