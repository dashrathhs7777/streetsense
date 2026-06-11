"""YAMNet feature extraction (the frozen part of the pipeline).

YAMNet is loaded from TF Hub and used purely as a feature extractor. For each
clip we average its per-frame 1024-dim embeddings into a single vector. This is
the slow step, so results are cached to disk as .npy files and only recomputed
when missing or when ``force=True``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import load_audio, load_metadata

# Cache the loaded model so repeated calls in a notebook don't reload it.
_yamnet_model = None


def load_yamnet():
    """Load (and memoize) the frozen YAMNet model from TF Hub."""
    global _yamnet_model
    if _yamnet_model is None:
        import tensorflow_hub as hub

        _yamnet_model = hub.load(config.YAMNET_HANDLE)
    return _yamnet_model


def extract_embedding(audio: np.ndarray, yamnet_model=None) -> np.ndarray:
    """Run YAMNet on one clip and return the mean (1024,) embedding."""
    if yamnet_model is None:
        yamnet_model = load_yamnet()
    _scores, embeddings, _spectrogram = yamnet_model(audio)
    return np.mean(embeddings.numpy(), axis=0)  # shape: (1024,)


def extract_frames(audio: np.ndarray, yamnet_model=None) -> np.ndarray:
    """Run YAMNet and return the raw frame sequence (N_FRAMES, 1024).

    Unlike extract_embedding, this keeps every frame so an LSTM can learn
    temporal patterns across the clip instead of seeing a blurred average.
    """
    if yamnet_model is None:
        yamnet_model = load_yamnet()
    _scores, embeddings, _spectrogram = yamnet_model(audio)
    frames = embeddings.numpy()                # (actual_frames, 1024)

    n = config.N_FRAMES
    if len(frames) < n:                        # pad with zeros if short
        pad = np.zeros((n - len(frames), frames.shape[1]), dtype=np.float32)
        frames = np.vstack([frames, pad])
    else:
        frames = frames[:n]                    # trim if somehow longer

    return frames.astype(np.float32)          # (N_FRAMES, 1024)


def build_embedding_dataset(
    df: pd.DataFrame | None = None,
    audio_dir: Path | None = None,
    save: bool = True,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract embeddings for every clip in ``df`` and return (X, y).

    X has shape (n_clips, 1024); y has shape (n_clips,). Cached to
    ``data/X_embeddings.npy`` / ``data/y_labels.npy`` unless ``force``.
    """
    if not force and config.X_EMBEDDINGS_PATH.exists() and config.Y_LABELS_PATH.exists():
        return (
            np.load(config.X_EMBEDDINGS_PATH),
            np.load(config.Y_LABELS_PATH),
        )

    if df is None:
        df = load_metadata()
    audio_dir = Path(audio_dir) if audio_dir else config.ESC50_AUDIO_DIR
    yamnet_model = load_yamnet()

    try:
        from tqdm import tqdm

        rows = tqdm(df.itertuples(index=False), total=len(df), desc="Extracting")
    except ImportError:  # tqdm optional
        rows = df.itertuples(index=False)

    X, y = [], []
    for row in rows:
        audio = load_audio(audio_dir / row.filename)
        X.append(extract_embedding(audio, yamnet_model))
        y.append(int(row.target_5))

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    if save:
        config.ensure_dirs()
        np.save(config.X_EMBEDDINGS_PATH, X)
        np.save(config.Y_LABELS_PATH, y)

    return X, y


def build_frame_dataset(
    df: pd.DataFrame | None = None,
    audio_dir: Path | None = None,
    save: bool = True,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract raw frame sequences for every clip and return (X, y).

    X has shape (n_clips, N_FRAMES, 1024) — the full temporal sequence per clip.
    Cached to data/X_frames.npy unless force=True.
    """
    if not force and config.X_FRAMES_PATH.exists() and config.Y_LABELS_PATH.exists():
        print("Loading cached frame sequences from disk...")
        return (
            np.load(config.X_FRAMES_PATH),
            np.load(config.Y_LABELS_PATH),
        )

    if df is None:
        df = load_metadata()
    audio_dir    = Path(audio_dir) if audio_dir else config.ESC50_AUDIO_DIR
    yamnet_model = load_yamnet()

    try:
        from tqdm import tqdm
        rows = tqdm(df.itertuples(index=False), total=len(df), desc="Extracting frames")
    except ImportError:
        rows = df.itertuples(index=False)

    X, y = [], []
    for row in rows:
        audio = load_audio(audio_dir / row.filename)
        X.append(extract_frames(audio, yamnet_model))
        y.append(int(row.target_5))

    X = np.asarray(X, dtype=np.float32)   # (2000, N_FRAMES, 1024)
    y = np.asarray(y, dtype=np.int64)

    if save:
        config.ensure_dirs()
        np.save(config.X_FRAMES_PATH, X)
        np.save(config.Y_LABELS_PATH, y)
        print(f"Saved X_frames {X.shape} -> {config.X_FRAMES_PATH}")

    return X, y
