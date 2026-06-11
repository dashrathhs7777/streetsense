"""DSP shared by every real-time consumer (Streamlit page, web API).

The trained heads only saw full-loudness 5s ESC-50 clips, so raw mic audio
must be reshaped to that distribution before YAMNet sees it:

1. peak-normalize to 0.9 (recovers training loudness — gain is linear), then
2. noise-gate 25ms blocks below 8% of the loudest block (recovers the
   event-surrounded-by-near-silence structure of ESC-50 clips).
"""

from __future__ import annotations

import numpy as np

from . import config

# RMS below this = silence; don't wake the model at all (VAD gating)
SILENCE_RMS = 0.004


def prepare_buffer(buf: np.ndarray) -> np.ndarray:
    """Normalize + noise-gate a mic buffer to match the training distribution."""
    buf = buf / (np.abs(buf).max() + 1e-9) * 0.9
    n_block = config.SAMPLE_RATE // 40  # 25 ms blocks
    n_blocks = len(buf) // n_block
    blocks = buf[: n_blocks * n_block].reshape(n_blocks, n_block).copy()
    block_rms = np.sqrt(np.mean(blocks**2, axis=1))
    blocks[block_rms < 0.08 * block_rms.max()] = 0.0
    out = buf.copy()
    out[: n_blocks * n_block] = blocks.reshape(-1)
    return out.astype(np.float32)
