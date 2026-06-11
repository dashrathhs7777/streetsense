"""Audio augmentation to expand the small emergency classes.

Augmentation operates on raw waveforms (before YAMNet), so augmented clips must
be re-embedded. Background-noise overlay only runs if ``data/ambient_noise/``
contains wav files; otherwise that transform is skipped so the pipeline still
works on a fresh checkout.
"""

from __future__ import annotations

import numpy as np

from . import config


def build_augmenter():
    """Build the audiomentations Compose pipeline (noise/stretch/pitch/bg)."""
    import audiomentations as A

    transforms = [
        A.AddGaussianNoise(p=0.5),
        A.TimeStretch(min_rate=0.8, max_rate=1.2, p=0.5),
        A.PitchShift(min_semitones=-2, max_semitones=2, p=0.4),
    ]

    # Only add background-noise overlay if we actually have ambient samples.
    has_bg = config.AMBIENT_NOISE_DIR.exists() and any(
        config.AMBIENT_NOISE_DIR.glob("*.wav")
    )
    if has_bg:
        transforms.append(
            A.AddBackgroundNoise(sounds_path=str(config.AMBIENT_NOISE_DIR), p=0.5)
        )

    return A.Compose(transforms)


def augment_clip(audio: np.ndarray, n: int = 5, augmenter=None) -> list[np.ndarray]:
    """Return ``n`` augmented variants of a single clip."""
    if augmenter is None:
        augmenter = build_augmenter()
    return [
        augmenter(samples=audio, sample_rate=config.SAMPLE_RATE) for _ in range(n)
    ]
