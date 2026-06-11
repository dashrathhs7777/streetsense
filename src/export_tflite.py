"""Export the trained Dense head to a quantized TFLite model for on-device use.

Default optimization (dynamic-range quantization) gets the head well under the
200KB target. A representative dataset enables full INT8 quantization if you
want the smallest possible model.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from . import config


def _make_converter(model):
    """Build a TFLiteConverter that works across Keras 2 and Keras 3.

    Keras 3 models are not reliably accepted by ``from_keras_model``; the
    supported path is to export a TF SavedModel first and convert from that.
    Falls back to ``from_keras_model`` for Keras 2 / legacy models.
    """
    import tensorflow as tf

    if hasattr(model, "export"):  # Keras 3
        saved_dir = Path(tempfile.mkdtemp()) / "streetsense_savedmodel"
        model.export(str(saved_dir))
        return tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
    return tf.lite.TFLiteConverter.from_keras_model(model)


def export_tflite(model, X_representative: np.ndarray | None = None, path=None) -> int:
    """Convert ``model`` to TFLite, write it to disk, return size in bytes.

    If ``X_representative`` is given, performs full INT8 quantization using it
    as the calibration set; otherwise uses default dynamic-range quantization.
    """
    import tensorflow as tf

    converter = _make_converter(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    if X_representative is not None:
        def representative_gen():
            for sample in X_representative[:200]:
                yield [sample.reshape(1, -1).astype(np.float32)]

        converter.representative_dataset = representative_gen

    tflite_model = converter.convert()

    config.ensure_dirs()
    out_path = path or config.TFLITE_MODEL_PATH
    with open(out_path, "wb") as f:
        f.write(tflite_model)

    size = len(tflite_model)
    print(f"Model size: {size / 1024:.1f} KB  ->  {out_path}")
    return size
