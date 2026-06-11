"""LSTM pipeline: extract frame sequences -> split -> train LSTM -> evaluate.

    python scripts/run_lstm_pipeline.py
    python scripts/run_lstm_pipeline.py --force-frames   # re-extract frame sequences

What's different from run_pipeline.py:
  - Uses build_frame_dataset()  instead of build_embedding_dataset()
  - Input shape is (N_FRAMES, 1024) instead of (1024,)
  - Uses build_lstm_model()     instead of build_model()
  - Saves to models/emergency_detector_lstm.h5
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import numpy as np
from sklearn.metrics import classification_report

from src import config
from src.data import class_distribution, load_metadata
from src.embeddings import build_frame_dataset
from src.evaluate import evaluate_model, measure_inference_time, plot_learning_curves
from src.export_tflite import export_tflite
from src.model import build_lstm_model
from src.train import save_model, split_data, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="StreetSense LSTM pipeline")
    parser.add_argument("--force-frames", action="store_true",
                        help="Re-extract frame sequences even if cached")
    args = parser.parse_args()

    config.ensure_dirs()

    # ── 1. metadata ──────────────────────────────────────────────────────────
    df = load_metadata()
    print("Class distribution:")
    print(class_distribution(df), "\n")

    # ── 2. extract frame sequences ───────────────────────────────────────────
    print("Extracting YAMNet frame sequences (10 frames × 1024 per clip)...")
    print("This takes ~15-20 min on first run, then loads from cache.\n")
    X, y = build_frame_dataset(df, force=args.force_frames)
    print(f"X shape: {X.shape}  (clips × frames × embedding_dim)")
    print(f"y shape: {y.shape}\n")

    # ── 3. split ─────────────────────────────────────────────────────────────
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}\n")

    # ── 4. build + summarise ─────────────────────────────────────────────────
    model = build_lstm_model()
    model.summary()
    print()

    # ── 5. train ─────────────────────────────────────────────────────────────
    print("Training LSTM head...")
    history = train_model(model, X_train, y_train, X_val, y_val)
    save_model(model, path=config.LSTM_MODEL_PATH)
    print(f"\nSaved -> {config.LSTM_MODEL_PATH}")

    # ── 6. learning curves ───────────────────────────────────────────────────
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(history.history["accuracy"],     label="Train")
    plt.plot(history.history["val_accuracy"], label="Validation")
    plt.title("LSTM Learning Curves")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
    out_lc = config.RESULTS_DIR / "lstm_learning_curves.png"
    plt.savefig(out_lc, dpi=150)
    print(f"Learning curves -> {out_lc}")

    # ── 7. test set evaluation ───────────────────────────────────────────────
    print("\n--- Test set evaluation (LSTM) ---")
    y_pred = np.argmax(model.predict(X_test), axis=1)
    report = classification_report(y_test, y_pred, target_names=config.CLASS_NAMES)
    print(report)
    (config.RESULTS_DIR / "lstm_classification_report.txt").write_text(report)

    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    cm   = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=config.CLASS_NAMES)
    disp.plot(xticks_rotation=45)
    plt.title("LSTM Confusion Matrix"); plt.tight_layout()
    out_cm = config.RESULTS_DIR / "lstm_confusion_matrix.png"
    plt.savefig(out_cm, dpi=150)
    print(f"Confusion matrix -> {out_cm}")

    # ── 8. inference time ────────────────────────────────────────────────────
    ms = measure_inference_time(model, X_test)
    print(f"\nMean inference time: {ms:.2f} ms/sample")

    # ── 9. compare with Dense head ───────────────────────────────────────────
    dense_report_path = config.RESULTS_DIR / "classification_report.txt"
    if dense_report_path.exists():
        print("\n--- Comparison: Dense Head vs LSTM ---")
        dense_lines = dense_report_path.read_text().splitlines()
        lstm_lines  = report.splitlines()
        dense_acc = [l for l in dense_lines if "accuracy" in l]
        lstm_acc  = [l for l in lstm_lines  if "accuracy" in l]
        if dense_acc: print(f"Dense Head: {dense_acc[0].strip()}")
        if lstm_acc:  print(f"LSTM Head:  {lstm_acc[0].strip()}")

    # ── 10. TFLite export ────────────────────────────────────────────────────
    # LSTM requires SELECT_TF_OPS for TFLite (standard LSTM ops use TensorList)
    import tensorflow as tf, tempfile
    saved_dir = Path(tempfile.mkdtemp()) / "lstm_saved"
    model.export(str(saved_dir))
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    converter._experimental_lower_tensor_list_ops = False
    tflite_model = converter.convert()
    config.LSTM_TFLITE_PATH.write_bytes(tflite_model)
    print(f"LSTM TFLite size: {len(tflite_model)/1024:.1f} KB -> {config.LSTM_TFLITE_PATH}")


if __name__ == "__main__":
    main()
