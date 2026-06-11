"""Evaluation: YAMNet baseline, classification report, confusion matrix,
learning curves, and inference-time measurement.

The headline result is the fine-tuned model accuracy *versus* the raw YAMNet
baseline — always report both.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import load_audio, load_metadata
from .embeddings import load_yamnet


def yamnet_baseline_accuracy(
    category: str = "siren",
    yamnet_label: str = "Siren",
    df: pd.DataFrame | None = None,
) -> float:
    """Raw YAMNet accuracy on one ESC-50 category, before any fine-tuning.

    Compares YAMNet's own top prediction (over its 521 AudioSet classes)
    against the expected label name. This is Row 1 of the results table; the
    fine-tuned model must beat it.
    """
    if df is None:
        df = load_metadata()
    yamnet_model = load_yamnet()

    class_names = list(yamnet_model.class_names_v2()) if hasattr(
        yamnet_model, "class_names_v2"
    ) else _read_yamnet_class_names(yamnet_model)
    target_idx = class_names.index(yamnet_label)

    files = df[df["category"] == category]["filename"].values
    correct = 0
    for fname in files:
        audio = load_audio(config.ESC50_AUDIO_DIR / fname)
        scores, _, _ = yamnet_model(audio)
        mean_scores = np.mean(scores.numpy(), axis=0)
        if np.argmax(mean_scores) == target_idx:
            correct += 1
    return correct / len(files) if len(files) else 0.0


def _read_yamnet_class_names(yamnet_model) -> list[str]:
    """Read YAMNet's class map CSV (column 'display_name')."""
    import csv

    path = yamnet_model.class_map_path().numpy().decode("utf-8")
    with open(path) as f:
        return [row["display_name"] for row in csv.DictReader(f)]


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, save: bool = True):
    """Print + optionally save classification report and confusion matrix.

    Returns the (y_pred, report_text) tuple.
    """
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        classification_report,
        confusion_matrix,
    )
    import matplotlib.pyplot as plt

    y_pred = np.argmax(model.predict(X_test), axis=1)

    report = classification_report(y_test, y_pred, target_names=config.CLASS_NAMES)
    print(report)

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=config.CLASS_NAMES)
    disp.plot(xticks_rotation=45)
    plt.title("Confusion Matrix")
    plt.tight_layout()

    if save:
        config.ensure_dirs()
        plt.savefig(config.RESULTS_DIR / "confusion_matrix.png", dpi=150)
        (config.RESULTS_DIR / "classification_report.txt").write_text(report)

    return y_pred, report


def plot_learning_curves(history, save: bool = True):
    """Plot train vs validation accuracy across epochs."""
    import matplotlib.pyplot as plt

    plt.figure()
    plt.plot(history.history["accuracy"], label="Train")
    plt.plot(history.history["val_accuracy"], label="Validation")
    plt.title("Learning Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    if save:
        config.ensure_dirs()
        plt.savefig(config.RESULTS_DIR / "learning_curves.png", dpi=150)


def measure_inference_time(model, X: np.ndarray, n: int = 100) -> float:
    """Mean single-sample inference time in milliseconds (after warmup)."""
    sample = X[:1]
    model.predict(sample)  # warmup
    start = time.perf_counter()
    for _ in range(n):
        model.predict(sample, verbose=0)
    elapsed = time.perf_counter() - start
    return (elapsed / n) * 1000.0
