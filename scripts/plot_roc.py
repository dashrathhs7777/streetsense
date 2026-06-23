"""Generate ROC curves for Dense head and LSTM models.

Loads cached embeddings/frames, reuses the same deterministic split as
training, then plots one-vs-rest ROC curves for every class.

    python scripts/plot_roc.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import tensorflow as tf

from src import config
from src.train import split_data

CLASS_NAMES = config.CLASS_NAMES   # ['ambient','car_horn','clock_alarm','glass_breaking','siren']
NUM_CLASSES = config.NUM_CLASSES   # 5
COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]


def get_test_probs_dense():
    X = np.load(config.X_EMBEDDINGS_PATH)
    y = np.load(config.Y_LABELS_PATH)
    _, _, X_test, _, _, y_test = split_data(X, y)
    model = tf.keras.models.load_model(str(config.KERAS_MODEL_PATH))
    y_prob = model.predict(X_test, verbose=0)
    return y_test, y_prob


def get_test_probs_lstm():
    X = np.load(config.X_FRAMES_PATH)
    y = np.load(config.Y_LABELS_PATH)
    _, _, X_test, _, _, y_test = split_data(X, y)
    model = tf.keras.models.load_model(str(config.LSTM_MODEL_PATH))
    y_prob = model.predict(X_test, verbose=0)
    return y_test, y_prob


def plot_roc(ax, y_test, y_prob, title: str) -> None:
    y_bin = label_binarize(y_test, classes=list(range(NUM_CLASSES)))

    # per-class curves
    for i, cls in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=COLORS[i], lw=1.8,
                label=f"{cls}  (AUC = {roc_auc:.3f})")

    # macro-average
    all_fpr = np.unique(np.concatenate([
        roc_curve(y_bin[:, i], y_prob[:, i])[0] for i in range(NUM_CLASSES)
    ]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(NUM_CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= NUM_CLASSES
    macro_auc = auc(all_fpr, mean_tpr)
    ax.plot(all_fpr, mean_tpr, color="black", lw=2.5, linestyle="--",
            label=f"Macro avg  (AUC = {macro_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k:", lw=1, alpha=0.5)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)


def main() -> None:
    config.ensure_dirs()

    print("Loading Dense head model + test split...")
    y_test_d, y_prob_d = get_test_probs_dense()
    print("Loading LSTM model + test split...")
    y_test_l, y_prob_l = get_test_probs_lstm()

    fig = plt.figure(figsize=(16, 7))
    fig.suptitle("ROC Curves — One-vs-Rest (StreetSense)", fontsize=15, fontweight="bold", y=1.01)
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    ax1 = fig.add_subplot(gs[0])
    plot_roc(ax1, y_test_d, y_prob_d, "Dense Head (YAMNet + MLP)")

    ax2 = fig.add_subplot(gs[1])
    plot_roc(ax2, y_test_l, y_prob_l, "LSTM Head (YAMNet + LSTM)")

    out = config.RESULTS_DIR / "roc_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved -> {out}")

    # also individual files
    for (y_test, y_prob, name, fname) in [
        (y_test_d, y_prob_d, "Dense Head (YAMNet + MLP)", "roc_dense.png"),
        (y_test_l, y_prob_l, "LSTM Head (YAMNet + LSTM)",  "roc_lstm.png"),
    ]:
        fig2, ax = plt.subplots(figsize=(8, 7))
        plot_roc(ax, y_test, y_prob, name)
        out2 = config.RESULTS_DIR / fname
        fig2.savefig(out2, dpi=150, bbox_inches="tight")
        print(f"Saved -> {out2}")
        plt.close(fig2)

    plt.close(fig)
    print("\nDone.")


if __name__ == "__main__":
    main()
