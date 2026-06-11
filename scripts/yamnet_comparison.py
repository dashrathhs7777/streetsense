"""Compare rule-based YAMNet vs trained Dense head on the same test set.

Saves results to results/yamnet_comparison.json so the dashboard can load them.

    python scripts/yamnet_comparison.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data import load_audio, load_metadata
from src.embeddings import load_yamnet

# ── YAMNet class indices that map to each of our 5 classes ───────────────────
# Identified from the YAMNet class map CSV (521 AudioSet classes)
YAMNET_CLASS_MAP = {
    "siren": [317, 318, 319, 390, 391],          # police/ambulance/fire siren, siren, civil defense
    "car_horn": [102, 302, 312, 313, 325],        # honk, car horn, air horn, reversing beeps, train horn
    "glass_breaking": [435, 437],                 # glass, shatter
    "clock_alarm": [382, 389, 393, 394, 400],     # alarm, alarm clock, smoke detector, fire alarm, clock
    # ambient → everything else (no explicit indices needed)
}


def rule_based_predict(scores_521: np.ndarray) -> int:
    """Map YAMNet 521-class scores to our 5-class label using fixed rules.

    For each emergency class, sum the scores of its relevant YAMNet classes.
    If no emergency class clears a threshold, predict ambient.
    """
    class_scores = {}
    for cls, idxs in YAMNET_CLASS_MAP.items():
        class_scores[cls] = float(np.sum(scores_521[idxs]))

    best_cls   = max(class_scores, key=class_scores.get)
    best_score = class_scores[best_cls]

    # threshold: emergency class must beat ambient noise floor
    if best_score < 0.05:
        return config.LABEL_MAP["ambient"]
    return config.LABEL_MAP[best_cls]


def main():
    config.ensure_dirs()

    print("Loading metadata + embeddings…")
    df  = load_metadata()
    X   = np.load(config.X_EMBEDDINGS_PATH)
    y   = np.load(config.Y_LABELS_PATH)

    # Reproduce the exact same test split used during training
    indices       = np.arange(len(X))
    idx_temp, idx_test = train_test_split(
        indices, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED, stratify=y,
    )
    test_df  = df.iloc[idx_test].reset_index(drop=True)
    y_test   = y[idx_test]
    X_test   = X[idx_test]

    print(f"Test set: {len(test_df)} clips")

    # ── 1. Dense head predictions ────────────────────────────────────────────
    print("Running Dense head predictions…")
    import tensorflow as tf
    model        = tf.keras.models.load_model(str(config.KERAS_MODEL_PATH))
    dense_probs  = model.predict(X_test, verbose=0)
    dense_preds  = np.argmax(dense_probs, axis=1)

    # ── 2. Rule-based YAMNet predictions ────────────────────────────────────
    print("Running rule-based YAMNet predictions on test audio files…")
    yamnet       = load_yamnet()
    rule_preds   = []

    try:
        from tqdm import tqdm
        iter_rows = tqdm(test_df.itertuples(index=False), total=len(test_df))
    except ImportError:
        iter_rows = test_df.itertuples(index=False)

    for row in iter_rows:
        audio  = load_audio(config.ESC50_AUDIO_DIR / row.filename)
        scores, _, _ = yamnet(audio)
        mean_scores  = np.mean(scores.numpy(), axis=0)  # (521,)
        rule_preds.append(rule_based_predict(mean_scores))

    rule_preds = np.array(rule_preds)

    # ── 3. Per-class accuracy ────────────────────────────────────────────────
    results = {}
    for cls, idx in config.LABEL_MAP.items():
        mask = y_test == idx
        if mask.sum() == 0:
            continue
        rule_acc  = float((rule_preds[mask]  == y_test[mask]).mean())
        dense_acc = float((dense_preds[mask] == y_test[mask]).mean())
        results[cls] = {
            "yamnet_rule_acc":  round(rule_acc  * 100, 1),
            "dense_head_acc":   round(dense_acc * 100, 1),
            "n_samples":        int(mask.sum()),
        }
        print(f"  {cls:15s}  YAMNet rule: {rule_acc*100:.0f}%   Dense head: {dense_acc*100:.0f}%  (n={mask.sum()})")

    overall_rule  = float((rule_preds  == y_test).mean()) * 100
    overall_dense = float((dense_preds == y_test).mean()) * 100
    results["_overall"] = {
        "yamnet_rule_acc":  round(overall_rule,  1),
        "dense_head_acc":   round(overall_dense, 1),
        "n_samples":        int(len(y_test)),
    }
    print(f"\n  Overall  YAMNet rule: {overall_rule:.1f}%   Dense head: {overall_dense:.1f}%")

    out = config.RESULTS_DIR / "yamnet_comparison.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
