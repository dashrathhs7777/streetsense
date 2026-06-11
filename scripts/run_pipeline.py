"""End-to-end pipeline: extract embeddings -> split -> train -> evaluate -> export.

Run after `download_data.py`. Embeddings are cached, so re-runs skip the slow
YAMNet extraction step.

    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --force-embeddings   # recompute embeddings
    python scripts/run_pipeline.py --no-dropout         # ablation: bare baseline
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.data import class_distribution, load_metadata  # noqa: E402
from src.embeddings import build_embedding_dataset  # noqa: E402
from src.evaluate import (  # noqa: E402
    evaluate_model,
    measure_inference_time,
    plot_learning_curves,
    yamnet_baseline_accuracy,
)
from src.export_tflite import export_tflite  # noqa: E402
from src.model import build_model  # noqa: E402
from src.train import save_model, split_data, train_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="StreetSense training pipeline")
    parser.add_argument("--force-embeddings", action="store_true")
    parser.add_argument("--no-dropout", action="store_true")
    parser.add_argument("--no-batchnorm", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()

    config.ensure_dirs()

    df = load_metadata()
    print("Class distribution:")
    print(class_distribution(df), "\n")

    if not args.skip_baseline:
        print("Measuring YAMNet baseline on sirens (no fine-tuning)...")
        baseline = yamnet_baseline_accuracy("siren", "Siren", df)
        print(f"YAMNet baseline on sirens: {baseline * 100:.0f}%\n")

    print("Extracting YAMNet embeddings (cached unless --force-embeddings)...")
    X, y = build_embedding_dataset(df, force=args.force_embeddings)
    print(f"Embeddings: X={X.shape}, y={y.shape}\n")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}\n")

    model = build_model(
        use_dropout=not args.no_dropout,
        use_batchnorm=not args.no_batchnorm,
    )
    model.summary()

    history = train_model(model, X_train, y_train, X_val, y_val)
    save_model(model)
    plot_learning_curves(history)

    print("\n--- Test set evaluation (final, honest) ---")
    evaluate_model(model, X_test, y_test)

    ms = measure_inference_time(model, X_test)
    print(f"\nMean inference time: {ms:.2f} ms")

    export_tflite(model, X_representative=X_train)


if __name__ == "__main__":
    main()
