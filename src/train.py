"""Train/val/test splitting and the training loop with callbacks."""

from __future__ import annotations

import numpy as np

from . import config


def split_data(X: np.ndarray, y: np.ndarray):
    """Stratified 70/15/15 train/val/test split.

    First peel off the test set (15%), then split the remaining 85% into
    train and val so val ≈ 15% of the whole (0.18 * 0.85 ≈ 0.153).
    """
    from sklearn.model_selection import train_test_split

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=config.VAL_SIZE_OF_REMAINING,
        random_state=config.RANDOM_SEED,
        stratify=y_temp,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
):
    """Fit the Dense head with early stopping + LR reduction. Returns history."""
    import tensorflow as tf

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5),
    ]
    return model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
    )


def save_model(model, path=None) -> None:
    """Persist the trained Keras model to disk."""
    config.ensure_dirs()
    model.save(str(path or config.KERAS_MODEL_PATH))
