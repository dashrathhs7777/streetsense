"""Classification heads that sit on top of frozen YAMNet embeddings.

Two architectures:
  build_model()      — original Dense head.  Input: (1024,)           ~296k params
  build_lstm_model() — LSTM head.            Input: (N_FRAMES, 1024)  ~590k params

The LSTM head reads the full frame sequence instead of a pre-averaged vector,
letting it learn temporal patterns (siren sweep, alarm pulse, glass decay).
"""

from __future__ import annotations

from . import config


def build_model(
    input_dim: int = config.EMBEDDING_DIM,
    num_classes: int = config.NUM_CLASSES,
    learning_rate: float = config.LEARNING_RATE,
    use_dropout: bool = True,
    use_batchnorm: bool = True,
):
    """Build and compile the Dense classification head.

    ``use_dropout`` / ``use_batchnorm`` are toggles so the Week-3 ablation
    experiments (baseline vs +dropout) can reuse this one builder.
    """
    import tensorflow as tf

    layers = [tf.keras.layers.Input(shape=(input_dim,))]
    layers.append(tf.keras.layers.Dense(256, activation="relu"))
    if use_batchnorm:
        layers.append(tf.keras.layers.BatchNormalization())
    if use_dropout:
        layers.append(tf.keras.layers.Dropout(0.3))
    layers.append(tf.keras.layers.Dense(128, activation="relu"))
    if use_dropout:
        layers.append(tf.keras.layers.Dropout(0.2))
    layers.append(tf.keras.layers.Dense(num_classes, activation="softmax"))

    model = tf.keras.Sequential(layers)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_lstm_model(
    n_frames: int = None,
    embedding_dim: int = config.EMBEDDING_DIM,
    num_classes: int = config.NUM_CLASSES,
    learning_rate: float = config.LEARNING_RATE,
):
    """LSTM classification head over YAMNet frame sequences.

    Replaces mean-pooling + Dense head with an LSTM that reads each of the
    N_FRAMES embeddings in order. The LSTM hidden state after the last frame
    is a learned summary that captures temporal patterns mean-pooling destroys.

    Architecture:
        Input  (N_FRAMES, 1024)
        LSTM   (128)              — reads 10 frames, outputs final hidden state
        Dropout(0.3)
        Dense  (64, relu)
        Dense  (5, softmax)

    Trainable params: ~590k  (vs ~296k for the Dense head)
    """
    import tensorflow as tf

    if n_frames is None:
        n_frames = config.N_FRAMES

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_frames, embedding_dim)),
        tf.keras.layers.LSTM(128),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
