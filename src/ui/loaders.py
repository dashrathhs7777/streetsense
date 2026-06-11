"""Cached resource loaders shared by every page of the Streamlit app.

TensorFlow imports stay inside the functions so pages that never touch a
model (e.g. the results pages) don't pay the import cost.
"""

from __future__ import annotations

import csv

import numpy as np
import streamlit as st

from src import config


@st.cache_resource(show_spinner="Loading Dense head…")
def get_dense_model():
    import tensorflow as tf

    return tf.keras.models.load_model(str(config.KERAS_MODEL_PATH))


@st.cache_resource(show_spinner="Loading LSTM head…")
def get_lstm_model():
    import tensorflow as tf

    return tf.keras.models.load_model(str(config.LSTM_MODEL_PATH))


@st.cache_resource(show_spinner="Loading YAMNet…")
def get_yamnet():
    from src.embeddings import load_yamnet

    return load_yamnet()


@st.cache_data(show_spinner="Running PCA on 2000 embeddings…")
def get_pca_embeddings():
    """Project all cached embeddings to 3D. Returns (X3, y, explained_variance)."""
    from sklearn.decomposition import PCA

    X = np.load(config.X_EMBEDDINGS_PATH)
    y = np.load(config.Y_LABELS_PATH)
    pca = PCA(n_components=3, random_state=config.RANDOM_SEED)
    return pca.fit_transform(X), y, pca.explained_variance_ratio_


@st.cache_data(show_spinner=False)
def get_yamnet_class_names() -> list[str]:
    """The 521 AudioSet display names in YAMNet's output order."""
    yamnet = get_yamnet()
    path = yamnet.class_map_path().numpy().decode("utf-8")
    with open(path, newline="") as f:
        return [row["display_name"] for row in csv.DictReader(f)]


def predict_probs(audio: np.ndarray, use_lstm: bool) -> np.ndarray:
    """Run YAMNet + the selected head on one clip. Returns (5,) probabilities."""
    yamnet = get_yamnet()
    if use_lstm:
        from src.embeddings import extract_frames

        frames = extract_frames(audio, yamnet).reshape(
            1, config.N_FRAMES, config.EMBEDDING_DIM
        )
        return get_lstm_model().predict(frames, verbose=0)[0]

    from src.embeddings import extract_embedding

    emb = extract_embedding(audio, yamnet).reshape(1, -1).astype(np.float32)
    return get_dense_model().predict(emb, verbose=0)[0]
