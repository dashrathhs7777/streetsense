"""Predict & Explore: upload a WAV, see waveform, spectrogram, and model output."""

import os

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.ui import components, loaders, theme


def render() -> None:
    lstm = components.use_lstm()
    model_label = "LSTM Head" if lstm else "Dense Head"

    theme.page_header(
        f"🎤 Predict & Explore — {model_label}",
        "Upload a WAV → see waveform, 3D spectrogram, YAMNet top classes, "
        "and the model output all at once.",
    )
    components.require_model(lstm)

    uploaded = st.file_uploader(
        "Drop a WAV file here", type=["wav"], label_visibility="collapsed"
    )
    if not uploaded:
        st.info(
            "Upload any `.wav` from `data/ESC-50/audio/`  ·  `*-0` = siren  ·  "
            "`*-1` = car horn  ·  `*-2` = glass  ·  `*-3` = alarm"
        )
        st.stop()

    import librosa

    from src.data import load_audio

    tmp_path = components.save_upload_to_tmp(uploaded)
    audio = load_audio(tmp_path)
    sr = config.SAMPLE_RATE
    time_arr = np.linspace(0, len(audio) / sr, len(audio))

    st.audio(tmp_path)
    st.divider()

    with st.spinner(f"Running YAMNet + {model_label}…"):
        yamnet = loaders.get_yamnet()
        scores_raw, embeddings_raw, _ = yamnet(audio)
        scores_np = scores_raw.numpy()  # (N_frames, 521)
        embeddings_np = embeddings_raw.numpy()  # (N_frames, 1024)
        mean_scores_521 = np.mean(scores_np, axis=0)

        if lstm:
            from src.embeddings import extract_frames

            frames = extract_frames(audio, yamnet).reshape(
                1, config.N_FRAMES, config.EMBEDDING_DIM
            )
            probs = loaders.get_lstm_model().predict(frames, verbose=0)[0]
        else:
            mean_emb = np.mean(embeddings_np, axis=0).reshape(1, -1).astype(np.float32)
            probs = loaders.get_dense_model().predict(mean_emb, verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    pred_class = config.CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])
    os.unlink(tmp_path)

    components.prediction_banner(pred_class, confidence)
    st.divider()

    # --- Row 1: waveform + 3D spectrogram -----------------------------------
    col_wave, col_spec = st.columns(2)
    accent = theme.CLASS_COLORS.get(pred_class, theme.PRIMARY)

    with col_wave:
        st.subheader("Waveform")
        step = max(1, len(audio) // 2000)  # downsample for plotting
        fig_w = go.Figure(
            go.Scatter(
                x=time_arr[::step],
                y=audio[::step],
                mode="lines",
                line=dict(color=accent, width=1),
                fill="tozeroy",
                fillcolor=accent + "22",
            )
        )
        theme.style(fig_w, height=250, xaxis_title="Time (s)", yaxis_title="Amplitude")
        st.plotly_chart(fig_w, use_container_width=True)

    with col_spec:
        st.subheader("3D Mel Spectrogram")
        _spectrogram_3d(audio, sr)

    st.divider()

    # --- Row 2: YAMNet top-10 + head output ---------------------------------
    col_ya, col_dh = st.columns(2)

    with col_ya:
        st.subheader("YAMNet raw top-10 classes")
        st.caption(
            "These are YAMNet's own 521-class predictions — before the "
            "classification head touches it."
        )
        class_names = loaders.get_yamnet_class_names()
        top10_idx = np.argsort(mean_scores_521)[-10:][::-1]
        top10_names = [class_names[i] for i in top10_idx]
        top10_vals = [float(mean_scores_521[i]) for i in top10_idx]

        fig_y = go.Figure(
            go.Bar(
                x=top10_vals[::-1],
                y=top10_names[::-1],
                orientation="h",
                marker_color=accent,
                text=[f"{v:.3f}" for v in top10_vals[::-1]],
                textposition="outside",
            )
        )
        theme.style(
            fig_y,
            height=320,
            xaxis=dict(range=[0, max(top10_vals) * 1.3], title="Score"),
        )
        st.plotly_chart(fig_y, use_container_width=True)

    with col_dh:
        if lstm:
            st.subheader("LSTM output — all 5 classes")
            st.caption(
                "LSTM reads all 10 frames in sequence → final hidden state → "
                "Dense(5). Learns temporal patterns."
            )
        else:
            st.subheader("Dense Head output — all 5 classes")
            st.caption(
                "Dense Head takes the mean-pooled (1024,) embedding → "
                "Dense(256) → Dense(128) → Dense(5)."
            )
        components.probability_rows(probs, highlight=pred_class)

    st.divider()

    # --- Row 3: embedding heatmap + confidence threshold --------------------
    col_emb, col_thr = st.columns(2)

    with col_emb:
        if lstm:
            st.subheader("Frame sequence fed to LSTM")
            st.caption(
                f"All {embeddings_np.shape[0]} frames (rows) × 1024 features "
                "(cols). LSTM reads left-to-right, top-to-bottom."
            )
            emb_grid = embeddings_np[:, :128]  # first 128 features for readability
        else:
            st.subheader("YAMNet embedding heatmap")
            st.caption(
                f"The mean (1024,) embedding — {embeddings_np.shape[0]} frames "
                "averaged. Each cell is one of 1024 features."
            )
            emb_grid = np.mean(embeddings_np, axis=0).reshape(32, 32)
        fig_e = go.Figure(go.Heatmap(z=emb_grid, colorscale="Viridis", showscale=False))
        theme.style(
            fig_e,
            height=220,
            xaxis=dict(showticklabels=False),
            yaxis=dict(showticklabels=False),
        )
        st.plotly_chart(fig_e, use_container_width=True)

    with col_thr:
        st.subheader("Confidence threshold")
        st.caption(
            "In a real app you'd tune this — lower = more sensitive, "
            "higher = fewer false alarms."
        )
        threshold = st.slider("Detection threshold", 0.30, 0.99, 0.50, 0.01)
        above = [
            (c, p)
            for c, p in zip(config.CLASS_NAMES, probs)
            if p >= threshold and c != "ambient"
        ]
        if above:
            for cls, prob in sorted(above, key=lambda x: x[1], reverse=True):
                st.error(
                    f"{theme.CLASS_EMOJI[cls]} **{theme.class_title(cls)}** — "
                    f"{prob * 100:.1f}% (above {threshold * 100:.0f}% threshold)"
                )
        else:
            st.success(
                f"🌿 No emergency detected above {threshold * 100:.0f}% threshold"
            )
        st.markdown(f"**Raw max score:** {confidence * 100:.1f}% ({pred_class})")


def _spectrogram_3d(audio: np.ndarray, sr: int) -> None:
    """3D mel spectrogram surface with a 2D heatmap fallback."""
    import librosa

    S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=48, hop_length=256)
    # add epsilon before log to avoid -inf for silent frames
    S_db = librosa.power_to_db(S + 1e-10, ref=float(np.max(S) + 1e-10))
    S_db = np.clip(S_db, -80, 0)  # finite range for Plotly

    try:
        t_ax = np.linspace(0, len(audio) / sr, S_db.shape[1])
        f_ax = librosa.mel_frequencies(n_mels=48, fmin=20, fmax=8000) / 1000
        fig = go.Figure(
            go.Surface(
                z=S_db, x=t_ax, y=f_ax,
                colorscale="Plasma", showscale=False, cmin=-80, cmax=0,
            )
        )
        theme.style(
            fig,
            height=280,
            margin=dict(l=0, r=0, t=0, b=0),
            scene=dict(
                xaxis=theme.scene_axis(title="Time (s)"),
                yaxis=theme.scene_axis(title="Freq (kHz)"),
                zaxis=theme.scene_axis(title="dB"),
                bgcolor=theme.BG,
                camera=dict(eye=dict(x=1.5, y=-1.5, z=0.8)),
            ),
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as exc:
        fig = go.Figure(
            go.Heatmap(z=S_db, colorscale="Plasma", zmin=-80, zmax=0, showscale=False)
        )
        theme.style(
            fig, height=280, xaxis_title="Time frames", yaxis_title="Mel bin"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"(3D render failed: {exc} — showing 2D fallback)")
