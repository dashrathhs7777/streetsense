"""Pipeline Walkthrough: trace one uploaded clip through every pipeline stage."""

import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.ui import components, loaders, theme

_STATIC_STEPS = [
    ("1", "Raw WAV", "44.1 kHz stereo", "Load audio file as-is from disk."),
    ("2", "Resample + Mono", "16 kHz, float32",
     "Downsample to 16kHz. YAMNet requires this exact rate. "
     "Convert stereo → mono by averaging channels."),
    ("3", "Pad / Trim", "80,000 samples",
     "Pad with zeros if shorter than 5s. Trim if longer. "
     "Output is always exactly 80,000 samples."),
    ("4", "YAMNet (frozen)", "~10 frames × 1024",
     "Google's pretrained audio net runs on raw audio. "
     "Produces one 1024-dim embedding per ~0.5s frame."),
    ("5", "Mean Pool", "(1024,)",
     "Average all frame embeddings → single vector. "
     "Collapses temporal dimension into one acoustic fingerprint."),
    ("6", "Dense(256)", "(256,)",
     "First trained layer. Learns which of the 1024 YAMNet features "
     "matter for your 5 classes."),
    ("7", "Dense(128)", "(128,)",
     "Second trained layer. Compresses further, builds higher-level "
     "combinations."),
    ("8", "Dense(5) softmax", "(5,) probabilities",
     "Output layer. Each number = probability the audio belongs to that "
     "class. All 5 sum to 1.0."),
]


def render() -> None:
    lstm = components.use_lstm()

    theme.page_header(
        "🔬 Pipeline Walkthrough",
        "Step-by-step: what happens to audio from the moment it enters the "
        "system to the final classification.",
    )

    uploaded = st.file_uploader(
        "Upload a WAV to trace through the pipeline",
        type=["wav"],
        label_visibility="collapsed",
    )

    if not uploaded:
        st.info("Upload a WAV file to see each step execute with real numbers from your audio.")
        st.divider()
        st.subheader("Static overview (upload a file to make it live)")
        for num, name, shape, desc in _STATIC_STEPS:
            with st.expander(f"**Step {num}: {name}** — output shape: `{shape}`"):
                st.markdown(desc)
        st.stop()

    import librosa

    from src.data import load_audio

    tmp_path = components.save_upload_to_tmp(uploaded)
    st.audio(tmp_path)
    st.divider()

    # --- Step 1: raw file ----------------------------------------------------
    with st.expander("**Step 1 — Raw Audio File**", expanded=True):
        raw_y, raw_sr = librosa.load(tmp_path, sr=None, mono=False)
        if raw_y.ndim == 1:
            raw_y = raw_y[np.newaxis, :]
        st.markdown(f"- Sample rate: **{raw_sr} Hz**")
        st.markdown(f"- Channels: **{raw_y.shape[0]}**")
        st.markdown(
            f"- Total samples: **{raw_y.shape[1]:,}** "
            f"({raw_y.shape[1] / raw_sr:.2f}s)"
        )
        st.markdown(f"- dtype: `{raw_y.dtype}`")

    # --- Step 2: resample ------------------------------------------------------
    with st.expander("**Step 2 — Resample to 16kHz Mono**", expanded=True):
        y_orig, _ = librosa.load(tmp_path, sr=config.SAMPLE_RATE, mono=True)
        st.markdown(f"- Resampled to: **{config.SAMPLE_RATE} Hz**")
        st.markdown("- Channels: **1 (mono)**")
        st.markdown(
            f"- Samples after resample: **{len(y_orig):,}** "
            f"({len(y_orig) / config.SAMPLE_RATE:.2f}s)"
        )
        step = max(1, len(y_orig) // 1500)
        t_ax = np.linspace(0, len(y_orig) / config.SAMPLE_RATE, len(y_orig))
        fig = go.Figure(
            go.Scatter(
                x=t_ax[::step], y=y_orig[::step],
                mode="lines", line=dict(color="#3b82f6", width=1),
            )
        )
        theme.style(fig, height=180, xaxis_title="Time (s)", yaxis_title="Amplitude")
        st.plotly_chart(fig, use_container_width=True)

    # --- Step 3: pad / trim -----------------------------------------------------
    with st.expander("**Step 3 — Pad / Trim to exactly 5 seconds**", expanded=True):
        audio = load_audio(tmp_path)
        target = int(config.SAMPLE_RATE * config.CLIP_DURATION)
        orig_len = len(y_orig)
        st.markdown(
            f"- Original: **{orig_len:,}** samples "
            f"({orig_len / config.SAMPLE_RATE:.2f}s)"
        )
        if orig_len < target:
            st.markdown(
                f"- Padded with **{target - orig_len:,}** zeros to reach "
                f"{target:,} samples"
            )
        else:
            st.markdown(f"- Trimmed to first **{target:,}** samples (5 seconds)")
        st.markdown(f"- Final shape: **({target:,},)** = `(80000,)` float32")
        st.markdown(f"- Value range: `[{audio.min():.3f}, {audio.max():.3f}]`")

    # --- Step 4: YAMNet ----------------------------------------------------------
    with st.expander("**Step 4 — YAMNet Feature Extraction (FROZEN)**", expanded=True):
        with st.spinner("Running YAMNet…"):
            yamnet = loaders.get_yamnet()
            scores_raw, embeddings_raw, _ = yamnet(audio)
            scores_np = scores_raw.numpy()
            embeddings_np = embeddings_raw.numpy()

        n_frames = embeddings_np.shape[0]
        st.markdown(f"- YAMNet produced **{n_frames} frames** from 5s audio")
        st.markdown("- Each frame: **1024-dimensional** embedding vector")
        st.markdown(f"- Scores shape: `{scores_np.shape}` (521 AudioSet classes, per frame)")
        st.markdown(f"- Embeddings shape: `{embeddings_np.shape}`")

        st.markdown("**Embeddings heatmap** — rows = time frames, columns = 1024 features")
        fig = go.Figure(
            go.Heatmap(
                z=embeddings_np[:, :128],  # first 128 features for readability
                colorscale="Viridis", showscale=True, colorbar=dict(len=0.5),
            )
        )
        theme.style(
            fig, height=200,
            xaxis_title="Feature (first 128 of 1024)", yaxis_title="Time frame",
        )
        st.plotly_chart(fig, use_container_width=True)

    # --- Step 5: pooling / sequencing — differs by head ----------------------------
    if lstm:
        with st.expander(
            "**Step 5 — Keep full frame sequence → (10, 1024)**", expanded=True
        ):
            st.markdown(f"- **No mean pooling** — all {n_frames} frames kept as a sequence")
            st.markdown(f"- Shape passed to LSTM: **({n_frames}, 1024)**")
            st.markdown(
                f"- Each row = one 0.5s time window. LSTM reads row 0 → row 1 → "
                f"… → row {n_frames - 1}"
            )
            st.markdown("**Frame sequence heatmap — rows = time steps, columns = features:**")
            fig = go.Figure(
                go.Heatmap(z=embeddings_np[:, :256], colorscale="Plasma", showscale=False)
            )
            theme.style(
                fig, height=260,
                xaxis_title="Feature (first 256 of 1024)",
                yaxis=dict(
                    title="Time frame",
                    tickvals=list(range(n_frames)),
                    ticktext=[f"t={i}" for i in range(n_frames)],
                ),
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        with st.expander(
            "**Step 5 — Mean Pooling across frames → (1024,)**", expanded=True
        ):
            mean_emb = np.mean(embeddings_np, axis=0)
            st.markdown(f"- Average **{n_frames} frames** → single **(1024,)** vector")
            st.markdown(
                f"- Min: `{mean_emb.min():.4f}`  Max: `{mean_emb.max():.4f}`  "
                f"Mean: `{mean_emb.mean():.4f}`"
            )
            st.markdown("**The acoustic fingerprint — reshaped to 32×32 grid:**")
            fig = go.Figure(
                go.Heatmap(z=mean_emb.reshape(32, 32), colorscale="Plasma", showscale=False)
            )
            theme.style(
                fig, height=220,
                xaxis=dict(showticklabels=False), yaxis=dict(showticklabels=False),
            )
            st.plotly_chart(fig, use_container_width=True)

    # --- Steps 6+: forward pass through the trained head -----------------------------
    step_label = (
        "Steps 6–7 — LSTM + Dense(5) forward pass"
        if lstm
        else "Steps 6–8 — Dense Head forward pass"
    )
    with st.expander(f"**{step_label}**", expanded=True):
        components.require_model(lstm)
        if lstm:
            model = loaders.get_lstm_model()
            inp = (
                embeddings_np[: config.N_FRAMES]
                .reshape(1, config.N_FRAMES, config.EMBEDDING_DIM)
                .astype(np.float32)
            )
        else:
            model = loaders.get_dense_model()
            inp = np.mean(embeddings_np, axis=0).reshape(1, -1).astype(np.float32)

        # capture intermediate activations layer by layer
        layer_outputs = []
        x = inp
        for layer in model.layers:
            x = layer(x)
            layer_outputs.append((layer.name, x.numpy().copy()))

        for lname, act in layer_outputs[:-1]:  # final softmax shown separately
            vals = act.flatten()
            active = int((vals > 0).sum())
            st.markdown(
                f"**Layer: `{lname}`** — shape `{act.shape}` — "
                f"**{active}/{len(vals)} neurons active**"
            )
            show_n = min(64, len(vals))
            fig = go.Figure(
                go.Bar(
                    x=list(range(show_n)),
                    y=vals[:show_n],
                    marker_color=[
                        theme.GREEN if v > 0 else "#ef4444" for v in vals[:show_n]
                    ],
                )
            )
            theme.style(
                fig, height=130, showlegend=False, xaxis=dict(showticklabels=False)
            )
            st.plotly_chart(fig, use_container_width=True)

        probs = layer_outputs[-1][1].flatten()
        pred_class = config.CLASS_NAMES[int(np.argmax(probs))]
        st.markdown("**Final layer: `softmax` — (5,) probabilities**")
        components.probability_rows(probs)

        st.divider()
        components.prediction_banner(pred_class)

    if Path(tmp_path).exists():
        os.unlink(tmp_path)
