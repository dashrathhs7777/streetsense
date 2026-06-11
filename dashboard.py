"""StreetSense — Results Dashboard

Run with:
    streamlit run dashboard.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from src import config

st.set_page_config(
    page_title="StreetSense — Emergency Sound Detector",
    page_icon="🔊",
    layout="wide",
)

@st.cache_resource(show_spinner="Loading Dense Head model...")
def load_model():
    import tensorflow as tf
    return tf.keras.models.load_model(str(config.KERAS_MODEL_PATH))

@st.cache_resource(show_spinner="Loading LSTM model...")
def load_lstm_model():
    import tensorflow as tf
    return tf.keras.models.load_model(str(config.LSTM_MODEL_PATH))

@st.cache_resource(show_spinner="Loading YAMNet...")
def load_yamnet():
    from src.embeddings import load_yamnet as _load
    return _load()

CLASS_EMOJI = {
    "siren":          "🚨",
    "car_horn":       "📯",
    "glass_breaking": "💥",
    "clock_alarm":    "⏰",
    "ambient":        "🌿",
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("StreetSense")
st.sidebar.caption("Smart ambient sound detection for earphone users")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Model Results", "Experiment Comparison", "Live Prediction"],
)
st.sidebar.divider()
st.sidebar.markdown("**Dataset:** ESC-50 · 2000 clips · 5 classes")
st.sidebar.markdown("**Dense Head** · 296k params · 99.3%")
st.sidebar.markdown("**LSTM Head** · 599k params · 99.0%")
st.sidebar.markdown("**YAMNet baseline** · 89.3% (no training)")

# ═══════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.title("🔊 StreetSense — Emergency Sound Detection")
    st.markdown(
        "Transfer learning on **YAMNet** (frozen) + custom **Dense head** to detect "
        "emergency sounds for earphone users."
    )
    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test Accuracy", "99%", "+42 pp vs YAMNet baseline")
    col2.metric("YAMNet Baseline", "57%", "sirens, no fine-tuning")
    col3.metric("Inference Time", "46.6 ms", "CPU, single sample")
    col4.metric("TFLite Size", "302 KB", "INT8 quantized")

    st.divider()
    st.subheader("Pipeline")
    st.code(
        "ESC-50 audio (16kHz mono)\n"
        "  → YAMNet [FROZEN]  →  1024-dim embeddings\n"
        "  → Dense Head [TRAINED]  →  5 class probabilities\n"
        "  → TFLite export  →  on-device inference",
        language=None,
    )

    st.divider()
    st.subheader("5 Sound Classes")
    cols = st.columns(5)
    descriptions = [
        ("siren",          "Ambulance, police, fire truck"),
        ("car_horn",       "Vehicle warning sounds"),
        ("glass_breaking", "Shattered glass, break-ins"),
        ("clock_alarm",    "Alarms, timers, alerts"),
        ("ambient",        "Everything else — 1840 clips"),
    ]
    for col, (cls, desc) in zip(cols, descriptions):
        col.markdown(f"### {CLASS_EMOJI[cls]}")
        col.markdown(f"**{cls.replace('_', ' ').title()}**")
        col.caption(desc)

    st.divider()
    st.subheader("Class Distribution (Training Data)")
    fig = go.Figure(go.Bar(
        x=[c.replace("_", " ").title() for c in config.CLASS_NAMES],
        y=[40, 40, 40, 40, 1840],
        marker_color=["#ef4444", "#f97316", "#a855f7", "#3b82f6", "#22c55e"],
        text=[40, 40, 40, 40, 1840],
        textposition="outside",
    ))
    fig.update_layout(
        xaxis_title="Class", yaxis_title="Number of clips",
        plot_bgcolor="rgba(0,0,0,0)", height=350,
        yaxis=dict(range=[0, 2100]),
    )
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Model Results":
    st.title("Model Results")
    st.caption("Test set touched exactly once. Switch tabs to compare Dense Head vs LSTM.")

    tab_dense, tab_lstm, tab_compare = st.tabs(["Dense Head (best)", "LSTM Head", "Side-by-Side"])

    # ── Dense Head tab ────────────────────────────────────────────────────────
    with tab_dense:
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Accuracy",       "99.3%")
        c2.metric("Macro F1",       "0.96")
        c3.metric("Params",         "296k")
        c4.metric("Inference",      "46.6 ms")

        l, r = st.columns(2)
        with l:
            st.subheader("Confusion Matrix")
            p = config.RESULTS_DIR / "baseline" / "confusion_matrix.png"
            st.image(str(p)) if p.exists() else st.warning("Run pipeline first.")
        with r:
            st.subheader("Learning Curves")
            p = config.RESULTS_DIR / "baseline" / "learning_curves.png"
            st.image(str(p)) if p.exists() else st.warning("Run pipeline first.")

        st.divider()
        st.subheader("Per-Class Metrics")
        df_d = pd.DataFrame({
            "Class":     ["Siren 🚨","Car Horn 📯","Glass Breaking 💥","Clock Alarm ⏰","Ambient 🌿"],
            "Precision": [1.00, 1.00, 1.00, 1.00, 0.99],
            "Recall":    [1.00, 0.83, 1.00, 0.83, 1.00],
            "F1-Score":  [1.00, 0.91, 1.00, 0.91, 1.00],
        })
        st.dataframe(df_d.style.format({"Precision":"{:.2f}","Recall":"{:.2f}","F1-Score":"{:.2f}"})
                               .background_gradient(subset=["F1-Score"], cmap="RdYlGn"),
                     use_container_width=True, hide_index=True)

    # ── LSTM tab ──────────────────────────────────────────────────────────────
    with tab_lstm:
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Accuracy",       "99.0%")
        c2.metric("Macro F1",       "0.95")
        c3.metric("Params",         "599k")
        c4.metric("Inference",      "45.8 ms")
        st.caption("Architecture: LSTM(128) → Dropout(0.3) → Dense(64) → Dense(5). Reads 10 YAMNet frames in sequence.")

        l, r = st.columns(2)
        with l:
            st.subheader("Confusion Matrix")
            p = config.RESULTS_DIR / "lstm_confusion_matrix.png"
            st.image(str(p)) if p.exists() else st.warning("Run lstm pipeline first.")
        with r:
            st.subheader("Learning Curves")
            p = config.RESULTS_DIR / "lstm_learning_curves.png"
            st.image(str(p)) if p.exists() else st.warning("Run lstm pipeline first.")

        st.divider()
        st.subheader("Per-Class Metrics")
        df_l = pd.DataFrame({
            "Class":     ["Siren 🚨","Car Horn 📯","Glass Breaking 💥","Clock Alarm ⏰","Ambient 🌿"],
            "Precision": [1.00, 1.00, 0.86, 1.00, 1.00],
            "Recall":    [1.00, 0.83, 1.00, 0.83, 1.00],
            "F1-Score":  [1.00, 0.91, 0.92, 0.91, 1.00],
        })
        st.dataframe(df_l.style.format({"Precision":"{:.2f}","Recall":"{:.2f}","F1-Score":"{:.2f}"})
                               .background_gradient(subset=["F1-Score"], cmap="RdYlGn"),
                     use_container_width=True, hide_index=True)

    # ── Side-by-side tab ──────────────────────────────────────────────────────
    with tab_compare:
        st.subheader("Dense Head vs LSTM — Per-Class F1")
        classes = ["Siren", "Car Horn", "Glass Breaking", "Clock Alarm", "Ambient"]
        dense_f1 = [1.00, 0.91, 1.00, 0.91, 1.00]
        lstm_f1  = [1.00, 0.91, 0.92, 0.91, 1.00]

        fig = go.Figure()
        fig.add_trace(go.Bar(name="Dense Head", x=classes, y=dense_f1,
                             marker_color="#22c55e",
                             text=[f"{v:.2f}" for v in dense_f1], textposition="outside"))
        fig.add_trace(go.Bar(name="LSTM Head",  x=classes, y=lstm_f1,
                             marker_color="#6C63FF",
                             text=[f"{v:.2f}" for v in lstm_f1], textposition="outside"))
        fig.add_hline(y=0.80, line_dash="dash", line_color="orange",
                      annotation_text="Target 0.80")
        fig.update_layout(barmode="group",
                          yaxis=dict(range=[0,1.2], title="F1 Score"),
                          plot_bgcolor="rgba(0,0,0,0)", height=380,
                          legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, use_container_width=True)

        st.divider()
        cmp_df = pd.DataFrame({
            "Metric":     ["Architecture", "Input shape", "Sees time?", "Params", "Accuracy", "Macro F1", "Inference", "TFLite size"],
            "Dense Head": ["Dense(256)→Dense(128)→Dense(5)", "(1024,)", "No — mean pooled", "296k", "99.3%", "0.96", "46.6 ms", "302 KB"],
            "LSTM Head":  ["LSTM(128)→Dense(64)→Dense(5)",   "(10, 1024)", "Yes — full sequence", "599k", "99.0%", "0.95", "45.8 ms", "612 KB"],
        })
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)
        st.info("Both achieve ~99% accuracy. The LSTM's advantage is architectural — it understands "
                "temporal patterns. The Dense Head wins on glass_breaking (1.00 vs 0.92) because "
                "YAMNet's average fingerprint is already sufficient for that class.")


# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Experiment Comparison":
    st.title("Experiment Comparison")

    st.subheader("Accuracy by Experiment")
    exps  = ["YAMNet Rules\n(no training)", "Dense Head\nNo Dropout", "Dense Head\n+Dropout+BN", "LSTM Head"]
    accs  = [89.3, 99.3, 96.0, 99.0]
    cols  = ["#94a3b8", "#22c55e", "#f97316", "#6C63FF"]
    fig = go.Figure(go.Bar(
        x=exps, y=accs, marker_color=cols,
        text=[f"{v}%" for v in accs], textposition="outside",
    ))
    fig.add_hline(y=80, line_dash="dash", line_color="orange",
                  annotation_text="Target: 80%", annotation_position="right")
    fig.update_layout(yaxis=dict(range=[0,115], title="Test Accuracy (%)"),
                      plot_bgcolor="rgba(0,0,0,0)", height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Full Results Table")
    exp_df = pd.DataFrame({
        "Experiment":      ["YAMNet Rules", "Dense Head (best)", "Dense Head +Dropout", "LSTM Head"],
        "Architecture":    ["Rule-based",   "Dense(256,128,5)",  "Dense+Dropout+BN",    "LSTM(128)+Dense(64,5)"],
        "Input":           ["521 scores",   "(1024,)",           "(1024,)",              "(10, 1024)"],
        "Accuracy":        ["89.3%",        "99.3%",             "96.0%",                "99.0%"],
        "Glass F1":        ["1.00",         "1.00",              "0.00",                 "0.92"],
        "Macro F1":        ["—",            "0.96",              "0.69",                 "0.95"],
        "Params":          ["0",            "296k",              "297k",                 "599k"],
        "Inference ms":    ["—",            "46.6",              "44.8",                 "45.8"],
    })
    st.dataframe(exp_df, use_container_width=True, hide_index=True)

    st.divider()
    c1, c2 = st.columns(2)
    c1.info("**Why no dropout?** YAMNet embeddings are already clean features — "
            "the model doesn't overfit, so dropout removes useful signal instead of noise.")
    c2.info("**Why LSTM?** Replaces the dumb mean pool with a sequence model that learns "
            "temporal patterns across 10 frames. Same accuracy, but architecturally stronger.")

    st.divider()
    st.subheader("Transfer Learning Gap")
    fig2 = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=99,
        delta={"reference": 57, "valueformat": ".0f", "suffix": " pp gain"},
        title={"text": "Fine-tuned Accuracy (%)"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#22c55e"},
            "steps": [
                {"range": [0, 57],  "color": "#fee2e2"},
                {"range": [57, 80], "color": "#fef3c7"},
                {"range": [80, 100],"color": "#dcfce7"},
            ],
            "threshold": {"line": {"color": "#64748b", "width": 3}, "value": 57},
        },
    ))
    fig2.update_layout(height=300)
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Grey line = YAMNet out-of-box (57%). Green = fine-tuned model (99%). Gap = your contribution.")


# ═══════════════════════════════════════════════════════════════════════════════
# LIVE PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Live Prediction":
    st.title("Live Prediction")

    # ── model selector ────────────────────────────────────────────────────────
    model_choice = st.radio(
        "Classification head",
        ["Dense Head (mean pooling → 296k params)", "LSTM Head (temporal sequence → 599k params)"],
        horizontal=True,
    )
    USE_LSTM = model_choice.startswith("LSTM")

    if USE_LSTM:
        st.markdown(
            "Upload a `.wav` file → **YAMNet extracts 10 frame embeddings** → "
            "**LSTM reads temporal sequence** → result in under 50 ms."
        )
        if not config.LSTM_MODEL_PATH.exists():
            st.error("LSTM model not found at `models/emergency_detector_lstm.h5`. Run `python scripts/run_lstm_pipeline.py` first.")
            st.stop()
    else:
        st.markdown(
            "Upload a `.wav` file → **YAMNet extracts embeddings** → "
            "**Dense head classifies** → result in under 50 ms."
        )
        if not config.KERAS_MODEL_PATH.exists():
            st.error("Dense Head model not found at `models/emergency_detector.h5`. Run the pipeline first.")
            st.stop()

    uploaded = st.file_uploader("Upload a WAV file", type=["wav"])

    if uploaded:
        import tempfile, os
        import time
        from src.data import load_audio

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        st.audio(tmp_path)

        if USE_LSTM:
            from src.embeddings import extract_frames
            spinner_label = "Running YAMNet + LSTM head..."
        else:
            from src.embeddings import extract_embedding
            spinner_label = "Running YAMNet + Dense head..."

        with st.spinner(spinner_label):
            yamnet = load_yamnet()
            audio  = load_audio(tmp_path)
            t0 = time.perf_counter()
            if USE_LSTM:
                frames = extract_frames(audio, yamnet).reshape(1, config.N_FRAMES, 1024)
                probs  = load_lstm_model().predict(frames, verbose=0)[0]
            else:
                emb   = extract_embedding(audio, yamnet).reshape(1, -1).astype(np.float32)
                probs = load_model().predict(emb, verbose=0)[0]
            elapsed_ms = (time.perf_counter() - t0) * 1000

        pred_idx   = int(np.argmax(probs))
        pred_class = config.CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        st.divider()
        if pred_class != "ambient":
            st.error(f"## {CLASS_EMOJI[pred_class]} EMERGENCY DETECTED: {pred_class.replace('_', ' ').upper()}")
        else:
            st.success(f"## {CLASS_EMOJI[pred_class]} Safe — Ambient Sound")

        col1, col2, col3 = st.columns(3)
        col1.metric("Confidence", f"{confidence * 100:.1f}%")
        col2.metric("Inference time", f"{elapsed_ms:.1f} ms")
        col3.metric("Model", "LSTM" if USE_LSTM else "Dense Head")

        st.subheader("All Class Probabilities")
        prob_df = pd.DataFrame({
            "Class": [f"{CLASS_EMOJI[c]} {c.replace('_', ' ').title()}" for c in config.CLASS_NAMES],
            "Probability": probs,
        }).sort_values("Probability", ascending=True)

        fig = go.Figure(go.Bar(
            x=prob_df["Probability"],
            y=prob_df["Class"],
            orientation="h",
            marker_color=["#22c55e" if "Ambient" in c else "#ef4444" for c in prob_df["Class"]],
            text=[f"{p*100:.1f}%" for p in prob_df["Probability"]],
            textposition="outside",
        ))
        fig.update_layout(
            xaxis=dict(range=[0, 1.2], title="Probability"),
            plot_bgcolor="rgba(0,0,0,0)", height=300,
        )
        st.plotly_chart(fig, use_container_width=True)

        if USE_LSTM:
            st.caption(
                "**LSTM path:** YAMNet → 10 frame embeddings (10×1024) → "
                "LSTM reads sequence temporally → Dense(64) → softmax"
            )
        else:
            st.caption(
                "**Dense Head path:** YAMNet → mean pool 10 frames → (1024,) vector → "
                "Dense(256) → Dense(128) → softmax"
            )

        os.unlink(tmp_path)

    else:
        st.info(
            "Upload any `.wav` from `data/ESC-50/audio/` to test. "
            "File names ending in `-0.wav` are sirens, `-1.wav` car horns, "
            "`-2.wav` glass breaking, `-3.wav` clock alarms."
        )
