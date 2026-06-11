"""Overview: project summary, headline metrics, pipeline diagram, classes."""

import plotly.graph_objects as go
import streamlit as st

from src import config
from src.ui import components, theme


def render() -> None:
    components.particle_banner()
    theme.page_header(
        "StreetSense — Emergency Sound Detection",
        "Transfer learning on a frozen YAMNet backbone + a custom classification "
        "head detects emergency sounds for earphone users.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test Accuracy", "99%", "+42 pp vs YAMNet baseline")
    c2.metric("YAMNet Baseline", "57%", "sirens, no fine-tuning", delta_color="off")
    c3.metric("Inference Time", "46.6 ms", "CPU, single sample", delta_color="off")
    c4.metric("TFLite Size", "302 KB", "INT8 quantized", delta_color="off")

    st.divider()
    st.subheader("Pipeline")
    st.code(
        "ESC-50 audio (16kHz mono)\n"
        "  → YAMNet [FROZEN]  →  1024-dim embeddings\n"
        "  → Dense / LSTM head [TRAINED]  →  5 class probabilities\n"
        "  → TFLite export  →  on-device inference",
        language=None,
    )

    st.divider()
    st.subheader("5 Sound Classes")
    descriptions = [
        ("siren", "Ambulance, police, fire truck"),
        ("car_horn", "Vehicle warning sounds"),
        ("glass_breaking", "Shattered glass, break-ins"),
        ("clock_alarm", "Alarms, timers, alerts"),
        ("ambient", "Everything else — 1840 clips"),
    ]
    for col, (cls, desc) in zip(st.columns(5), descriptions):
        col.markdown(f"### {theme.CLASS_EMOJI[cls]}")
        col.markdown(f"**{theme.class_title(cls)}**")
        col.caption(desc)

    st.divider()
    st.subheader("Class Distribution (Training Data)")
    counts = [40, 40, 40, 40, 1840]
    fig = go.Figure(
        go.Bar(
            x=[theme.class_title(c) for c in config.CLASS_NAMES],
            y=counts,
            marker_color=[theme.CLASS_COLORS[c] for c in config.CLASS_NAMES],
            text=counts,
            textposition="outside",
        )
    )
    theme.style(
        fig,
        height=350,
        xaxis_title="Class",
        yaxis=dict(title="Number of clips", range=[0, 2100]),
    )
    st.plotly_chart(fig, use_container_width=True)
