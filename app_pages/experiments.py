"""Experiment Comparison: all training experiments side by side."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui import theme


def render() -> None:
    theme.page_header(
        "🧪 Experiment Comparison",
        "Every configuration trained during the sprint, compared on the same "
        "test split.",
    )

    st.subheader("Accuracy by Experiment")
    exps = [
        "YAMNet Rules\n(no training)",
        "Dense Head\nNo Dropout",
        "Dense Head\n+Dropout+BN",
        "LSTM Head",
    ]
    accs = [89.3, 99.3, 96.0, 99.0]
    colors = [theme.SLATE, theme.GREEN, theme.ORANGE, theme.PRIMARY]
    fig = go.Figure(
        go.Bar(
            x=exps, y=accs, marker_color=colors,
            text=[f"{v}%" for v in accs], textposition="outside",
        )
    )
    fig.add_hline(
        y=80, line_dash="dash", line_color="orange",
        annotation_text="Target: 80%", annotation_position="right",
    )
    theme.style(fig, height=380, yaxis=dict(range=[0, 115], title="Test Accuracy (%)"))
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Full Results Table")
    exp_df = pd.DataFrame(
        {
            "Experiment": ["YAMNet Rules", "Dense Head (best)", "Dense Head +Dropout", "LSTM Head"],
            "Architecture": ["Rule-based", "Dense(256,128,5)", "Dense+Dropout+BN", "LSTM(128)+Dense(64,5)"],
            "Input": ["521 scores", "(1024,)", "(1024,)", "(10, 1024)"],
            "Accuracy": ["89.3%", "99.3%", "96.0%", "99.0%"],
            "Glass F1": ["1.00", "1.00", "0.00", "0.92"],
            "Macro F1": ["—", "0.96", "0.69", "0.95"],
            "Params": ["0", "296k", "297k", "599k"],
            "Inference ms": ["—", "46.6", "44.8", "45.8"],
        }
    )
    st.dataframe(exp_df, use_container_width=True, hide_index=True)

    st.divider()
    c1, c2 = st.columns(2)
    c1.info(
        "**Why no dropout?** YAMNet embeddings are already clean features — "
        "the model doesn't overfit, so dropout removes useful signal instead of noise."
    )
    c2.info(
        "**Why LSTM?** Replaces the dumb mean pool with a sequence model that "
        "learns temporal patterns across 10 frames. Same accuracy, but "
        "architecturally stronger."
    )

    st.divider()
    st.subheader("Transfer Learning Gap")
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=99,
            delta={"reference": 57, "valueformat": ".0f", "suffix": " pp gain"},
            title={"text": "Fine-tuned Accuracy (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": theme.GREEN},
                "steps": [
                    {"range": [0, 57], "color": "#fee2e2"},
                    {"range": [57, 80], "color": "#fef3c7"},
                    {"range": [80, 100], "color": "#dcfce7"},
                ],
                "threshold": {
                    "line": {"color": "#64748b", "width": 3},
                    "value": 57,
                },
            },
        )
    )
    theme.style(gauge, height=300)
    st.plotly_chart(gauge, use_container_width=True)
    st.caption(
        "Grey line = YAMNet out-of-box (57%). Green = fine-tuned model (99%). "
        "Gap = your contribution."
    )
