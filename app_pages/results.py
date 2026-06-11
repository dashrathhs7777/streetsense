"""Model Results: final test-set metrics for the Dense and LSTM heads."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.ui import theme

_DENSE_METRICS = pd.DataFrame(
    {
        "Class": [theme.class_label(c) for c in config.CLASS_NAMES],
        "Precision": [1.00, 1.00, 1.00, 1.00, 0.99],
        "Recall": [1.00, 0.83, 1.00, 0.83, 1.00],
        "F1-Score": [1.00, 0.91, 1.00, 0.91, 1.00],
    }
)

_LSTM_METRICS = pd.DataFrame(
    {
        "Class": [theme.class_label(c) for c in config.CLASS_NAMES],
        "Precision": [1.00, 1.00, 0.86, 1.00, 1.00],
        "Recall": [1.00, 0.83, 1.00, 0.83, 1.00],
        "F1-Score": [1.00, 0.91, 0.92, 0.91, 1.00],
    }
)


def render() -> None:
    theme.page_header(
        "📊 Model Results",
        "Test set touched exactly once. Switch tabs to compare Dense Head vs LSTM.",
    )

    tab_dense, tab_lstm, tab_compare = st.tabs(
        ["Dense Head (best)", "LSTM Head", "Side-by-Side"]
    )

    with tab_dense:
        _head_tab(
            metrics=("99.3%", "0.96", "296k", "46.6 ms"),
            cm_path=config.RESULTS_DIR / "baseline" / "confusion_matrix.png",
            lc_path=config.RESULTS_DIR / "baseline" / "learning_curves.png",
            per_class=_DENSE_METRICS,
            hint="Run `python scripts/run_pipeline.py` first.",
        )

    with tab_lstm:
        _head_tab(
            metrics=("99.0%", "0.95", "599k", "45.8 ms"),
            cm_path=config.RESULTS_DIR / "lstm_confusion_matrix.png",
            lc_path=config.RESULTS_DIR / "lstm_learning_curves.png",
            per_class=_LSTM_METRICS,
            hint="Run `python scripts/run_lstm_pipeline.py` first.",
            caption=(
                "Architecture: LSTM(128) → Dropout(0.3) → Dense(64) → Dense(5). "
                "Reads 10 YAMNet frames in sequence."
            ),
        )

    with tab_compare:
        _comparison_tab()


def _head_tab(metrics, cm_path, lc_path, per_class, hint, caption=None) -> None:
    accuracy, macro_f1, params, inference = metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", accuracy)
    c2.metric("Macro F1", macro_f1)
    c3.metric("Params", params)
    c4.metric("Inference", inference)
    if caption:
        st.caption(caption)

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion Matrix")
        st.image(str(cm_path)) if cm_path.exists() else st.warning(hint)
    with right:
        st.subheader("Learning Curves")
        st.image(str(lc_path)) if lc_path.exists() else st.warning(hint)

    st.divider()
    st.subheader("Per-Class Metrics")
    st.dataframe(
        per_class.style.format(
            {"Precision": "{:.2f}", "Recall": "{:.2f}", "F1-Score": "{:.2f}"}
        ).background_gradient(subset=["F1-Score"], cmap="RdYlGn"),
        use_container_width=True,
        hide_index=True,
    )


def _comparison_tab() -> None:
    st.subheader("Dense Head vs LSTM — Per-Class F1")
    classes = [theme.class_title(c) for c in config.CLASS_NAMES]
    dense_f1 = _DENSE_METRICS["F1-Score"].tolist()
    lstm_f1 = _LSTM_METRICS["F1-Score"].tolist()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Dense Head", x=classes, y=dense_f1,
            marker_color=theme.GREEN,
            text=[f"{v:.2f}" for v in dense_f1], textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="LSTM Head", x=classes, y=lstm_f1,
            marker_color=theme.PRIMARY,
            text=[f"{v:.2f}" for v in lstm_f1], textposition="outside",
        )
    )
    fig.add_hline(
        y=0.80, line_dash="dash", line_color="orange", annotation_text="Target 0.80"
    )
    theme.style(
        fig,
        height=380,
        barmode="group",
        yaxis=dict(range=[0, 1.2], title="F1 Score"),
        legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    cmp_df = pd.DataFrame(
        {
            "Metric": [
                "Architecture", "Input shape", "Sees time?", "Params",
                "Accuracy", "Macro F1", "Inference", "TFLite size",
            ],
            "Dense Head": [
                "Dense(256)→Dense(128)→Dense(5)", "(1024,)", "No — mean pooled",
                "296k", "99.3%", "0.96", "46.6 ms", "302 KB",
            ],
            "LSTM Head": [
                "LSTM(128)→Dense(64)→Dense(5)", "(10, 1024)", "Yes — full sequence",
                "599k", "99.0%", "0.95", "45.8 ms", "612 KB",
            ],
        }
    )
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)
    st.info(
        "Both achieve ~99% accuracy. The LSTM's advantage is architectural — it "
        "understands temporal patterns. The Dense Head wins on glass_breaking "
        "(1.00 vs 0.92) because YAMNet's average fingerprint is already "
        "sufficient for that class."
    )
