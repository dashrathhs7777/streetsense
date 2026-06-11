"""StreetSense — unified Streamlit frontend.

Run with:
    streamlit run app.py

Each page lives in ``app_pages/``; shared styling, loaders, and widgets live
in ``src/ui/``.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from app_pages import (  # noqa: E402  (path setup must run first)
    embedding_space,
    experiments,
    overfitting,
    overview,
    pipeline,
    predict,
    realtime,
    results,
    yamnet_vs_head,
)
from src.ui import theme  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="StreetSense — Emergency Sound Detector",
        page_icon="🔊",
        layout="wide",
    )
    theme.inject_css()

    page = st.navigation(
        {
            "Explore": [
                st.Page(overview.render, title="Overview", icon="🏠",
                        url_path="overview", default=True),
                st.Page(predict.render, title="Predict & Explore", icon="🎤",
                        url_path="predict"),
                st.Page(pipeline.render, title="Pipeline Walkthrough", icon="🔬",
                        url_path="pipeline"),
                st.Page(embedding_space.render, title="3D Embedding Space", icon="🌐",
                        url_path="embedding-space"),
                st.Page(realtime.render, title="Real-Time Detection", icon="🎙️",
                        url_path="realtime"),
            ],
            "Results": [
                st.Page(results.render, title="Model Results", icon="📊",
                        url_path="results"),
                st.Page(experiments.render, title="Experiment Comparison", icon="🧪",
                        url_path="experiments"),
                st.Page(yamnet_vs_head.render, title="YAMNet vs Dense Head", icon="⚔️",
                        url_path="yamnet-vs-dense"),
                st.Page(overfitting.render, title="Overfitting Check", icon="📉",
                        url_path="overfitting"),
            ],
        }
    )

    _sidebar()
    page.run()


def _sidebar() -> None:
    """Global controls + project stats shown under the navigation menu."""
    with st.sidebar:
        st.divider()
        choice = st.radio(
            "Classification head",
            ["Dense Head · 296k params", "LSTM Head · 599k params"],
        )
        st.session_state["use_lstm"] = choice.startswith("LSTM")

        if st.session_state["use_lstm"]:
            st.caption("99.0% accuracy · reads 10 frames in sequence · 45.8 ms")
        else:
            st.caption("99.3% accuracy · mean-pooled embedding input · 46.6 ms")

        st.divider()
        st.markdown("**Dataset:** ESC-50 · 2000 clips · 5 classes")
        st.markdown("**YAMNet baseline:** 89.3% (no training)")
        st.caption("Smart ambient sound detection for earphone users")


if __name__ == "__main__":
    main()
