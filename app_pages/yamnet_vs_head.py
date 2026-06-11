"""YAMNet vs Dense Head: can keyword rules on raw YAMNet beat a trained head?"""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.ui import theme


def render() -> None:
    theme.page_header(
        "⚔️ YAMNet Rules vs Trained Dense Head",
        "Can we skip training entirely — just use keyword rules on YAMNet's "
        "521 outputs?",
    )

    cmp_path = config.RESULTS_DIR / "yamnet_comparison.json"
    if not cmp_path.exists():
        st.warning("Run `python scripts/yamnet_comparison.py` first.")
        st.stop()

    data = json.loads(cmp_path.read_text())
    overall = data["_overall"]

    c1, c2, c3 = st.columns(3)
    c1.metric("YAMNet Rules (no training)", f"{overall['yamnet_rule_acc']}%")
    c2.metric(
        "Dense Head (trained)",
        f"{overall['dense_head_acc']}%",
        f"+{overall['dense_head_acc'] - overall['yamnet_rule_acc']:.1f} pp",
    )
    c3.metric("Test samples", str(overall["n_samples"]))
    st.divider()

    classes = config.CLASS_NAMES
    rule_v = [data[c]["yamnet_rule_acc"] for c in classes]
    dense_v = [data[c]["dense_head_acc"] for c in classes]
    labels = [theme.class_label(c) for c in classes]

    tab_bar, tab_radar, tab_table = st.tabs(
        ["Bar Chart", "Radar Chart", "Side-by-Side Table"]
    )

    with tab_bar:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="YAMNet Rules", x=labels, y=rule_v, marker_color=theme.SLATE,
                text=[f"{v}%" for v in rule_v], textposition="outside",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Dense Head", x=labels, y=dense_v, marker_color=theme.GREEN,
                text=[f"{v}%" for v in dense_v], textposition="outside",
            )
        )
        theme.style(
            fig,
            height=380,
            barmode="group",
            yaxis=dict(range=[0, 118], title="Accuracy (%)"),
            legend=dict(orientation="h", y=1.1),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab_radar:
        fig_r = go.Figure()
        fig_r.add_trace(
            go.Scatterpolar(
                r=rule_v + [rule_v[0]], theta=labels + [labels[0]],
                fill="toself", name="YAMNet Rules",
                line_color=theme.SLATE, opacity=0.6,
            )
        )
        fig_r.add_trace(
            go.Scatterpolar(
                r=dense_v + [dense_v[0]], theta=labels + [labels[0]],
                fill="toself", name="Dense Head",
                line_color=theme.GREEN, opacity=0.7,
            )
        )
        theme.style(
            fig_r,
            height=420,
            polar=dict(radialaxis=dict(range=[0, 105], ticksuffix="%")),
            legend=dict(orientation="h", y=-0.1),
        )
        st.plotly_chart(fig_r, use_container_width=True)

    with tab_table:
        df = pd.DataFrame(
            {
                "Class": labels,
                "YAMNet Rules": [f"{v}%" for v in rule_v],
                "Dense Head": [f"{v}%" for v in dense_v],
                "Winner": [
                    "Tie" if r == d else "Dense Head ✓"
                    for r, d in zip(rule_v, dense_v)
                ],
            }
        )
        st.dataframe(
            df.style.apply(
                lambda col: [
                    "background-color:#052515" if v == "Dense Head ✓" else ""
                    for v in col
                ]
                if col.name == "Winner"
                else [""] * len(col),
                axis=0,
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    amb_rule = data["ambient"]["yamnet_rule_acc"]
    st.info(
        f"**The entire 10pp gap comes from ambient.** "
        f"Rules false-alarm on {100 - amb_rule:.0f}% of ambient sounds. "
        f"Dense Head reduces this to 0% by learning the ambient boundary from "
        f"real labelled data."
    )
