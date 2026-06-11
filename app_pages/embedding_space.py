"""3D Embedding Space: all 2000 clips projected to 3D via PCA."""

import plotly.graph_objects as go
import streamlit as st

from src import config
from src.ui import loaders, theme


def render() -> None:
    theme.page_header(
        "🌐 3D Embedding Space",
        "Every clip = one dot. YAMNet's 1024-dim fingerprint compressed to 3D "
        "via PCA. Drag to rotate · Scroll to zoom · Hover for details.",
    )

    if not (config.X_EMBEDDINGS_PATH.exists() and config.Y_LABELS_PATH.exists()):
        st.error(
            "Cached embeddings not found. Run `python scripts/run_pipeline.py` "
            "first to generate `data/X_embeddings.npy`."
        )
        st.stop()

    X3, y, var_ratio = loaders.get_pca_embeddings()

    # --- Controls --------------------------------------------------------------
    col_a, col_b, col_c = st.columns(3)
    show_ambient = col_a.checkbox("Show ambient (1840 dots)", value=True)
    point_size = col_b.slider("Point size", 2, 9, 4)
    opacity_emg = col_c.slider("Emergency opacity", 0.3, 1.0, 0.85)

    class_cols = st.columns(5)
    class_vis = {}
    for col, cls in zip(class_cols, config.LABEL_MAP):
        if cls == "ambient":
            class_vis[cls] = show_ambient
        else:
            class_vis[cls] = col.checkbox(theme.class_label(cls), value=True)

    st.divider()

    # --- 3D scatter -------------------------------------------------------------
    fig = go.Figure()
    for cls, idx in config.LABEL_MAP.items():
        if not class_vis.get(cls, True):
            continue
        mask = y == idx
        is_amb = cls == "ambient"
        fig.add_trace(
            go.Scatter3d(
                x=X3[mask, 0], y=X3[mask, 1], z=X3[mask, 2],
                mode="markers",
                name=f"{theme.class_label(cls)} ({mask.sum()})",
                marker=dict(
                    size=point_size - 1 if is_amb else point_size + 1,
                    color=theme.CLASS_COLORS[cls],
                    opacity=0.15 if is_amb else opacity_emg,
                    line=dict(width=0),
                ),
                hovertemplate=(
                    f"<b>{theme.CLASS_EMOJI[cls]} {cls}</b><br>"
                    "PC1:%{x:.2f} PC2:%{y:.2f} PC3:%{z:.2f}<extra></extra>"
                ),
            )
        )

    theme.style(
        fig,
        height=580,
        margin=dict(l=0, r=0, t=0, b=0),
        scene=dict(
            xaxis=theme.scene_axis(title=f"PC1 ({var_ratio[0] * 100:.0f}% var)"),
            yaxis=theme.scene_axis(title=f"PC2 ({var_ratio[1] * 100:.0f}% var)"),
            zaxis=theme.scene_axis(title=f"PC3 ({var_ratio[2] * 100:.0f}% var)"),
            bgcolor=theme.BG,
            camera=dict(eye=dict(x=1.4, y=1.4, z=0.8)),
        ),
        legend=dict(bgcolor="rgba(20,20,40,0.9)", bordercolor=theme.BORDER),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        f"**PC1 captures {var_ratio[0] * 100:.0f}% of variance** — most of the "
        "class separation happens along one axis. Emergency classes cluster "
        "tightly away from the ambient cloud. This is why the Dense Head only "
        "needs 2 small layers to classify them."
    )

    # --- 2D projections ------------------------------------------------------------
    st.divider()
    st.subheader("2D projections")
    projections = [("PC1 vs PC2", 0, 1), ("PC1 vs PC3", 0, 2), ("PC2 vs PC3", 1, 2)]
    for col, (title, xi, yi) in zip(st.columns(3), projections):
        fig2 = go.Figure()
        for cls, idx in config.LABEL_MAP.items():
            if not class_vis.get(cls, True):
                continue
            mask = y == idx
            is_amb = cls == "ambient"
            fig2.add_trace(
                go.Scatter(
                    x=X3[mask, xi], y=X3[mask, yi],
                    mode="markers", showlegend=False,
                    marker=dict(
                        size=3 if is_amb else 5,
                        color=theme.CLASS_COLORS[cls],
                        opacity=0.15 if is_amb else 0.8,
                    ),
                )
            )
        theme.style(fig2, height=270, title=title, margin=dict(l=5, r=5, t=30, b=5))
        col.plotly_chart(fig2, use_container_width=True)
