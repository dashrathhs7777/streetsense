"""Visual identity for the StreetSense frontend.

One place for colors, emoji, custom CSS, and Plotly styling so every page
looks the same without copy-pasting layout dicts.
"""

from __future__ import annotations

import streamlit as st

# --- Palette -----------------------------------------------------------------
PRIMARY = "#6C63FF"
GREEN = "#22c55e"
ORANGE = "#f97316"
SLATE = "#94a3b8"

BG = "#0d0d1f"
PANEL = "#171730"
BORDER = "#26263f"
GRID = "#26263f"
MUTED = "#94a3b8"

CLASS_EMOJI = {
    "siren": "🚨",
    "car_horn": "📯",
    "glass_breaking": "💥",
    "clock_alarm": "⏰",
    "ambient": "🌿",
}

CLASS_COLORS = {
    "siren": "#ef4444",
    "car_horn": "#f97316",
    "glass_breaking": "#a855f7",
    "clock_alarm": "#3b82f6",
    "ambient": "#22c55e",
}


def class_title(cls: str) -> str:
    """'car_horn' -> 'Car Horn'."""
    return cls.replace("_", " ").title()


def class_label(cls: str) -> str:
    """'car_horn' -> '📯 Car Horn'."""
    return f"{CLASS_EMOJI[cls]} {class_title(cls)}"


# --- CSS ----------------------------------------------------------------------
_CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [data-testid="stAppViewContainer"] * {{
    font-family: 'Inter', 'Segoe UI', sans-serif;
}}

/* Hero header used by page_header() */
.ss-hero {{
    background:
        radial-gradient(circle at 12% 0%, rgba(108, 99, 255, 0.30), transparent 45%),
        radial-gradient(circle at 88% 110%, rgba(34, 197, 94, 0.18), transparent 45%),
        {PANEL};
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.2rem;
}}
.ss-hero h1 {{
    font-size: 1.9rem;
    font-weight: 800;
    margin: 0;
    padding: 0;
    background: linear-gradient(90deg, #e2e8f0, #a5b4fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}
.ss-hero p {{
    color: {MUTED};
    margin: 0.45rem 0 0 0;
    font-size: 0.95rem;
}}

/* Metric cards */
[data-testid="stMetric"] {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 0.85rem 1rem;
}}
[data-testid="stMetricLabel"] {{
    color: {MUTED};
}}

/* Expanders / tabs / sidebar polish */
[data-testid="stExpander"] details {{
    border: 1px solid {BORDER};
    border-radius: 10px;
    background: {PANEL};
}}
[data-testid="stSidebar"] {{
    border-right: 1px solid {BORDER};
}}
[data-testid="stFileUploaderDropzone"] {{
    border: 1px dashed {PRIMARY};
    border-radius: 12px;
}}
"""


def inject_css() -> None:
    """Apply the shared stylesheet. Call once per run, right after set_page_config."""
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    """Gradient hero block used as the title of every page."""
    st.markdown(
        f'<div class="ss-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# --- Plotly helpers -------------------------------------------------------------
def style(fig, height: int = 350, **overrides):
    """Apply the shared dark layout to a Plotly figure and return it."""
    layout = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, 'Segoe UI', sans-serif", color="#cbd5e1"),
        margin=dict(l=10, r=10, t=30, b=10),
        height=height,
    )
    layout.update(overrides)
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def scene_axis(**extra) -> dict:
    """Common styling for one axis of a 3D scene."""
    return dict(showbackground=True, backgroundcolor=BG, gridcolor=GRID, **extra)
