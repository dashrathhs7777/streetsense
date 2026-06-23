"""Generate StreetSense architecture diagrams into results/.

Produces three artifacts:
  results/system_architecture.png  — full system (data -> YAMNet -> heads -> serving)
  results/block_diagram.png        — runtime inference block/data-flow diagram
  results/architecture.mmd         — editable Mermaid source of the same system

Everything here is derived from the actual code in src/, app_pages/, and
server/ — not an idealised sketch. Run:

    python scripts/make_architecture_diagram.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# --- palette ---------------------------------------------------------------
INK = "#0f172a"
MUTED = "#475569"
C = {
    "data": ("#e0f2fe", "#0284c7"),     # blue   — data layer
    "frozen": ("#ede9fe", "#7c3aed"),   # purple — frozen YAMNet
    "train": ("#fef3c7", "#d97706"),    # amber  — offline training
    "model": ("#dcfce7", "#16a34a"),    # green  — trained artifacts
    "serve": ("#ffe4e6", "#e11d48"),    # rose   — serving / frontend
    "group": ("#f8fafc", "#cbd5e1"),    # group container
}


def box(ax, x, y, w, h, text, kind, *, fs=9.5, bold_first=True, z=2):
    fill, edge = C[kind]
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            linewidth=1.6, edgecolor=edge, facecolor=fill, zorder=z,
        )
    )
    lines = text.split("\n")
    cy = y + h / 2 + (len(lines) - 1) * 0.105
    for i, ln in enumerate(lines):
        weight = "bold" if (i == 0 and bold_first) else "normal"
        size = fs if (i == 0 and bold_first) else fs - 1.5
        color = INK if (i == 0 and bold_first) else MUTED
        ax.text(x + w / 2, cy - i * 0.21, ln, ha="center", va="center",
                fontsize=size, fontweight=weight, color=color, zorder=z + 1)
    return (x, y, w, h)


def group(ax, x, y, w, h, label, color):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            linewidth=1.4, edgecolor=color, facecolor="#ffffff00",
            linestyle=(0, (5, 3)), zorder=1,
        )
    )
    ax.text(x + 0.16, y + h - 0.22, label, ha="left", va="center",
            fontsize=10.5, fontweight="bold", color=color, zorder=1)


def arrow(ax, p1, p2, *, label=None, color=MUTED, style="-|>", lw=1.7,
          rad=0.0, ls="-", fs=8.0, dxy=(0, 0)):
    a = FancyArrowPatch(
        p1, p2, arrowstyle=style, mutation_scale=14,
        connectionstyle=f"arc3,rad={rad}", linewidth=lw,
        color=color, linestyle=ls, zorder=5,
    )
    ax.add_patch(a)
    if label:
        mx, my = (p1[0] + p2[0]) / 2 + dxy[0], (p1[1] + p2[1]) / 2 + dxy[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=fs,
                color=color, style="italic", zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none",
                          alpha=0.85))


def right(b):
    x, y, w, h = b
    return (x + w, y + h / 2)


def left(b):
    x, y, w, h = b
    return (x, y + h / 2)


def top(b):
    x, y, w, h = b
    return (x + w / 2, y + h)


def bottom(b):
    x, y, w, h = b
    return (x + w / 2, y)


# ===========================================================================
# 1) SYSTEM ARCHITECTURE
# ===========================================================================
def system_diagram():
    fig, ax = plt.subplots(figsize=(17, 10.5))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 10.5)
    ax.axis("off")

    ax.text(0.4, 10.15, "StreetSense — System Architecture",
            fontsize=20, fontweight="bold", color=INK)
    ax.text(0.4, 9.75,
            "Frozen YAMNet feature extractor + two trainable classification "
            "heads, served through a Streamlit app and a FastAPI inference API.",
            fontsize=10.5, color=MUTED)

    # --- DATA LAYER (left column) -----------------------------------------
    group(ax, 0.3, 4.0, 3.5, 5.1, "1 · DATA LAYER", C["data"][1])
    esc = box(ax, 0.6, 7.9, 2.9, 0.9,
              "ESC-50 dataset\n2000 clips · 5 s · 44.1 kHz", "data")
    load = box(ax, 0.6, 6.5, 2.9, 0.9,
               "load_audio()\n16 kHz mono · pad/trim 5 s", "data")
    lbl = box(ax, 0.6, 5.1, 2.9, 0.9,
              "label mapping\n4 emergency + ambient (5 cls)", "data")
    cache = box(ax, 0.6, 4.2, 2.9, 0.7,
                "cached .npy\nX_embeddings · X_frames · y", "data", fs=9)
    arrow(ax, bottom(esc), top(load))
    arrow(ax, bottom(load), top(lbl))
    arrow(ax, bottom(lbl), top(cache))

    # --- FROZEN YAMNet (center top) ---------------------------------------
    group(ax, 4.3, 6.6, 4.2, 2.5, "2 · FEATURE EXTRACTION (FROZEN)", C["frozen"][1])
    yam = box(ax, 4.6, 7.95, 3.6, 0.95,
              "YAMNet  (TF Hub, frozen)\n16 kHz audio → (frames, 1024)", "frozen")
    pool = box(ax, 4.6, 6.75, 1.7, 0.85,
               "mean-pool\n→ (1024,)", "frozen", fs=8.5)
    seq = box(ax, 6.5, 6.75, 1.7, 0.85,
              "frame seq\n→ (10,1024)", "frozen", fs=8.5)
    arrow(ax, right(lbl), (4.6, yam[1] + yam[3] / 2), rad=-0.15,
          label="raw audio")
    arrow(ax, bottom(yam), top(pool), rad=0.0)
    arrow(ax, (yam[0] + yam[2] - 0.6, yam[1]), top(seq), rad=0.0)

    # --- TRAINING (center, offline) ---------------------------------------
    group(ax, 4.3, 0.5, 4.2, 5.6, "3 · TRAINING  (offline · run once)", C["train"][1])
    split = box(ax, 4.6, 5.0, 3.6, 0.85,
                "split_data()\nstratified 70 / 15 / 15  seed 42", "train")
    dense_t = box(ax, 4.55, 3.55, 1.8, 1.05,
                  "Dense head\n256→128→5\n~296k params", "train", fs=8.5)
    lstm_t = box(ax, 6.45, 3.55, 1.8, 1.05,
                 "LSTM head\nLSTM128→64→5\n~599k params", "train", fs=8.5)
    cbk = box(ax, 4.6, 2.35, 3.6, 0.85,
              "fit + callbacks\nEarlyStopping · ReduceLROnPlateau", "train", fs=8.7)
    evl = box(ax, 4.6, 0.9, 3.6, 1.0,
              "evaluate\nreports · confusion · ROC · baseline 89.3%", "train", fs=8.7)
    arrow(ax, bottom(pool), (5.4, split[1] + split[3]), rad=0.0)
    arrow(ax, bottom(seq), (7.4, split[1] + split[3]), rad=0.0)
    arrow(ax, (5.4, split[1]), top(dense_t))
    arrow(ax, (7.4, split[1]), top(lstm_t))
    arrow(ax, bottom(dense_t), (5.4, cbk[1] + cbk[3]))
    arrow(ax, bottom(lstm_t), (7.4, cbk[1] + cbk[3]))
    arrow(ax, bottom(cbk), top(evl))

    # --- MODEL ARTIFACTS --------------------------------------------------
    group(ax, 9.0, 4.0, 3.1, 5.1, "4 · MODEL ARTIFACTS", C["model"][1])
    m_dh = box(ax, 9.25, 7.75, 2.6, 1.05,
               "emergency_detector\n.h5  (3.6 MB)\n.tflite (302 KB)", "model", fs=8.7)
    m_lh = box(ax, 9.25, 6.35, 2.6, 1.05,
               "emergency_detector_lstm\n.h5  (7.2 MB)\n.tflite (612 KB)", "model", fs=8.7)
    yamc = box(ax, 9.25, 4.25, 2.6, 1.6,
               "Loaders (cached)\nget_yamnet()\nget_dense_model()\nget_lstm_model()",
               "model", fs=8.7)
    arrow(ax, right(cbk), left(m_dh), rad=-0.25, label="save", color="#16a34a")
    arrow(ax, (right(cbk)[0], right(cbk)[1] + 0.1), left(m_lh), rad=-0.1,
          color="#16a34a")

    # --- SERVING / FRONTEND ----------------------------------------------
    group(ax, 12.4, 0.5, 4.3, 8.6, "5 · SERVING & FRONTEND", C["serve"][1])

    app = box(ax, 12.7, 7.4, 3.7, 1.4,
              "Streamlit app  (app.py)\nExplore: Overview · Predict · Pipeline\n"
              "3D Embeddings · Real-Time\nResults: Metrics · Experiments · ROC",
              "serve", fs=8.6)
    rt = box(ax, 12.7, 5.0, 3.7, 1.9,
             "Real-Time page  (app_pages/realtime.py)\n"
             "sounddevice mic → rolling 5 s buffer\n"
             "VAD gate (RMS) → prepare_buffer()\n"
             "predict every 1 s → card strip", "serve", fs=8.6)
    dsp = box(ax, 12.7, 3.55, 3.7, 1.05,
              "realtime_dsp.prepare_buffer()\npeak-normalise + 25 ms noise-gate",
              "serve", fs=8.6)
    api = box(ax, 12.7, 1.7, 3.7, 1.45,
              "FastAPI server  (server/api.py)\nPOST /predict  ·  GET /health\n"
              "float32 PCM window → probs", "serve", fs=8.6)
    user = box(ax, 12.7, 0.7, 3.7, 0.65,
               "Browser · Earphone user", "serve", fs=9)

    # model artifacts feed serving
    arrow(ax, right(yamc), left(app), rad=-0.18, label="load", color="#e11d48")
    arrow(ax, (right(yamc)[0], right(yamc)[1]), left(rt), rad=-0.05, color="#e11d48")
    arrow(ax, (right(yamc)[0], right(yamc)[1] - 0.2), left(api), rad=0.28,
          color="#e11d48")

    # internal serving flow
    arrow(ax, bottom(rt), top(dsp))
    arrow(ax, bottom(dsp), top(api), rad=0.0, ls=(0, (4, 3)),
          label="shared DSP")
    arrow(ax, bottom(api), top(user))
    arrow(ax, bottom(app), (rt[0] + rt[2] / 2, rt[1] + rt[3]),
          rad=0.0, color=MUTED)

    # legend
    ly = 9.55
    for i, (k, name) in enumerate([
        ("data", "Data"), ("frozen", "Frozen YAMNet"), ("train", "Offline training"),
        ("model", "Artifacts"), ("serve", "Serving / UI"),
    ]):
        lx = 9.0 + i * 1.55
        ax.add_patch(FancyBboxPatch((lx, ly), 0.25, 0.25,
                     boxstyle="round,pad=0.01", facecolor=C[k][0],
                     edgecolor=C[k][1], linewidth=1.4))
        ax.text(lx + 0.33, ly + 0.12, name, fontsize=8.2, va="center", color=INK)

    fig.tight_layout()
    out = RESULTS / "system_architecture.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


# ===========================================================================
# 2) BLOCK / DATA-FLOW DIAGRAM (runtime inference)
# ===========================================================================
def block_diagram():
    fig, ax = plt.subplots(figsize=(15.5, 7.2))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(0.3, 6.85, "StreetSense — Inference Block Diagram (runtime path)",
            fontsize=18, fontweight="bold", color=INK)
    ax.text(0.3, 6.45,
            "One audio window in → class probabilities out. The split below the "
            "embedding shows the two interchangeable heads.",
            fontsize=10, color=MUTED)

    y = 4.7
    h = 1.0
    src = box(ax, 0.3, y, 2.0, h,
              "Audio in\nmic / file / 5 s", "data", fs=9)
    pre = box(ax, 2.7, y, 2.2, h,
              "Preprocess\n16 kHz mono · pad 5 s\nVAD + noise-gate", "serve", fs=8.6)
    yam = box(ax, 5.3, y, 2.3, h,
              "YAMNet (frozen)\n→ (frames, 1024)", "frozen", fs=9)

    # split into two heads
    pool = box(ax, 8.0, y + 0.95, 2.5, 0.95,
               "mean-pool → (1024,)\nDense head 256→128→5", "model", fs=8.6)
    seq = box(ax, 8.0, y - 1.05, 2.5, 0.95,
              "frames → (10,1024)\nLSTM head 128→64→5", "model", fs=8.6)

    soft = box(ax, 10.9, y, 2.1, h,
               "softmax\n5 probabilities", "train", fs=9)
    out = box(ax, 13.3, y, 1.9, h,
              "Verdict\nargmax + threshold\n→ duck music", "serve", fs=8.6)

    arrow(ax, right(src), left(pre))
    arrow(ax, right(pre), left(yam))
    arrow(ax, right(yam), left(pool), rad=0.18, label="Dense path")
    arrow(ax, right(yam), left(seq), rad=-0.18, label="LSTM path")
    arrow(ax, right(pool), (left(soft)[0], left(soft)[1] + 0.15), rad=-0.12)
    arrow(ax, right(seq), (left(soft)[0], left(soft)[1] - 0.15), rad=0.12)
    arrow(ax, right(soft), left(out))

    # class outputs strip
    classes = [
        ("siren", C["serve"]),
        ("car horn", C["serve"]),
        ("glass", C["serve"]),
        ("alarm", C["serve"]),
        ("ambient", C["model"]),
    ]
    bx = 9.6
    ax.text(bx + 2.6, 2.05, "5-class output", ha="center", fontsize=9.5,
            fontweight="bold", color=INK)
    for i, (name, col) in enumerate(classes):
        x = bx + i * 1.05
        ax.add_patch(FancyBboxPatch((x, 1.35), 0.95, 0.5,
                     boxstyle="round,pad=0.02,rounding_size=0.08",
                     facecolor=col[0], edgecolor=col[1], linewidth=1.4))
        ax.text(x + 0.47, 1.6, name, ha="center", va="center", fontsize=7.8,
                color=INK)
    arrow(ax, bottom(soft), (bx + 2.6, 1.9), rad=0.0, color=MUTED, ls=(0, (4, 3)))

    # footnote: frozen vs trained
    ax.text(0.3, 0.55,
            "Purple = frozen (no training)   ·   Green = trained heads (the ML "
            "contribution)   ·   Heads are swapped at the sidebar toggle; "
            "everything else is identical.",
            fontsize=9, color=MUTED)

    fig.tight_layout()
    o = RESULTS / "block_diagram.png"
    fig.savefig(o, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {o}")


# ===========================================================================
# 3) MERMAID SOURCE (editable)
# ===========================================================================
MERMAID = """%% StreetSense system architecture — editable Mermaid source.
%% Paste into https://mermaid.live or any Mermaid-capable Markdown viewer.
flowchart LR
    subgraph DATA["1 · Data layer"]
        ESC["ESC-50<br/>2000 clips · 5s · 44.1kHz"]
        LOAD["load_audio()<br/>16kHz mono · pad/trim 5s"]
        MAP["label mapping<br/>4 emergency + ambient"]
        NPY[("cached .npy<br/>X_embeddings · X_frames · y")]
        ESC --> LOAD --> MAP --> NPY
    end

    subgraph YAM["2 · Frozen feature extraction"]
        YAMNET["YAMNet (TF Hub, frozen)<br/>audio → (frames,1024)"]
        POOL["mean-pool → (1024,)"]
        SEQ["frame seq → (10,1024)"]
        YAMNET --> POOL
        YAMNET --> SEQ
    end

    subgraph TRAIN["3 · Offline training (run once)"]
        SPLIT["split_data()<br/>stratified 70/15/15"]
        DENSE["Dense head<br/>256→128→5 · ~296k"]
        LSTM["LSTM head<br/>LSTM128→64→5 · ~599k"]
        CBK["fit + EarlyStopping<br/>+ ReduceLROnPlateau"]
        EVAL["evaluate<br/>report · confusion · ROC"]
        SPLIT --> DENSE --> CBK
        SPLIT --> LSTM --> CBK
        CBK --> EVAL
    end

    subgraph ART["4 · Model artifacts"]
        HDENSE["emergency_detector<br/>.h5 / .tflite"]
        HLSTM["emergency_detector_lstm<br/>.h5 / .tflite"]
    end

    subgraph SERVE["5 · Serving & frontend"]
        APP["Streamlit app.py<br/>9 pages"]
        RT["Real-Time page<br/>sounddevice → 5s buffer<br/>VAD → prepare_buffer"]
        API["FastAPI server<br/>/predict · /health"]
        USER(["Earphone user"])
        APP --> RT --> API --> USER
    end

    MAP -->|raw audio| YAMNET
    POOL --> SPLIT
    SEQ --> SPLIT
    CBK -->|save| HDENSE
    CBK -->|save| HLSTM
    HDENSE -->|load| SERVE
    HLSTM -->|load| SERVE
"""


def mermaid_source():
    out = RESULTS / "architecture.mmd"
    out.write_text(MERMAID, encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    system_diagram()
    block_diagram()
    mermaid_source()
    print("done.")
