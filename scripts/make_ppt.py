"""Generate StreetSense presentation slides (PowerPoint).

    python scripts/make_ppt.py
Saves: results/StreetSense_Presentation.pptx
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt, Emu

from src import config

# ── colour palette ────────────────────────────────────────────────────────────
BLACK   = RGBColor(0x1e, 0x1e, 0x2e)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT  = RGBColor(0x6C, 0x63, 0xFF)   # purple
GREEN   = RGBColor(0x22, 0xc5, 0x5e)
RED     = RGBColor(0xef, 0x44, 0x44)
GRAY    = RGBColor(0x94, 0xa3, 0xb8)
YELLOW  = RGBColor(0xfb, 0xbf, 0x24)
DARK    = RGBColor(0x13, 0x13, 0x2b)

W  = Inches(13.33)   # widescreen 16:9
H  = Inches(7.5)


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width  = W
    prs.slide_height = H
    return prs


def blank_slide(prs: Presentation):
    blank = prs.slide_layouts[6]   # completely blank
    return prs.slides.add_slide(blank)


def bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def box(slide, left, top, width, height,
        fill=None, line=None, line_width=Pt(0)):
    shape = slide.shapes.add_shape(
        1,   # MSO_SHAPE_TYPE.RECTANGLE
        Inches(left), Inches(top), Inches(width), Inches(height),
    )
    if fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    else:
        shape.fill.background()
    if line:
        shape.line.color.rgb = line
        shape.line.width = line_width
    else:
        shape.line.fill.background()
    return shape


def text_box(slide, txt, left, top, width, height,
             size=24, bold=False, color=WHITE,
             align=PP_ALIGN.LEFT, wrap=True):
    txb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    txb.word_wrap = wrap
    tf = txb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = txt
    run.font.size  = Pt(size)
    run.font.bold  = bold
    run.font.color.rgb = color
    return txb


def add_bullet_slide(prs, title_txt, bullets, title_size=36):
    slide = blank_slide(prs)
    bg(slide, DARK)
    # left accent bar
    box(slide, 0, 0, 0.08, 7.5, fill=ACCENT)
    # title
    text_box(slide, title_txt, 0.3, 0.25, 12.8, 0.8,
             size=title_size, bold=True, color=WHITE)
    # divider
    box(slide, 0.3, 1.1, 12.7, 0.04, fill=ACCENT)
    # bullets
    y = 1.3
    for b in bullets:
        if b.startswith("##"):          # sub-heading
            text_box(slide, b[2:].strip(), 0.5, y, 12.5, 0.45,
                     size=22, bold=True, color=ACCENT)
            y += 0.5
        elif b.startswith("  "):        # indented
            text_box(slide, "  • " + b.strip(), 0.7, y, 12.2, 0.4,
                     size=18, color=GRAY)
            y += 0.42
        else:
            text_box(slide, "• " + b, 0.5, y, 12.5, 0.45,
                     size=20, color=WHITE)
            y += 0.48
    return slide


# ══════════════════════════════════════════════════════════════════════════════
#  BUILD SLIDES
# ══════════════════════════════════════════════════════════════════════════════

def build_ppt():
    prs = new_prs()

    # ── 1. TITLE ─────────────────────────────────────────────────────────────
    s = blank_slide(prs)
    bg(s, DARK)
    # big gradient-ish rectangle
    box(s, 0, 0, 13.33, 7.5, fill=BLACK)
    box(s, 0, 0, 0.5, 7.5, fill=ACCENT)
    box(s, 0, 5.8, 13.33, 1.7, fill=RGBColor(0x0d, 0x0d, 0x1f))
    text_box(s, "🔊 StreetSense",          0.8, 1.0, 12, 1.2, size=56, bold=True,  color=WHITE)
    text_box(s, "Emergency Sound Detection for Earphone Users",
                                           0.8, 2.3, 12, 0.8, size=28, color=ACCENT)
    text_box(s, "Transfer Learning on YAMNet  |  Dense Head Classifier  |  TFLite Export",
                                           0.8, 3.1, 12, 0.6, size=20, color=GRAY)
    text_box(s, "2nd Year Engineering ML Project  •  Dashrath H S",
                                           0.8, 6.0, 12, 0.5, size=18, color=GRAY)

    # ── 2. PROBLEM ────────────────────────────────────────────────────────────
    add_bullet_slide(prs, "Problem Statement", [
        "People wearing earphones are acoustically isolated",
        "",
        "## Safety Risk",
        "  Ambulance/police sirens — may not hear approaching emergency vehicle",
        "  Car horns — road crossing danger",
        "  Fire alarms, glass breaking — evacuation signals",
        "",
        "## Existing Solutions Fall Short",
        "  Transparency mode passes ALL audio equally — no intelligence",
        "  No automatic alerts, no volume ducking, no prioritisation",
        "",
        "## StreetSense Solution",
        "  ML model detects ONLY emergency sounds and alerts the user",
        "  Automatically ducks music volume when a threat is detected",
    ])

    # ── 3. DATASET ────────────────────────────────────────────────────────────
    s = blank_slide(prs)
    bg(s, DARK)
    box(s, 0, 0, 0.08, 7.5, fill=ACCENT)
    text_box(s, "Dataset — ESC-50", 0.3, 0.25, 12, 0.8, size=36, bold=True)
    box(s, 0.3, 1.1, 12.7, 0.04, fill=ACCENT)

    # left column
    text_box(s, "2000 labelled environmental sound clips\n50 categories × 40 clips each\n5 seconds per clip  |  16 kHz mono",
             0.5, 1.3, 5.5, 1.2, size=20, color=WHITE)

    # class table
    rows = [
        ("Class",          "Clips", "Type"),
        ("🚨 Siren",       "40",    "Emergency"),
        ("📯 Car Horn",    "40",    "Emergency"),
        ("💥 Glass Break", "40",    "Emergency"),
        ("⏰ Clock Alarm", "40",    "Emergency"),
        ("🌿 Ambient",     "1840",  "Negative"),
    ]
    colors_row = [ACCENT, WHITE, WHITE, WHITE, WHITE, GREEN]
    col_w = [3.5, 1.0, 1.8]
    col_x = [6.8, 10.4, 11.5]
    y0 = 1.25
    for r_i, (row, rc) in enumerate(zip(rows, colors_row)):
        for c_i, (cell, cw, cx) in enumerate(zip(row, col_w, col_x)):
            fcolor = ACCENT if r_i == 0 else (RGBColor(0x1a,0x1a,0x35) if r_i % 2 == 0 else RGBColor(0x15,0x15,0x2d))
            box(s, cx - 0.05, y0 + r_i * 0.47, cw, 0.44, fill=fcolor)
            text_box(s, cell, cx, y0 + r_i * 0.47 + 0.06, cw - 0.1, 0.35,
                     size=16, bold=(r_i == 0), color=rc)
    text_box(s, "Split: 70% train  /  15% val  /  15% test  (stratified)",
             0.5, 5.5, 12.5, 0.5, size=19, color=GRAY)

    # ── 4. ARCHITECTURE OVERVIEW ──────────────────────────────────────────────
    s = blank_slide(prs)
    bg(s, DARK)
    box(s, 0, 0, 0.08, 7.5, fill=ACCENT)
    text_box(s, "System Architecture", 0.3, 0.25, 12, 0.8, size=36, bold=True)
    box(s, 0.3, 1.1, 12.7, 0.04, fill=ACCENT)

    pipeline = [
        ("ESC-50 Audio\n(WAV 44.1kHz)",  0.4,  GREEN),
        ("load_audio()\n16kHz mono",      2.3,  GRAY),
        ("YAMNet\n[FROZEN]",              4.2,  RED),
        ("1024-dim\nEmbedding",           6.1,  YELLOW),
        ("Dense Head\n[TRAINED]",         8.0,  ACCENT),
        ("5-Class\nOutput",               9.9,  GREEN),
    ]
    y_box = 2.0
    for label, x, col in pipeline:
        box(s, x, y_box, 1.7, 1.1, fill=col)
        text_box(s, label, x + 0.05, y_box + 0.15, 1.6, 0.85,
                 size=15, bold=True, color=WHITE if col != YELLOW else BLACK, align=PP_ALIGN.CENTER)
    # arrows
    for x in [2.1, 4.0, 5.9, 7.8, 9.7]:
        text_box(s, "→", x, y_box + 0.3, 0.35, 0.5, size=22, color=GRAY, align=PP_ALIGN.CENTER)

    # annotations
    text_box(s, "Pretrained by Google\n400M clips, 521 classes\nWeights NEVER changed",
             3.9, 3.4, 2.2, 1.0, size=14, color=RED)
    text_box(s, "Your ML contribution\n~296k parameters\nTrained in ~1 min CPU",
             7.7, 3.4, 2.4, 1.0, size=14, color=ACCENT)
    text_box(s, "Frozen ↑", 4.6, 3.25, 1.2, 0.3, size=13, color=RED)
    text_box(s, "Trained ↑", 8.5, 3.25, 1.2, 0.3, size=13, color=ACCENT)

    text_box(s, "YAMNet extracts rich acoustic features from audio — the Dense Head learns YOUR specific 5-class mapping",
             0.5, 5.7, 12.5, 0.5, size=17, color=GRAY, align=PP_ALIGN.CENTER)

    # ── 5. YAMNET EXPLAINED ────────────────────────────────────────────────────
    add_bullet_slide(prs, "YAMNet — The Frozen Feature Extractor", [
        "Developed by Google, trained on AudioSet",
        "  400 million YouTube audio clips  |  521 sound classes",
        "  Architecture: MobileNet-based convolutional network",
        "",
        "## How it works for us",
        "  Input: raw 16 kHz mono audio (any length)",
        "  Output per frame: 1024-dimensional embedding vector",
        "  We average across all frames → single (1024,) fingerprint per clip",
        "",
        "## Why FROZEN?",
        "  Training YAMNet needed Google TPU clusters + millions of clips",
        "  We use it as a fixed feature extractor — like a pre-tuned ear",
        "  Only the Dense Head on top is trained",
        "",
        "YAMNet baseline on sirens with NO training: 57%",
        "  After Dense Head training: 99%  →  the gap is our contribution",
    ])

    # ── 6. DENSE HEAD ─────────────────────────────────────────────────────────
    s = blank_slide(prs)
    bg(s, DARK)
    box(s, 0, 0, 0.08, 7.5, fill=ACCENT)
    text_box(s, "Dense Head — The Trained ML Component", 0.3, 0.25, 12, 0.8, size=34, bold=True)
    box(s, 0.3, 1.1, 12.7, 0.04, fill=ACCENT)

    # architecture diagram (left)
    layers = [
        ("Input  (1024,)", 1.3, GRAY,   "YAMNet embedding"),
        ("Dense 256  ReLU", 2.3, ACCENT, "262,400 params"),
        ("Dense 128  ReLU", 3.3, ACCENT, "32,896 params"),
        ("Dense 5  Softmax", 4.3, GREEN,  "645 params → 5 classes"),
    ]
    for label, y, col, note in layers:
        box(s, 0.5, y, 3.8, 0.7, fill=col)
        text_box(s, label, 0.6, y + 0.12, 3.6, 0.5, size=18, bold=True,
                 color=WHITE, align=PP_ALIGN.CENTER)
        text_box(s, note, 4.5, y + 0.15, 4.5, 0.4, size=16, color=GRAY)
        if y < 4.3:
            text_box(s, "↓", 2.1, y + 0.7, 0.5, 0.45, size=20, color=GRAY, align=PP_ALIGN.CENTER)

    # stats (right)
    stats = [
        ("Total params",    "295,941"),
        ("Training time",   "~1 min CPU"),
        ("Optimizer",       "Adam  lr=0.001"),
        ("Loss",            "Sparse CrossEntropy"),
        ("Early stopping",  "patience=10"),
        ("LR schedule",     "ReduceOnPlateau ÷2"),
    ]
    for i, (k, v) in enumerate(stats):
        y = 1.3 + i * 0.65
        box(s, 9.0, y, 4.0, 0.55, fill=RGBColor(0x1a,0x1a,0x35))
        text_box(s, k, 9.1, y + 0.07, 2.0, 0.4, size=15, color=GRAY)
        text_box(s, v, 11.1, y + 0.07, 1.8, 0.4, size=15, bold=True, color=WHITE)

    # ── 7. RESULTS ────────────────────────────────────────────────────────────
    s = blank_slide(prs)
    bg(s, DARK)
    box(s, 0, 0, 0.08, 7.5, fill=ACCENT)
    text_box(s, "Results — Best Model (No Dropout)", 0.3, 0.25, 12, 0.8, size=36, bold=True)
    box(s, 0.3, 1.1, 12.7, 0.04, fill=ACCENT)

    # big number cards
    cards = [
        ("99%",    "Test Accuracy",   GREEN),
        ("89.3%",  "Rule Baseline",   RED),
        ("+10pp",  "Improvement",     ACCENT),
        ("46.6ms", "Inference",       YELLOW),
        ("302 KB", "TFLite Size",     GRAY),
    ]
    for i, (val, label, col) in enumerate(cards):
        x = 0.4 + i * 2.6
        box(s, x, 1.3, 2.3, 1.5, fill=RGBColor(0x1a,0x1a,0x35), line=col, line_width=Pt(2))
        text_box(s, val,   x + 0.1, 1.4,  2.1, 0.85, size=34, bold=True,  color=col,  align=PP_ALIGN.CENTER)
        text_box(s, label, x + 0.1, 2.2,  2.1, 0.45, size=15,             color=GRAY, align=PP_ALIGN.CENTER)

    # per-class table
    text_box(s, "Per-Class Results", 0.5, 3.1, 5, 0.4, size=20, bold=True, color=WHITE)
    rows2 = [
        ("Class",           "Precision", "Recall", "F1"),
        ("🚨 Siren",        "1.00",      "1.00",   "1.00"),
        ("📯 Car Horn",     "1.00",      "0.83",   "0.91"),
        ("💥 Glass Break",  "1.00",      "1.00",   "1.00"),
        ("⏰ Clock Alarm",  "1.00",      "0.83",   "0.91"),
        ("🌿 Ambient",      "0.99",      "1.00",   "1.00"),
    ]
    col_xs = [0.5, 3.2, 4.4, 5.5]
    col_ws = [2.5, 1.0, 1.0, 0.9]
    y0 = 3.55
    for r_i, row in enumerate(rows2):
        for c_i, (cell, cx, cw) in enumerate(zip(row, col_xs, col_ws)):
            fcolor = ACCENT if r_i == 0 else (RGBColor(0x1a,0x1a,0x35) if r_i%2==0 else RGBColor(0x15,0x15,0x2d))
            box(s, cx - 0.05, y0 + r_i*0.47, cw, 0.44, fill=fcolor)
            txt_col = ACCENT if r_i == 0 else (GREEN if (cell == "1.00" and r_i > 0) else WHITE)
            text_box(s, cell, cx, y0 + r_i*0.47 + 0.07, cw - 0.1, 0.33,
                     size=15, bold=(r_i == 0), color=txt_col)

    # confusion matrix image
    cm_path = config.RESULTS_DIR / "baseline" / "confusion_matrix.png"
    if cm_path.exists():
        slide_w, slide_h = float(W.inches), float(H.inches)
        s.shapes.add_picture(str(cm_path), Inches(7.0), Inches(3.0), Inches(5.8), Inches(4.0))

    # ── 8. YAMNET vs DENSE HEAD ────────────────────────────────────────────────
    s = blank_slide(prs)
    bg(s, DARK)
    box(s, 0, 0, 0.08, 7.5, fill=ACCENT)
    text_box(s, "YAMNet Rules vs Trained Dense Head", 0.3, 0.25, 12, 0.8, size=34, bold=True)
    box(s, 0.3, 1.1, 12.7, 0.04, fill=ACCENT)

    text_box(s, "Can we skip training entirely? Just map YAMNet's 521 outputs to 5 classes with keyword rules?",
             0.5, 1.2, 12.5, 0.55, size=18, color=GRAY)

    # comparison table
    comp_rows = [
        ("Class",          "YAMNet Rules\n(no training)", "Dense Head\n(trained)", "Winner"),
        ("🚨 Siren",       "100%",  "100%", "Tie"),
        ("📯 Car Horn",    "83%",   "83%",  "Tie"),
        ("💥 Glass Break", "100%",  "100%", "Tie"),
        ("⏰ Clock Alarm", "83%",   "83%",  "Tie"),
        ("🌿 Ambient",     "89%",   "100%", "Dense Head ✓"),
        ("Overall",        "89.3%", "99.3%","Dense Head ✓"),
    ]
    cxs = [0.4, 3.3, 6.2, 9.1]
    cws = [2.7, 2.7, 2.7, 3.9]
    y0 = 1.9
    winner_color = {"Tie": GRAY, "Dense Head ✓": GREEN}
    for r_i, row in enumerate(comp_rows):
        for c_i, (cell, cx, cw) in enumerate(zip(row, cxs, cws)):
            fcolor = ACCENT if r_i == 0 else (RGBColor(0x1a,0x1a,0x35) if r_i%2==0 else RGBColor(0x15,0x15,0x2d))
            if r_i == len(comp_rows) - 1:
                fcolor = RGBColor(0x05, 0x25, 0x15)
            box(s, cx, y0 + r_i * 0.52, cw - 0.1, 0.49, fill=fcolor)
            col = ACCENT if r_i == 0 else winner_color.get(cell, WHITE)
            text_box(s, cell, cx + 0.05, y0 + r_i*0.52 + 0.08, cw - 0.2, 0.36,
                     size=16, bold=(r_i == 0 or r_i == len(comp_rows)-1), color=col)

    text_box(s,
        "Key insight: Rules detect emergency sounds fine — YAMNet already knows sirens and glass.\n"
        "Dense Head's job: eliminate false alarms. Rules false-alarm on 11% of ambient sounds.\n"
        "Dense Head reduces ambient false alarms to 0%. That is its specific contribution.",
        0.4, 5.75, 12.5, 1.2, size=17, color=WHITE)

    # ── 8b. DENSE vs LSTM ──────────────────────────────────────────────────────
    s = blank_slide(prs)
    bg(s, DARK)
    box(s, 0, 0, 0.08, 7.5, fill=ACCENT)
    text_box(s, "Dense Head vs LSTM — Does Temporal Modeling Help?",
             0.3, 0.25, 12.8, 0.8, size=30, bold=True)
    box(s, 0.3, 1.1, 12.7, 0.04, fill=ACCENT)

    text_box(s,
        "Mean-pooling averages all 10 YAMNet frames into one vector (loses time).\n"
        "An LSTM reads the 10 frames in sequence — can it learn patterns the average destroys?",
        0.5, 1.2, 12.5, 0.7, size=17, color=GRAY)

    lstm_rows = [
        ("Property",      "Dense Head",          "LSTM Head"),
        ("Input",         "(1024,) mean-pooled", "(10, 1024) sequence"),
        ("Core layer",    "Dense 256 -> 128",    "LSTM 128"),
        ("Parameters",    "~296k",               "~599k"),
        ("Test accuracy", "99%",                 "99%"),
        ("Macro F1",      "0.96",                "0.95"),
        ("Glass F1",      "1.00",                "0.92"),
        ("Verdict",       "Simpler - ships",     "Ties, not better"),
    ]
    cxs = [0.5, 5.0, 9.2]
    cws = [4.5, 4.2, 4.0]
    y0 = 2.05
    for r_i, row in enumerate(lstm_rows):
        last = r_i == len(lstm_rows) - 1
        for cell, cx, cw in zip(row, cxs, cws):
            fcolor = (ACCENT if r_i == 0
                      else RGBColor(0x05, 0x25, 0x15) if last
                      else RGBColor(0x1a, 0x1a, 0x35) if r_i % 2 == 0
                      else RGBColor(0x15, 0x15, 0x2d))
            box(s, cx, y0 + r_i * 0.52, cw - 0.1, 0.49, fill=fcolor)
            col = ACCENT if r_i == 0 else (GREEN if last else WHITE)
            text_box(s, cell, cx + 0.08, y0 + r_i * 0.52 + 0.08, cw - 0.2, 0.36,
                     size=16, bold=(r_i == 0 or last), color=col)

    text_box(s,
        "Honest finding: the LSTM ties the Dense head and does not beat it — the emergency sounds are\n"
        "distinctive enough that averaging keeps the signal. Reporting this is good science, and it\n"
        "justifies shipping the smaller, simpler Dense head as the default.",
        0.5, 6.25, 12.5, 1.0, size=15, color=WHITE)

    # ── 9. OVERFITTING? ────────────────────────────────────────────────────────
    s = blank_slide(prs)
    bg(s, DARK)
    box(s, 0, 0, 0.08, 7.5, fill=ACCENT)
    text_box(s, "Is it Overfitting? No — Here's the Proof", 0.3, 0.25, 12, 0.8, size=34, bold=True)
    box(s, 0.3, 1.1, 12.7, 0.04, fill=ACCENT)

    splits = [("Train", "~99%", GREEN), ("Validation", "~98%", GREEN), ("Test", "99%", GREEN)]
    for i, (lbl, val, col) in enumerate(splits):
        x = 0.5 + i * 3.0
        box(s, x, 1.3, 2.6, 1.3, fill=RGBColor(0x1a,0x1a,0x35), line=col, line_width=Pt(2))
        text_box(s, val,  x+0.1, 1.35, 2.4, 0.7, size=36, bold=True, color=col, align=PP_ALIGN.CENTER)
        text_box(s, lbl,  x+0.1, 2.05, 2.4, 0.4, size=16,           color=GRAY, align=PP_ALIGN.CENTER)

    text_box(s, "Train ≈ Val ≈ Test — all within 1%.\nOverfitting = train high, val/test low. That gap does not exist here.",
             0.5, 2.8, 9.0, 0.8, size=19, color=WHITE)

    lc_path = config.RESULTS_DIR / "baseline" / "learning_curves.png"
    if lc_path.exists():
        s.shapes.add_picture(str(lc_path), Inches(9.5), Inches(1.2), Inches(3.6), Inches(2.8))

    add_bullet_slide_partial = [
        "YAMNet embeddings are FROZEN — Dense Head never sees raw audio, can't memorise noise",
        "1,394 training samples for 296k params — not underdetermined",
        "Only 2 missed predictions — car horn and clock alarm each missed 1/6 clips",
        "  These may be genuinely ambiguous clips, not model failure",
        "Consistent results across 3 independent data splits",
    ]
    y = 3.75
    for b in add_bullet_slide_partial:
        if b.startswith("  "):
            text_box(s, "  • " + b.strip(), 0.7, y, 12.2, 0.42, size=17, color=GRAY)
            y += 0.44
        else:
            text_box(s, "• " + b, 0.5, y, 12.5, 0.42, size=18, color=WHITE)
            y += 0.46

    # ── 10. EXPERIMENTS ────────────────────────────────────────────────────────
    s = blank_slide(prs)
    bg(s, DARK)
    box(s, 0, 0, 0.08, 7.5, fill=ACCENT)
    text_box(s, "Experiment Comparison", 0.3, 0.25, 12, 0.8, size=36, bold=True)
    box(s, 0.3, 1.1, 12.7, 0.04, fill=ACCENT)

    exps = [
        ("YAMNet Rules\n(no training)",  "89.3%", GRAY,   "Baseline: no ML"),
        ("Dense Head\nNo Dropout",       "99.3%", GREEN,  "BEST MODEL"),
        ("Dense Head\n+ Dropout + BN",   "96.0%", YELLOW, "Dropout hurt perf"),
    ]
    for i, (name, acc, col, note) in enumerate(exps):
        x = 0.4 + i * 4.3
        box(s, x, 1.3, 3.9, 2.2, fill=RGBColor(0x1a,0x1a,0x35), line=col, line_width=Pt(2))
        text_box(s, name, x+0.1, 1.35, 3.7, 0.85, size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        text_box(s, acc,  x+0.1, 2.2,  3.7, 0.8,  size=40, bold=True, color=col,  align=PP_ALIGN.CENTER)
        text_box(s, note, x+0.1, 3.05, 3.7, 0.4,  size=14,           color=GRAY, align=PP_ALIGN.CENTER)

    text_box(s, "Why did dropout hurt?",
             0.5, 3.7, 6, 0.45, size=22, bold=True, color=WHITE)
    text_box(s,
        "YAMNet embeddings are already very clean, structured features.\n"
        "There is no overfitting to prevent — dropout just randomly removes useful signal.\n"
        "Regularisation is only useful when the model is actually overfitting.",
        0.5, 4.2, 12.5, 1.1, size=18, color=GRAY)

    # ── 11. TFLITE ─────────────────────────────────────────────────────────────
    add_bullet_slide(prs, "TFLite Export — On-Device Deployment", [
        "Dense Head exported to TFLite with dynamic-range quantisation",
        "",
        "## Model Properties",
        "  Size: 302 KB  (target was 200 KB — slightly over, acceptable)",
        "  Inference: 46.6 ms per clip on CPU",
        "  Input: (1, 1024) float32 YAMNet embedding",
        "  Output: (1, 5) class probabilities",
        "",
        "## On-Device Pipeline (Android)",
        "  Microphone → VAD gate → YAMNet (on-device) → Dense Head (.tflite) → Alert",
        "  VAD = Voice Activity Detection — only runs ML when sound detected (~5% of time)",
        "  This keeps battery usage extremely low",
        "",
        "## Why only the Dense Head is exported",
        "  YAMNet has its own separate TFLite version on TF Hub",
        "  Our 302 KB model is only the classification head",
    ])

    # ── 12. IMPROVEMENTS ──────────────────────────────────────────────────────
    add_bullet_slide(prs, "Possible Improvements", [
        "## Short-term",
        "  Data augmentation — noise/pitch/stretch → more emergency clips for training",
        "  Cross-validation — replace single 70/15/15 split with 5-fold CV",
        "  Threshold tuning — tune per-class decision boundaries instead of argmax",
        "",
        "## Medium-term",
        "  Unfreeze top YAMNet layers — fine-tune with very low LR (~0.00001)",
        "  Add UrbanSound8K data — more real-world car horns and sirens",
        "  Real-time streaming — process 1-second sliding windows for faster response",
        "  VAD gating — energy-based silence detection before invoking ML",
        "",
        "## Android App (Bonus)",
        "  Port both YAMNet + Dense Head to Android via TFLite",
        "  Automatic volume ducking when emergency detected",
        "  Vibration + notification alert per class",
    ])

    # ── 13. SUMMARY ───────────────────────────────────────────────────────────
    s = blank_slide(prs)
    bg(s, DARK)
    box(s, 0, 0, 0.08, 7.5, fill=ACCENT)
    text_box(s, "Summary", 0.3, 0.25, 12, 0.8, size=40, bold=True)
    box(s, 0.3, 1.1, 12.7, 0.04, fill=ACCENT)

    summary_pts = [
        ("Problem",     "Earphone users miss life-critical emergency sounds",                               GRAY),
        ("Dataset",     "ESC-50 — 2000 clips mapped to 5 classes (4 emergency + ambient)",                  GRAY),
        ("Approach",    "Transfer learning: frozen YAMNet embeddings + trained Dense Head",                  WHITE),
        ("Key Result",  "99.3% test accuracy vs 89.3% rule-based, 57% YAMNet baseline on sirens",           GREEN),
        ("Dense Head",  "Its job: reduce ambient false alarms from 11% → 0%",                               ACCENT),
        ("Not overfit", "Train ≈ Val ≈ Test (all ~99%) — confirmed by learning curves",                     GREEN),
        ("Deployed",    "302 KB TFLite model, 46.6 ms inference, ready for Android",                       GRAY),
    ]
    y = 1.3
    for i, (key, val, col) in enumerate(summary_pts):
        box(s, 0.4, y, 2.0, 0.55, fill=ACCENT if i % 2 == 0 else RGBColor(0x30, 0x28, 0x80))
        text_box(s, key, 0.5, y + 0.08, 1.9, 0.4, size=15, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        text_box(s, val, 2.55, y + 0.08, 10.4, 0.42, size=16, color=col)
        y += 0.62

    # ── 14. DEMO ──────────────────────────────────────────────────────────────
    s = blank_slide(prs)
    bg(s, DARK)
    box(s, 0, 0, 0.08, 7.5, fill=GREEN)
    text_box(s, "Live Demo", 0.3, 0.8, 12, 1.0, size=52, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    text_box(s, "streamlit run app.py", 1.5, 2.1, 10, 0.8,
             size=32, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
    box(s, 1.4, 2.0, 10.5, 0.9, fill=RGBColor(0x0a,0x0a,0x1a), line=ACCENT, line_width=Pt(1))
    text_box(s, "→ http://localhost:8501", 1.5, 2.1, 10, 0.8,
             size=32, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
    text_box(s,
        "Upload any WAV file from data/ESC-50/audio/\n"
        "Model classifies in under 50 ms\n"
        "See YAMNet vs Dense Head comparison live",
        1.5, 3.2, 10, 1.2, size=22, color=GRAY, align=PP_ALIGN.CENTER)
    text_box(s, "🚨  📯  💥  ⏰  🌿", 1.5, 4.8, 10, 1.0, size=48, align=PP_ALIGN.CENTER)

    # ── SAVE ─────────────────────────────────────────────────────────────────
    config.ensure_dirs()
    out = config.RESULTS_DIR / "StreetSense_Presentation.pptx"
    prs.save(str(out))
    print(f"Saved -> {out}")
    return out


if __name__ == "__main__":
    build_ppt()
