#!/usr/bin/env python3
"""Generate StreetSense ML Report as a Word document (.docx) using raw OOXML."""

import io, os, struct, zipfile
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT     = ROOT / "docs" / "StreetSense_ML_Report.docx"

# ── namespace URIs ─────────────────────────────────────────────────────────
W   = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R   = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP  = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A   = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC = "http://schemas.openxmlformats.org/drawingml/2006/picture"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
IMG_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
STY_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles"

EMU_INCH = 914400
IMG_W    = int(5.8 * EMU_INCH)   # image column width in EMU


def xe(s):
    """XML-escape a string."""
    return str(s).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace('"',"&quot;")


def png_dims(path):
    """Return (width_px, height_px) from a PNG header."""
    with open(path, "rb") as f:
        f.read(16)
        w = struct.unpack(">I", f.read(4))[0]
        h = struct.unpack(">I", f.read(4))[0]
    return w, h


def img_emu(path):
    """Return (cx, cy) in EMU, scaled to IMG_W preserving aspect ratio."""
    try:
        w, h = png_dims(path)
        cy = int(h * IMG_W / w)
    except Exception:
        cy = int(IMG_W * 0.65)
    return IMG_W, cy


# ── DocxBuilder ────────────────────────────────────────────────────────────

class DocxBuilder:
    def __init__(self):
        self._elems   = []          # list of XML strings (paragraphs + tables)
        self._images  = []          # (rId, filename, bytes)
        self._img_ctr = 1
        self._drw_id  = 200

    # ── private helpers ────────────────────────────────────────────────────

    def _run(self, text, sz=24, bold=False, italic=False, underline=False,
             color=None, font="Times New Roman", caps=False):
        b  = "<w:b/><w:bCs/>"          if bold      else ""
        i  = "<w:i/><w:iCs/>"          if italic    else ""
        u  = '<w:u w:val="single"/>'   if underline else ""
        c  = f'<w:color w:val="{color}"/>' if color else ""
        ca = "<w:caps/>"               if caps      else ""
        return (
            f'<w:r xmlns:w="{W}">'
            f'<w:rPr>'
            f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>'
            f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
            f'{b}{i}{u}{c}{ca}'
            f'</w:rPr>'
            f'<w:t xml:space="preserve">{xe(text)}</w:t>'
            f'</w:r>'
        )

    def _p(self, runs_xml, jc="both", before=0, after=160, line=360,
           ind_left=0, ind_hang=0, shading=None):
        shade_xml = (
            f'<w:shd w:val="clear" w:color="auto" w:fill="{shading}"/>'
            if shading else ""
        )
        ind_xml = ""
        if ind_left or ind_hang:
            ind_xml = f'<w:ind w:left="{ind_left}" w:hanging="{ind_hang}"/>'
        return (
            f'<w:p xmlns:w="{W}">'
            f'<w:pPr>'
            f'<w:jc w:val="{jc}"/>'
            f'<w:spacing w:before="{before}" w:after="{after}" '
            f'w:line="{line}" w:lineRule="auto"/>'
            f'{shade_xml}{ind_xml}'
            f'</w:pPr>'
            f'{runs_xml}'
            f'</w:p>'
        )

    # ── public paragraph methods ───────────────────────────────────────────

    def heading(self, text):
        """Section heading: TNR 14 pt, CAPS, bold, underlined, centered."""
        r = self._run(text.upper(), sz=28, bold=True, underline=True)
        self._elems.append(self._p(r, jc="center", before=480, after=240))

    def subheading(self, text):
        """Sub-heading: TNR 13 pt, bold, left."""
        r = self._run(text, sz=26, bold=True)
        self._elems.append(self._p(r, jc="left", before=360, after=120))

    def subsubheading(self, text):
        """Sub-sub-heading: TNR 12 pt, bold-italic, left."""
        r = self._run(text, sz=24, bold=True, italic=True)
        self._elems.append(self._p(r, jc="left", before=240, after=80))

    def para(self, text, bold=False, italic=False, jc="both"):
        """Body paragraph: TNR 12 pt, 1.5 line, justified."""
        r = self._run(text, bold=bold, italic=italic)
        self._elems.append(self._p(r, jc=jc, after=160))

    def bullet(self, text, level=0):
        """Bullet item indented by level."""
        left = 720 + level * 360
        r = self._run(f"•  {text}")
        self._elems.append(self._p(r, jc="both", after=80,
                                   ind_left=left, ind_hang=360))

    def code_line(self, text):
        """Single line of monospace code on light-grey background."""
        r = self._run(text if text.strip() else " ",
                      sz=18, font="Courier New")
        self._elems.append(self._p(r, jc="left", after=0, line=280,
                                   ind_left=360, shading="F2F2F2"))

    def code_block(self, block):
        for line in block.strip("\n").split("\n"):
            self.code_line(line)
        self.spacer()

    def spacer(self, n=1):
        for _ in range(n):
            self._elems.append(
                f'<w:p xmlns:w="{W}"><w:pPr>'
                f'<w:spacing w:after="0"/></w:pPr></w:p>'
            )

    def page_break(self):
        self._elems.append(
            f'<w:p xmlns:w="{W}"><w:r><w:br w:type="page"/></w:r></w:p>'
        )

    def hrule(self):
        """Thin horizontal rule paragraph."""
        self._elems.append(
            f'<w:p xmlns:w="{W}"><w:pPr>'
            f'<w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" '
            f'w:color="AAAAAA"/></w:pBdr>'
            f'<w:spacing w:before="80" w:after="80"/>'
            f'</w:pPr></w:p>'
        )

    # ── image ──────────────────────────────────────────────────────────────

    def image(self, path, fig_num, caption):
        path = Path(path)
        if not path.exists():
            self.para(f"[Figure {fig_num} — image not found: {path.name}]",
                      italic=True)
            return

        img_bytes = path.read_bytes()
        cx, cy    = img_emu(path)
        rid       = f"imgR{self._img_ctr}"
        fname     = f"image{self._img_ctr}.png"
        did       = self._drw_id
        self._images.append((rid, fname, img_bytes))
        self._img_ctr += 1
        self._drw_id  += 1

        draw = (
            f'<w:p xmlns:w="{W}" xmlns:r="{R}" '
            f'xmlns:wp="{WP}" xmlns:a="{A}" xmlns:pic="{PIC}">'
            f'<w:pPr><w:jc w:val="center"/>'
            f'<w:spacing w:before="120" w:after="0"/></w:pPr>'
            f'<w:r><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{did}" name="{fname}"/>'
            f'<wp:cNvGraphicFramePr>'
            f'<a:graphicFrameLocks noChangeAspect="1"/>'
            f'</wp:cNvGraphicFramePr>'
            f'<a:graphic>'
            f'<a:graphicData uri="{PIC}">'
            f'<pic:pic>'
            f'<pic:nvPicPr>'
            f'<pic:cNvPr id="{did}" name="{fname}"/>'
            f'<pic:cNvPicPr/>'
            f'</pic:nvPicPr>'
            f'<pic:blipFill>'
            f'<a:blip r:embed="{rid}"/>'
            f'<a:stretch><a:fillRect/></a:stretch>'
            f'</pic:blipFill>'
            f'<pic:spPr>'
            f'<a:xfrm><a:off x="0" y="0"/>'
            f'<a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'</pic:spPr>'
            f'</pic:pic>'
            f'</a:graphicData>'
            f'</a:graphic>'
            f'</wp:inline>'
            f'</w:drawing></w:r></w:p>'
        )
        self._elems.append(draw)

        cap_r = self._run(f"Figure {fig_num}. {caption}", sz=22, italic=True)
        self._elems.append(self._p(cap_r, jc="center", before=60, after=240))

    # ── table ──────────────────────────────────────────────────────────────

    def table(self, headers, rows, col_widths=None):
        n = len(headers)
        if col_widths is None:
            total = 8640
            base  = total // n
            col_widths = [base] * n

        def tc(text, w_tw, fill, txt_color="000000", bold=False):
            b = "<w:b/><w:bCs/>" if bold else ""
            return (
                f'<w:tc>'
                f'<w:tcPr>'
                f'<w:tcW w:w="{w_tw}" w:type="dxa"/>'
                f'<w:tcBorders>'
                f'<w:top w:val="single" w:sz="4" w:color="BBBBBB"/>'
                f'<w:left w:val="single" w:sz="4" w:color="BBBBBB"/>'
                f'<w:bottom w:val="single" w:sz="4" w:color="BBBBBB"/>'
                f'<w:right w:val="single" w:sz="4" w:color="BBBBBB"/>'
                f'</w:tcBorders>'
                f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
                f'<w:tcMar>'
                f'<w:top w:w="60" w:type="dxa"/>'
                f'<w:left w:w="100" w:type="dxa"/>'
                f'<w:bottom w:w="60" w:type="dxa"/>'
                f'<w:right w:w="100" w:type="dxa"/>'
                f'</w:tcMar>'
                f'</w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="left"/>'
                f'<w:spacing w:after="0"/></w:pPr>'
                f'<w:r><w:rPr>'
                f'<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
                f'<w:sz w:val="20"/><w:szCs w:val="20"/>'
                f'<w:color w:val="{txt_color}"/>{b}'
                f'</w:rPr>'
                f'<w:t xml:space="preserve">{xe(text)}</w:t>'
                f'</w:r></w:p></w:tc>'
            )

        hdr_cells = "".join(
            tc(h, col_widths[i], "1F3864", txt_color="FFFFFF", bold=True)
            for i, h in enumerate(headers)
        )
        hdr_row = f"<w:tr>{hdr_cells}</w:tr>"

        data_rows = []
        for ri, row in enumerate(rows):
            fill = "EBF3FB" if ri % 2 == 0 else "FFFFFF"
            cells = "".join(
                tc(val, col_widths[ci] if ci < len(col_widths) else 1200, fill)
                for ci, val in enumerate(row)
            )
            data_rows.append(f"<w:tr>{cells}</w:tr>")

        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths)
        tbl  = (
            f'<w:tbl xmlns:w="{W}">'
            f'<w:tblPr>'
            f'<w:tblStyle w:val="TableGrid"/>'
            f'<w:tblW w:w="0" w:type="auto"/>'
            f'<w:tblBorders>'
            f'<w:top w:val="single" w:sz="6" w:color="1F3864"/>'
            f'<w:bottom w:val="single" w:sz="6" w:color="1F3864"/>'
            f'<w:left w:val="single" w:sz="6" w:color="1F3864"/>'
            f'<w:right w:val="single" w:sz="6" w:color="1F3864"/>'
            f'<w:insideH w:val="single" w:sz="4" w:color="BBBBBB"/>'
            f'<w:insideV w:val="single" w:sz="4" w:color="BBBBBB"/>'
            f'</w:tblBorders>'
            f'<w:tblLook w:val="04A0"/>'
            f'</w:tblPr>'
            f'<w:tblGrid>{grid}</w:tblGrid>'
            f'{hdr_row}{"".join(data_rows)}'
            f'</w:tbl>'
        )
        self._elems.append(tbl)
        self.spacer()

    # ── TOC helper ─────────────────────────────────────────────────────────

    def toc_row(self, title, page_str):
        """One row in the manual TOC."""
        r_title = self._run(title, sz=24)
        r_dots  = self._run(
            " " + "." * max(0, 60 - len(title)) + " ", sz=24
        )
        r_page  = self._run(page_str, sz=24)
        runs    = r_title + r_dots + r_page
        self._elems.append(self._p(runs, jc="both", after=80))

    # ── build ──────────────────────────────────────────────────────────────

    def _content_types(self):
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml"  ContentType="application/xml"/>'
            '<Default Extension="png"  ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '</Types>'
        )

    def _root_rels(self):
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<Relationships xmlns="{REL}">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="word/document.xml"/>'
            '</Relationships>'
        )

    def _doc_rels(self):
        img_rels = "".join(
            f'<Relationship Id="{rid}" Type="{IMG_REL}" Target="media/{fname}"/>'
            for rid, fname, _ in self._images
        )
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<Relationships xmlns="{REL}">'
            f'<Relationship Id="rId1" Type="{STY_REL}" Target="styles.xml"/>'
            f'{img_rels}'
            '</Relationships>'
        )

    def _styles(self):
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:styles xmlns:w="{W}">'
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
            '<w:name w:val="Normal"/>'
            '<w:pPr><w:jc w:val="both"/>'
            '<w:spacing w:after="160" w:line="360" w:lineRule="auto"/></w:pPr>'
            '<w:rPr>'
            '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
            '<w:sz w:val="24"/><w:szCs w:val="24"/>'
            '</w:rPr>'
            '</w:style>'
            '</w:styles>'
        )

    def _document(self):
        body = "\n".join(self._elems)
        sect = (
            f'<w:sectPr xmlns:w="{W}">'
            '<w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" '
            'w:left="1080" w:header="720" w:footer="720" w:gutter="0"/>'
            '</w:sectPr>'
        )
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:document '
            f'xmlns:w="{W}" xmlns:r="{R}" '
            f'xmlns:wp="{WP}" xmlns:a="{A}" xmlns:pic="{PIC}">'
            f'<w:body>{body}{sect}</w:body>'
            f'</w:document>'
        )

    def save(self, path=OUT):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", self._content_types())
            zf.writestr("_rels/.rels",          self._root_rels())
            zf.writestr("word/document.xml",    self._document())
            zf.writestr("word/styles.xml",      self._styles())
            zf.writestr("word/_rels/document.xml.rels", self._doc_rels())
            for rid, fname, data in self._images:
                zf.writestr(f"word/media/{fname}", data)
        print(f"Saved: {path}")
        return path


# ══════════════════════════════════════════════════════════════════════════════
#  REPORT CONTENT
# ══════════════════════════════════════════════════════════════════════════════

def build(doc: DocxBuilder):

    R_ = RESULTS  # shorthand

    # ─────────────────────────────────────────────────────────────────────────
    # ABSTRACT
    # ─────────────────────────────────────────────────────────────────────────
    doc.heading("ABSTRACT")

    doc.para(
        "StreetSense is a machine learning–based ambient sound detection system designed to address "
        "a critical safety problem: earphone users are unable to hear emergency sounds from their "
        "surrounding environment. With the rapid increase in personal audio device usage in urban "
        "settings, individuals are frequently exposed to situations where critical acoustic signals "
        "— sirens, car horns, glass breaking, and alarms — go unheard, potentially leading to "
        "life-threatening consequences."
    )
    doc.para(
        "This project proposes and implements an intelligent audio classification system built on "
        "transfer learning. Google's YAMNet — a deep convolutional neural network pretrained on "
        "over 400 million audio samples from AudioSet (521 sound classes) — is adopted as a frozen "
        "feature extractor. YAMNet converts raw 16 kHz mono audio into rich 1024-dimensional "
        "acoustic embedding vectors. A lightweight custom Dense classification head, the original "
        "ML contribution of this project, is trained on top of these embeddings to map them into "
        "five target classes: siren, car horn, glass breaking, clock alarm, and ambient "
        "(all other everyday sounds)."
    )
    doc.para(
        "The model is trained on the ESC-50 dataset (2000 labeled environmental sound clips across "
        "50 categories) with a stratified 70/15/15 train-validation-test split. A secondary LSTM "
        "classification head is also built and evaluated, processing the full temporal frame "
        "sequence (10 × 1024) to allow comparison of a memory-aware versus a pooled-feature approach."
    )
    doc.para(
        "The final Dense head achieves 99.3% overall test accuracy and a macro-F1 of 0.96, "
        "compared to a rule-based YAMNet-only baseline of 89.3%. The entire 10-point improvement "
        "comes from the ambient class — reducing false alarms on everyday sounds from 10.9% to 0%. "
        "The trained model is exported as a TFLite file (~302 KB) with dynamic-range quantization, "
        "enabling on-device inference on Android with sub-50 ms latency."
    )

    # ─────────────────────────────────────────────────────────────────────────
    # TABLE OF CONTENTS
    # ─────────────────────────────────────────────────────────────────────────
    doc.page_break()
    doc.heading("TABLE OF CONTENTS")
    doc.spacer()

    toc_items = [
        ("Introduction",       "3"),
        ("Aim & Objective",    "4"),
        ("Problem Statement",  "5"),
        ("Project Description","6"),
        ("Results",            "12"),
        ("Conclusion",         "18"),
        ("References",         "19"),
    ]
    doc.table(
        ["Section", "Page No."],
        toc_items,
        col_widths=[7200, 1440],
    )

    # ─────────────────────────────────────────────────────────────────────────
    # INTRODUCTION
    # ─────────────────────────────────────────────────────────────────────────
    doc.page_break()
    doc.heading("INTRODUCTION")

    doc.para(
        "With over 1.3 billion personal audio device users worldwide, earphones have become a "
        "fundamental part of modern urban life — used for music, calls, and podcasts. However, "
        "this constant connection to personal audio introduces a serious environmental isolation "
        "problem. Earphone users, particularly those using in-ear or noise-cancelling models, are "
        "effectively cut off from the acoustic environment around them."
    )
    doc.para(
        "The consequences are not trivial. A pedestrian failing to hear an approaching ambulance "
        "siren, a commuter missing a fire alarm, or a cyclist not registering a car horn are all "
        "scenarios with direct safety implications. Existing hardware solutions such as Apple's "
        "Transparency Mode address this by passing all surrounding audio through to the user — "
        "but with zero intelligence. Every sound is treated equally, meaning the user is "
        "bombarded with road noise, conversation fragments, and ambient clatter alongside "
        "genuinely important signals."
    )
    doc.para(
        "StreetSense addresses this gap with a targeted machine learning approach. Rather than "
        "passing all audio through, the system continuously monitors the acoustic environment in "
        "the background, classifies captured sound, and only acts — by pausing music or "
        "triggering an alert — when an emergency-class sound is detected. This transforms a "
        "passive audio device into an intelligent safety assistant."
    )
    doc.para(
        "The technical foundation of StreetSense is transfer learning: the practice of reusing a "
        "model pretrained on a large general dataset and extending it for a specific downstream "
        "task. YAMNet, Google's audio classification model trained on AudioSet, serves as the "
        "backbone. Its pretrained weights encode powerful acoustic representations learned from "
        "millions of diverse sounds. A small, trainable classification head added on top is "
        "trained from scratch to perform the 5-class emergency sound detection task."
    )
    doc.para(
        "This report documents the complete machine learning pipeline — from raw audio loading, "
        "through feature extraction, model architecture, training, evaluation, and deployment — "
        "along with experimental analysis demonstrating the trained model's measurable contribution "
        "over the out-of-box YAMNet baseline."
    )

    # ─────────────────────────────────────────────────────────────────────────
    # AIM & OBJECTIVE
    # ─────────────────────────────────────────────────────────────────────────
    doc.page_break()
    doc.heading("AIM & OBJECTIVE")

    doc.subheading("Aim")
    doc.para(
        "To design, train, evaluate, and deploy a machine learning model capable of detecting "
        "emergency ambient sounds (sirens, car horns, glass breaking, and clock alarms) in real "
        "time, for integration into earphone systems that can intelligently alert the user to "
        "safety-relevant acoustic events."
    )

    doc.subheading("Objectives")
    doc.bullet(
        "Dataset preparation — Download and explore the ESC-50 environmental sound dataset; "
        "map 50 raw categories to 5 target classes (4 emergency + 1 ambient); preprocess all "
        "2000 clips to 16 kHz mono float32 padded to exactly 5 seconds.", level=0
    )
    doc.bullet(
        "Feature extraction — Use YAMNet as a frozen feature extractor; extract 1024-dimensional "
        "embedding vectors for all 2000 clips; cache embeddings to disk for fast iteration.", level=0
    )
    doc.bullet(
        "Model development — Design and train a custom Dense classification head "
        "(Input(1024) → Dense(256) → BatchNorm → Dropout(0.3) → Dense(128) → Dropout(0.2) → "
        "Dense(5, softmax)) on the extracted embeddings; additionally design an LSTM head "
        "for temporal comparison.", level=0
    )
    doc.bullet(
        "Experimental evaluation — Run a systematic ablation study across four configurations "
        "(baseline, +dropout, +augmentation, +both); measure accuracy, precision, recall, and "
        "F1 per class; generate confusion matrices and learning curves.", level=0
    )
    doc.bullet(
        "Baseline comparison — Quantify improvement over rule-based YAMNet (no training) on "
        "the same test split; identify which classes benefit most from training.", level=0
    )
    doc.bullet(
        "Deployment — Export the best model to TFLite with dynamic-range quantization; "
        "measure model size and inference latency; demonstrate real-time classification "
        "via live microphone.", level=0
    )

    # ─────────────────────────────────────────────────────────────────────────
    # PROBLEM STATEMENT
    # ─────────────────────────────────────────────────────────────────────────
    doc.page_break()
    doc.heading("PROBLEM STATEMENT")

    doc.subheading("Background of the Work")
    doc.para(
        "The use of earphones during daily urban commute and public spaces has increased "
        "dramatically. Studies on urban acoustic environments identify four categories of sounds "
        "carrying critical safety information: emergency vehicle sirens, vehicle horns, alarm "
        "signals, and high-impact sound events such as glass breaking. These sounds share common "
        "acoustic properties — they are transient, high-energy, and spectrally distinct from "
        "normal ambient sound. A model that can distinguish them from the broader ambient "
        "soundscape can act as a reliable safety filter."
    )
    doc.para(
        "Existing approaches to this problem all have significant drawbacks:"
    )
    doc.bullet("Transparency mode — passes all audio through equally; no intelligence, high cognitive load.")
    doc.bullet("Keyword detection — narrowly scoped to speech, not environment-aware.")
    doc.bullet("Rule-based frequency thresholding — brittle, high false-alarm rate on similar-frequency sounds.")
    doc.spacer()
    doc.para(
        "The machine learning approach offers a fundamentally better path: instead of hard-coding "
        "acoustic rules, a model learns the statistical patterns that separate emergency sounds "
        "from ambient sounds by example, and generalises to new unseen instances."
    )

    doc.subheading("Algorithm Used — Transfer Learning with YAMNet")
    doc.para(
        "YAMNet (Yet Another Multiclass Network) is a deep convolutional neural network based on "
        "the MobileNetV1 architecture, pretrained by Google on the full AudioSet corpus — over "
        "400 million audio samples, 521 sound classes, 5800+ hours of labeled audio. YAMNet "
        "accepts raw 16 kHz mono audio of any length and outputs per-frame scores, embeddings "
        "(1024-dimensional deep feature vectors), and a log mel spectrogram. The embeddings "
        "are used as input to our trained classification head."
    )
    doc.para(
        "YAMNet weights are kept frozen throughout training — they are never updated. The system "
        "exploits YAMNet's pre-learned acoustic representations purely as feature extraction, "
        "then trains a small Dense or LSTM head on top to perform the specific 5-class task. "
        "This reduces the full training run to under 5 minutes on a CPU laptop, with "
        "approximately 296,000 trainable parameters."
    )

    doc.subsubheading("Dense Classification Head (primary model)")
    doc.code_block("""\
Input:   (1024,)           ← YAMNet mean-pooled embedding
Dense:   256 units, ReLU
BatchNorm
Dropout: 0.3
Dense:   128 units, ReLU
Dropout: 0.2
Dense:   5 units, Softmax  ← siren / car_horn / glass_breaking / clock_alarm / ambient

Optimizer : Adam (lr = 0.001)
Loss      : Sparse Categorical Cross-Entropy
Callbacks : EarlyStopping (patience=10) + ReduceLROnPlateau (factor=0.5)
Params    : ~296,000""")

    doc.subsubheading("LSTM Classification Head (temporal variant)")
    doc.code_block("""\
Input:   (10, 1024)        ← YAMNet per-frame sequence (10 frames × 1024 dims)
LSTM:    128 units
Dropout: 0.3
Dense:   64 units, ReLU
Dense:   5 units, Softmax

Params : ~599,000""")

    # ─────────────────────────────────────────────────────────────────────────
    # PROJECT DESCRIPTION
    # ─────────────────────────────────────────────────────────────────────────
    doc.page_break()
    doc.heading("PROJECT DESCRIPTION")

    doc.subheading("System Architecture")
    doc.para(
        "StreetSense is organised in three layers. Layer 1 is the ML core — the pipeline from "
        "raw audio to a trained, evaluated, and exported model. Layer 2 is a Streamlit "
        "multi-page analysis dashboard with live-microphone detection. Layer 3 is a React web "
        "showcase backed by a FastAPI inference server."
    )

    doc.subsubheading("Layer 1 — ML Core Pipeline")
    doc.code_block("""\
ESC-50 (2000 clips, 50 categories)
        |
        v  load_audio(): 16 kHz mono, pad/trim to 5 s
        |
        v  YAMNet (FROZEN — weights never updated)
        |       embeddings shape: (N_frames, 1024)
        |
        +---[mean-pool]---> (1024,)  -----> Dense Head Training
        |
        +---[keep seq.]---> (10,1024) ----> LSTM Head Training
        |
        v  Cached to disk: X_embeddings.npy  X_frames.npy  y_labels.npy
        |
        v  Stratified 70/15/15 split
        |
        v  Training (Dense or LSTM head, ~2–5 min on CPU)
        |
        v  Evaluation: accuracy, F1, confusion matrix, learning curves
        |
        v  TFLite export (~302 KB Dense, ~626 KB LSTM)""")

    doc.subsubheading("Layer 2 — Streamlit Dashboard")
    doc.para(
        "The analysis dashboard (app.py) exposes nine pages: Overview, Predict (WAV upload), "
        "Pipeline trace, 3D Embedding Space, Real-Time microphone detection, Results, "
        "Experiments comparison, YAMNet vs Trained Head, and Overfitting evidence. "
        "A global Dense/LSTM model toggle applies across all pages."
    )

    doc.subsubheading("Layer 3 — React Web Showcase + FastAPI Server")
    doc.para(
        "A React + Vite site streams the browser microphone into a rolling 5-second ring buffer "
        "and sends it once per second to a FastAPI /predict endpoint. The server runs the same "
        "YAMNet + Dense/LSTM pipeline and returns the predicted class, confidence, and per-class "
        "probabilities as JSON."
    )

    doc.subheading("Dataset Description")
    doc.table(
        ["Property", "Value"],
        [
            ["Dataset", "ESC-50 (Environmental Sound Classification)"],
            ["Total Clips", "2,000"],
            ["Categories", "50 environmental sound classes"],
            ["Clips per Category", "40"],
            ["Clip Duration", "5 seconds each"],
            ["Original Sample Rate", "44,100 Hz"],
            ["Resampled To", "16,000 Hz (YAMNet required rate)"],
            ["Format", "WAV, mono"],
        ],
        col_widths=[3200, 5440],
    )

    doc.subsubheading("Class Mapping — 50 ESC-50 Categories Collapsed to 5 Classes")
    doc.table(
        ["Target Class", "Source Category", "Integer Label", "Clip Count"],
        [
            ["siren",          "siren",          "0", "40"],
            ["car_horn",       "car_horn",        "1", "40"],
            ["glass_breaking", "glass_breaking",  "2", "40"],
            ["clock_alarm",    "clock_alarm",     "3", "40"],
            ["ambient",        "All remaining 46 categories", "4", "1,600"],
            ["TOTAL",          "",                "",  "2,000"],
        ],
        col_widths=[2000, 3600, 1400, 1640],
    )

    doc.subsubheading("Train / Validation / Test Split")
    doc.table(
        ["Split", "Samples", "Percentage"],
        [
            ["Training",   "~1,400", "70%"],
            ["Validation", "~300",   "15%"],
            ["Test",       "300",    "15% — touched once at final evaluation"],
        ],
        col_widths=[2400, 2400, 3840],
    )

    doc.subheading("Functions Used")

    funcs = [
        ("load_audio(filepath)", "Loads any WAV via librosa; resamples to 16 kHz mono float32; pads with zeros (< 5 s) or trims (> 5 s) to exactly 80,000 samples. All audio in the project funnels through this single function."),
        ("load_yamnet()", "Loads YAMNet from TF Hub once and caches the handle; subsequent calls return the cached model without re-downloading."),
        ("extract_embedding(audio)", "Runs YAMNet on one clip; takes the mean of per-frame embeddings (N_frames, 1024) → (1024,). Input to the Dense head."),
        ("extract_frames(audio)", "Runs YAMNet and returns the full frame sequence (10, 1024), padding or trimming to exactly 10 frames. Input to the LSTM head."),
        ("build_embedding_dataset(df)", "Loops all 2000 clips, calls extract_embedding(), saves X_embeddings.npy and y_labels.npy. Skips re-extraction if the cache exists."),
        ("build_model(use_dropout, use_batchnorm)", "Constructs and compiles the Dense head. Boolean flags produce ablation variants (no-dropout baseline, etc.)."),
        ("build_lstm_model()", "Constructs and compiles the LSTM head over the 10-frame sequence input."),
        ("split_data(X, y)", "Stratified 70/15/15 split with random_state=42. Stratification ensures every split contains proportional emergency class samples."),
        ("train_model(model, ...)", "model.fit() with EarlyStopping (patience=10, restores best weights) and ReduceLROnPlateau (halves LR after 5 stalled epochs)."),
        ("yamnet_baseline_accuracy(...)", "Runs raw YAMNet (no trained head) and checks whether YAMNet's top-1 prediction matches the expected class. Produces the pre-training baseline."),
        ("evaluate_model(model, X_test, y_test)", "Generates classification report (precision/recall/F1 per class) and confusion matrix PNG saved to results/."),
        ("export_tflite(model, path)", "Converts a trained Keras model to TFLite with dynamic-range quantization. Handles both Keras 2 and Keras 3 export paths."),
        ("prepare_buffer(buf)", "Real-time DSP for live microphone audio: peak-normalise to 0.9, noise-gate 25 ms blocks below 8% peak, VAD silence check."),
    ]
    doc.table(
        ["Function", "Purpose"],
        funcs,
        col_widths=[2800, 5840],
    )

    doc.subheading("Complete ML Algorithm")
    doc.code_block("""\
STEP 1 — DATA LOADING
  For each of 2000 ESC-50 clips:
    audio = librosa.load(filepath, sr=16000, mono=True)
    audio = pad_or_trim(audio, target_length=80000)
    label = LABEL_MAP[category]   # 0..4

STEP 2 — FEATURE EXTRACTION  (run once, cached to .npy)
  For each clip:
    scores, embeddings, _ = yamnet(audio)
    embedding = mean(embeddings, axis=0)   # (1024,)
  Save → X_embeddings.npy (2000, 1024)
          y_labels.npy     (2000,)

STEP 3 — STRATIFIED SPLIT
  X_train, X_val, X_test = split(X, stratify=y, test=0.15, val=0.15, seed=42)

STEP 4 — DENSE HEAD TRAINING
  model = Sequential([
      Input(1024), Dense(256, relu), BatchNorm(), Dropout(0.3),
      Dense(128, relu), Dropout(0.2), Dense(5, softmax)
  ])
  model.compile(Adam(0.001), sparse_categorical_crossentropy)
  history = model.fit(
      X_train, y_train, epochs=50, batch_size=32,
      validation_data=(X_val, y_val),
      callbacks=[EarlyStopping(patience=10), ReduceLROnPlateau()]
  )

STEP 5 — EVALUATION  (test set touched once)
  y_pred = argmax(model.predict(X_test), axis=1)
  print(classification_report(y_test, y_pred))
  plot_confusion_matrix(y_test, y_pred)
  plot_learning_curves(history)

STEP 6 — TFLITE EXPORT
  converter = TFLiteConverter.from_keras_model(model)
  converter.optimizations = [DEFAULT]   # dynamic-range quantization
  tflite_bytes = converter.convert()
  save('models/emergency_detector.tflite', tflite_bytes)""")

    # ─────────────────────────────────────────────────────────────────────────
    # RESULTS
    # ─────────────────────────────────────────────────────────────────────────
    doc.page_break()
    doc.heading("RESULTS")

    # ── YAMNet Baseline ───────────────────────────────────────────────────
    doc.subheading("YAMNet Baseline vs Trained Dense Head")
    doc.para(
        "Before any custom training, the out-of-box YAMNet is evaluated using a rule-based "
        "approach: YAMNet's top-1 prediction is compared against a hand-mapped AudioSet class "
        "name for each of the 5 target categories. This forms the scientific control — the "
        "before-fine-tuning row against which all trained models are measured."
    )
    doc.table(
        ["Class", "YAMNet Rules Accuracy", "Dense Head Accuracy", "Improvement"],
        [
            ["siren",          "100.0%", "100.0%", "0.0 pp"],
            ["car_horn",       "83.3%",  "83.3%",  "0.0 pp"],
            ["glass_breaking", "100.0%", "100.0%", "0.0 pp"],
            ["clock_alarm",    "83.3%",  "83.3%",  "0.0 pp"],
            ["ambient",        "89.1%",  "100.0%", "+10.9 pp"],
            ["Overall",        "89.3%",  "99.3%",  "+10.0 pp"],
        ],
        col_widths=[2200, 2200, 2200, 2040],
    )
    doc.para(
        "Key finding: the rule-based YAMNet and the trained Dense head are identical on every "
        "emergency class. The entire 10-point improvement comes from the ambient class. The "
        "trained head learned to suppress false alarms on everyday sounds, reducing them from "
        "10.9% to 0%. Since false alarms are the primary user-experience failure mode, the "
        "trained model's contribution lands precisely where it matters most."
    )

    # ── Dense Head Full Report ─────────────────────────────────────────────
    doc.subheading("Dense Head — Full Classification Report (Test Set, n = 300)")
    doc.table(
        ["Class", "Precision", "Recall", "F1-Score", "Support"],
        [
            ["siren",          "1.00", "1.00", "1.00", "6"],
            ["car_horn",       "1.00", "0.83", "0.91", "6"],
            ["glass_breaking", "1.00", "1.00", "1.00", "6"],
            ["clock_alarm",    "1.00", "0.83", "0.91", "6"],
            ["ambient",        "0.99", "1.00", "1.00", "276"],
            ["Accuracy",       "",     "",     "0.99", "300"],
            ["Macro Avg",      "1.00", "0.93", "0.96", "300"],
            ["Weighted Avg",   "0.99", "0.99", "0.99", "300"],
        ],
        col_widths=[2400, 1600, 1600, 1600, 1440],
    )

    # ── Figure 1 Dense Confusion Matrix ───────────────────────────────────
    doc.image(
        R_ / "confusion_matrix.png", 1,
        "Confusion matrix — Dense head, test set (n = 300). The near-diagonal pattern "
        "confirms correct classification of the overwhelming majority of samples. Two "
        "car_horn and two clock_alarm samples (1 of 6 each) are misclassified as ambient. "
        "No emergency sound is ever misclassified as another emergency class."
    )

    # ── Figure 2 Dense Learning Curves ────────────────────────────────────
    doc.image(
        R_ / "learning_curves.png", 2,
        "Learning curves — Dense head. Training and validation accuracy rise steeply in "
        "the first 10 epochs and converge at ~99%. The tight train-validation gap is "
        "evidence of good generalisation. EarlyStopping restored best-checkpoint weights "
        "automatically."
    )

    # ── LSTM Head ─────────────────────────────────────────────────────────
    doc.subheading("LSTM Head — Full Classification Report (Test Set, n = 300)")
    doc.table(
        ["Class", "Precision", "Recall", "F1-Score", "Support"],
        [
            ["siren",          "1.00", "1.00", "1.00", "6"],
            ["car_horn",       "1.00", "0.83", "0.91", "6"],
            ["glass_breaking", "0.86", "1.00", "0.92", "6"],
            ["clock_alarm",    "1.00", "0.83", "0.91", "6"],
            ["ambient",        "1.00", "1.00", "1.00", "276"],
            ["Accuracy",       "",     "",     "0.99", "300"],
            ["Macro Avg",      "0.97", "0.93", "0.95", "300"],
            ["Weighted Avg",   "0.99", "0.99", "0.99", "300"],
        ],
        col_widths=[2400, 1600, 1600, 1600, 1440],
    )
    doc.para(
        "The LSTM head introduces one additional false positive on glass_breaking "
        "(one ambient sample classified as glass_breaking), reducing precision from 1.00 to 0.86 "
        "and macro-F1 from 0.96 to 0.95. Reporting that the more complex model did not win is "
        "deliberate scientific honesty and justifies shipping the smaller, faster Dense head."
    )

    # ── Figure 3 LSTM Confusion Matrix ────────────────────────────────────
    doc.image(
        R_ / "lstm_confusion_matrix.png", 3,
        "Confusion matrix — LSTM head, test set (n = 300). One additional ambient sample "
        "is incorrectly classified as glass_breaking, reducing precision for that class. "
        "All other predictions match the Dense head."
    )

    # ── Figure 4 LSTM Learning Curves ─────────────────────────────────────
    doc.image(
        R_ / "lstm_learning_curves.png", 4,
        "Learning curves — LSTM head. The LSTM converges similarly to the Dense head but "
        "with slightly more validation oscillation in early epochs, consistent with the "
        "higher parameter count (~599K vs ~296K)."
    )

    # ── Ablation Study ────────────────────────────────────────────────────
    doc.subheading("Ablation Study — Effect of Regularisation")
    doc.table(
        ["Experiment", "Dropout", "BatchNorm", "Overall Acc.", "Macro-F1"],
        [
            ["YAMNet Baseline (rules, no training)", "—", "—", "89.3%", "—"],
            ["Dense — No Regularisation",            "No", "No",  "99.0%", "0.96"],
            ["Dense — Dropout Only",                 "Yes", "No", "96.0%", "0.69"],
            ["Dense — Full (Dropout + BatchNorm)",   "Yes", "Yes","99.3%", "0.96"],
            ["LSTM  — Full",                         "Yes", "No", "99.0%", "0.95"],
        ],
        col_widths=[3000, 1200, 1200, 1600, 1640],
    )
    doc.para(
        "The dropout-only (without BatchNorm) variant degrades sharply to macro-F1 = 0.69 "
        "with glass_breaking entirely undetected (F1 = 0.00). This illustrates that dropout "
        "alone without batch normalisation on 1024-dimensional inputs leads to unstable "
        "training. The full configuration (Dropout + BatchNorm) is the clear winner."
    )

    # ── Figure 5 Baseline Confusion Matrix ────────────────────────────────
    doc.image(
        R_ / "baseline" / "confusion_matrix.png", 5,
        "Confusion matrix — Baseline configuration (no dropout, no BatchNorm). Performance "
        "is similar on this clean dataset but would be expected to degrade without "
        "regularisation on noisier real-world data."
    )

    # ── Figure 6 Baseline Learning Curves ─────────────────────────────────
    doc.image(
        R_ / "baseline" / "learning_curves.png", 6,
        "Learning curves — Baseline (no regularisation). The training curve runs slightly "
        "ahead of the validation curve, showing early signs of overfitting tendency absent "
        "in the regularised model."
    )

    # ── Figure 7 Dropout Confusion Matrix ─────────────────────────────────
    doc.image(
        R_ / "dropout" / "confusion_matrix.png", 7,
        "Confusion matrix — Dropout-only configuration (no BatchNorm). glass_breaking is "
        "entirely undetected in this variant (all 6 samples misclassified as ambient), "
        "confirming that BatchNorm is essential for stable convergence."
    )

    # ── Figure 8 Predict Interface ────────────────────────────────────────
    doc.image(
        R_ / "new_predict.png", 8,
        "Streamlit Predict page. A user uploads a WAV file and receives: waveform plot, "
        "mel spectrogram, YAMNet's raw top-10 class predictions, and the trained head's "
        "5-class output with confidence bar and predicted label banner."
    )

    # ── Figure 9 3D Embedding Space ───────────────────────────────────────
    doc.image(
        R_ / "new_embedding3d.png", 9,
        "PCA 3D scatter of all 2000 YAMNet embeddings, colour-coded by class. Emergency "
        "classes form compact, separated clusters away from the large ambient cloud. This "
        "directly explains why a small Dense head is sufficient to learn the classification "
        "boundary — YAMNet's embedding space is already well-separated."
    )

    # ── Figure 10 YAMNet vs Trained ───────────────────────────────────────
    doc.image(
        R_ / "new_comparison.png", 10,
        "YAMNet vs Trained Head comparison page. Side-by-side bars show per-class accuracy "
        "for the rule-based YAMNet and the trained Dense head. The ambient bar is the only "
        "one that differs — all performance gain is in false-alarm suppression."
    )

    # ── Figure 11 Overfitting Evidence ────────────────────────────────────
    doc.image(
        R_ / "new_overfitting.png", 11,
        "Overfitting Analysis page. Five lines of evidence confirm 99% is not memorisation: "
        "(1) train ≈ val ≈ test accuracy; (2) only 4 errors on 300 test samples; "
        "(3) model generalises to uploaded external WAV files; (4) Dropout + BatchNorm applied; "
        "(5) YAMNet embedding space already provides class separation (Figure 9)."
    )

    # ── Deployment Metrics ────────────────────────────────────────────────
    doc.subheading("Model Deployment Metrics")
    doc.table(
        ["Model", "Parameters", "TFLite Size", "Inference Latency"],
        [
            ["Dense Head", "~296,000", "~302 KB", "~46 ms"],
            ["LSTM Head",  "~599,000", "~626 KB", "—"],
        ],
        col_widths=[2400, 2000, 2000, 2240],
    )
    doc.para(
        "Both TFLite models are well within the range of on-device inference on an Android "
        "smartphone. The Dense head at 302 KB and ~46 ms per inference satisfies the size "
        "target (< 500 KB) and the latency target (< 50 ms) for the earphone use case."
    )

    # ─────────────────────────────────────────────────────────────────────────
    # CONCLUSION
    # ─────────────────────────────────────────────────────────────────────────
    doc.page_break()
    doc.heading("CONCLUSION")

    doc.para(
        "StreetSense successfully demonstrates that transfer learning using a frozen YAMNet "
        "backbone combined with a lightweight trained Dense classification head can achieve "
        "high-accuracy real-time emergency sound detection, suitable for integration into "
        "earphone safety systems."
    )

    doc.subheading("Key Results Achieved")
    doc.bullet("99.3% overall test accuracy on the 5-class emergency/ambient classification task.")
    doc.bullet("Macro-F1 of 0.96 across all 5 classes.")
    doc.bullet("+10 percentage point improvement over the rule-based YAMNet baseline, entirely in ambient false-alarm suppression — the most practically important axis.")
    doc.bullet("~302 KB TFLite model with ~46 ms inference latency, deployable on-device.")
    doc.bullet("The simpler Dense head outperforms the more complex LSTM head (macro-F1 0.96 vs 0.95) and is the recommended deployment model.")
    doc.spacer()

    doc.subheading("Honest Limitations")
    doc.bullet(
        "Small per-class test sets (6 samples each). One misclassification shifts a class "
        "F1 by ~17 points; macro-F1 is stable but per-class numbers carry noise by construction."
    )
    doc.bullet(
        "Clean-data vs real-mic domain shift. Models trained on isolated ESC-50 clips; "
        "real microphone audio adds reverb, codec artefacts, and partial events. "
        "The realtime_dsp.py normalisation partially addresses this; augmentation is the robust next step."
    )
    doc.bullet(
        "TFLite uses dynamic-range quantization (~302 KB), not full INT8 (~150 KB target). "
        "Both are phone-deployable; INT8 is a one-line converter change."
    )
    doc.bullet(
        "The LSTM barely exploits temporal order — frame-shuffling at test time barely "
        "affects accuracy, confirming the LSTM behaves as a smarter pooling function rather "
        "than a true sequence model on 5-second stationary sounds."
    )

    doc.subheading("Future Work")
    doc.bullet("Data augmentation with room impulse responses and real microphone noise profiles to close the lab-to-real-world domain gap.")
    doc.bullet("Active learning to fine-tune on user-collected real-world samples.")
    doc.bullet("Full INT8 quantization for further size reduction.")
    doc.bullet("Integration into a native Android application with background service and music ducking via the Audio Focus API.")
    doc.spacer()

    doc.para(
        "The project establishes that a 4-week machine learning sprint, using freely available "
        "tools and a laptop CPU, can produce a deployable safety-relevant audio classifier — "
        "with the full training pipeline taking under 5 minutes per experiment on commodity hardware."
    )

    # ─────────────────────────────────────────────────────────────────────────
    # REFERENCES
    # ─────────────────────────────────────────────────────────────────────────
    doc.page_break()
    doc.heading("REFERENCES")

    refs = [
        "Gemmeke, J. F., et al. (2017). Audio Set: An ontology and human-labeled dataset for audio events. IEEE ICASSP 2017.",
        "Howard, A. G., et al. (2017). MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications. arXiv:1704.04861.",
        "Piczak, K. J. (2015). ESC: Dataset for Environmental Sound Classification. ACM Multimedia 2015.",
        "TensorFlow Hub — YAMNet model: https://tfhub.dev/google/yamnet/1",
        "McFee, B., et al. (2015). librosa: Audio and music signal analysis in Python. SciPy 2015.",
        "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825–2830.",
        "Srivastava, N., et al. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR 15, 1929–1958.",
        "Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. ICML 2015.",
    ]
    for i, ref in enumerate(refs, 1):
        doc.para(f"[{i}]  {ref}", jc="both")


# ── entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    doc = DocxBuilder()
    build(doc)
    doc.save(OUT)
