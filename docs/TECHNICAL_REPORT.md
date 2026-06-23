# StreetSense / Audio Aura — Technical Report & Codebase Map

> **What this document is.** A complete, file-by-file walkthrough of the whole
> project: what every folder and file is, what it does, how the pieces connect,
> and the exact commands to run each part. It is written so that if a teacher
> points at *any* file and asks "what is this and why is it here?", the answer
> is on this page.
>
> **Companion document.** `docs/ML_MODEL_RATIONALE.md` explains the *machine-learning
> decisions* (why YAMNet, why frozen, why Dense vs LSTM, baseline comparison,
> viva script). This document explains the *code and architecture*. Read the
> rationale doc for "why the ML", read this one for "what the files are".
>
> **One honest framing note.** The ML pipelin999e (`src/`, `scripts/`, the notebook)
> was designed and built deliberately. The two frontends (`app.py` Streamlit
> dashboard and the `web/` React site) and the real-time microphone integration
> were built rapidly ("vibe coded") on top of that core. This report documents
> what actually exists today, verified by reading every file — not what was
> planned.

---

## 0. The one-paragraph summary

StreetSense detects emergency sounds (siren, car horn, glass breaking, clock
alarm) versus everyday "ambient" sound, for earphone users who would otherwise
miss them. It uses **transfer learning**: Google's pretrained **YAMNet** is
frozen and used only to turn 5-second audio clips into 1024-dimensional
"embeddings"; a small **classification head** that *we* train sits on top and
maps those embeddings to 5 classes. There are two interchangeable heads — a
**Dense** head (the production pick) and an **LSTM** head (the temporal variant)
— and a rule-based YAMNet baseline used as the scientific control. The trained
head reaches ~99% test accuracy vs 89.3% for the baseline, and the gap is
entirely the ambient (false-alarm-suppression) class. The model exports to a
~300 KB **TFLite** file for on-device use. Around this core there are two
frontends and a live-microphone inference path.

---

## 1. Top-level folder structure

```
audio aura/
├── CLAUDE.md                  Original project brief / locked plan (the spec)
├── README.md                  Quick-start: install, download data, run pipeline, run apps
├── requirements.txt           All Python dependencies (ML + both frontends + API)
├── .gitignore                 Excludes datasets, models, results, caches from git
│
├── src/                       ★ The importable ML pipeline (the real ML code)
│   ├── config.py              Single source of truth: paths, classes, hyperparameters
│   ├── data.py                Load ESC-50 metadata + load/resample audio clips
│   ├── embeddings.py          Run frozen YAMNet → cache embeddings / frame sequences
│   ├── augment.py             Optional audio augmentation (noise/stretch/pitch)
│   ├── model.py               The two trainable heads: build_model() + build_lstm_model()
│   ├── train.py               Stratified split + training loop with callbacks
│   ├── evaluate.py            YAMNet baseline, classification report, confusion matrix
│   ├── export_tflite.py       Convert a trained head to a quantized .tflite file
│   ├── realtime_dsp.py        Mic-audio preprocessing shared by both live frontends
│   ├── ui/                    Shared Streamlit UI layer (theme, loaders, components)
│   └── __init__.py
│
├── app_pages/                 ★ One module per Streamlit page (the dashboard pages)
│   ├── overview.py            Project summary + headline metrics
│   ├── predict.py             Upload a WAV → waveform, spectrogram, model output
│   ├── pipeline.py            Step-by-step trace of one clip through the pipeline
│   ├── embedding_space.py     3D PCA scatter of all 2000 embeddings
│   ├── realtime.py            Live microphone detection (Streamlit, via sounddevice)
│   ├── results.py             Final test-set metrics (Dense vs LSTM tabs)
│   ├── experiments.py         All training experiments compared
│   ├── yamnet_vs_head.py      Rule-based YAMNet vs trained head comparison
│   └── overfitting.py         Evidence the 99% isn't memorisation
│
├── app.py                     ★ Streamlit entry point (st.navigation over app_pages/)
├── dashboard.py               Deprecated alias → just imports and runs app.py
│
├── server/
│   └── api.py                 ★ FastAPI inference server for the React web app
│
├── web/                       ★ The React + Vite "Audio Aura" showcase site
│   ├── index.html             HTML shell, font loading
│   ├── package.json           JS dependencies + npm scripts (dev/build/preview)
│   ├── vite.config.js         Vite + React plugin config
│   └── src/
│       ├── main.jsx           React root render
│       ├── App.jsx            Page composition (Hero → LiveDetection → Stats → Galaxy)
│       ├── styles/global.css  ★ Design system (currently minimal monochrome theme)
│       ├── data/stats.js      Real model numbers + API base URL (swap data here)
│       ├── lib/gsap.js        GSAP + ScrollTrigger registration
│       ├── lib/api.js         fetch() wrappers for the inference API
│       ├── hooks/useMic.js    Microphone capture into a rolling 5s ring buffer
│       ├── components/
│       │   ├── CustomCursor.jsx
│       │   └── sections/      Hero, LiveDetection, ModelStats, DataGalaxy (+ their CSS)
│       └── scripts/           Dev-only Puppeteer screenshot/verify scripts
│
├── scripts/                   ★ Command-line tools (run from the repo root)
│   ├── download_data.py       Clone/download ESC-50 into data/
│   ├── run_pipeline.py        End-to-end Dense-head pipeline (extract→train→eval→export)
│   ├── run_lstm_pipeline.py   Same, but for the LSTM head (frame sequences)
│   ├── yamnet_comparison.py   Generate the rule-based-vs-trained comparison JSON
│   ├── inspect_model.py       Peek inside the .h5 to show "a model is just numbers"
│   ├── make_ppt.py            Generate the PowerPoint deck (python-pptx)
│   ├── make_pdf.py            Generate the PDF report
│   └── smoke_test_app.py      Run every Streamlit page headlessly to catch crashes
│
├── notebooks/
│   └── streetsense_training.ipynb   The Colab deliverable (24 cells, Week-1→Week-3)
│
├── docs/
│   ├── ML_MODEL_RATIONALE.md   Why each model was chosen + viva script
│   └── TECHNICAL_REPORT.md     ← this file
│
├── data/                      (gitignored) ESC-50 dataset + cached .npy embeddings
├── models/                    (gitignored) trained .h5 + exported .tflite
└── results/                   Confusion matrices, learning curves, reports, JSON, deck
```

`★` marks the files you are most likely to be asked about.

---

## 2. The mental model — how everything connects

There are **three layers**, and almost every question reduces to "which layer
is this file in?"

```
LAYER 1 — THE ML CORE  (src/ + scripts/ + notebook)
   ESC-50 audio ──► YAMNet (frozen) ──► embeddings (.npy cache)
                                         │
                                         ├─ mean-pool (1024,) ─► Dense head ─┐
                                         └─ sequence (10,1024) ─► LSTM head ─┤
                                                                            ▼
                                              train / evaluate / export to TFLite

LAYER 2 — THE STREAMLIT DASHBOARD  (app.py + app_pages/ + src/ui/)
   Loads the trained .h5 models and the cached results, presents them as an
   interactive multi-page analysis dashboard (incl. a live-mic page).

LAYER 3 — THE WEB SHOWCASE  (web/ React  +  server/api.py FastAPI)
   A designed marketing-style site. Its live-detection section streams the
   browser microphone to the FastAPI server, which runs the SAME models.
```

**The single most important idea:** YAMNet is run **once** over all 2000 clips
and the results are **cached to disk** (`data/X_embeddings.npy`). After that,
every experiment, every training run, every page reads the cache — so iteration
takes seconds instead of re-running YAMNet (~15–20 minutes). That decoupling is
why the project is fast to work with.

---

## 3. Layer 1 — the ML core, file by file (`src/`)

### `src/config.py` — the single source of truth
Everything every other file needs to agree on lives here, so nothing drifts:

- **Paths** — project root, `data/`, `models/`, `results/`, and the exact
  filenames for the dataset, the cached embeddings (`X_embeddings.npy`,
  `X_frames.npy`, `y_labels.npy`), and the model files (`.h5`/`.tflite` for
  both Dense and LSTM). All resolved relative to the repo root, so imports work
  whether you run from the root or from `notebooks/`.
- **Classes** — `TARGET_CLASSES` (the 4 emergency categories) and `LABEL_MAP`
  (the 5 classes → integer indices 0–4, with `ambient`=4). `CLASS_NAMES` is the
  index-ordered list used by every report and chart.
- **Audio constants** — `SAMPLE_RATE = 16000` (YAMNet's required rate),
  `CLIP_DURATION = 5.0` seconds, `EMBEDDING_DIM = 1024`, `N_FRAMES = 10`
  (YAMNet emits ~10 frames for a 5s clip).
- **Training constants** — `RANDOM_SEED = 42`, split sizes (test 15%, val ≈ 15%),
  `EPOCHS = 50`, `BATCH_SIZE = 32`, `LEARNING_RATE = 0.001`.
- `ensure_dirs()` — creates the output folders if missing.

> If a teacher asks "where is the list of classes / the sample rate / the file
> paths defined?" → **this file, and only this file.**

### `src/data.py` — dataset loading
- `load_metadata()` — reads ESC-50's `meta/esc50.csv`, adds a `label` column
  (maps each of the 50 ESC-50 categories to one of our 5 classes — anything not
  in `TARGET_CLASSES` becomes `ambient`) and a `target_5` integer column.
- `load_audio(filepath)` — the core audio loader. Uses **librosa** to load any
  WAV as **16 kHz mono float32**, then **pads with zeros** (if shorter than 5s)
  or **trims** (if longer) to exactly 80,000 samples. Every audio entry point in
  the whole project funnels through this function, so all audio is identically
  shaped before YAMNet sees it.
- `class_distribution(df)` — a quick count-per-class sanity check.

### `src/embeddings.py` — the frozen YAMNet stage
- `load_yamnet()` — loads YAMNet from TF Hub once and memoises it (a module-level
  cache so notebooks don't reload it repeatedly).
- `extract_embedding(audio)` — runs YAMNet on one clip and returns the **mean** of
  its per-frame embeddings → a single `(1024,)` vector. This is the Dense-head input.
- `extract_frames(audio)` — runs YAMNet and returns the **full frame sequence**
  `(10, 1024)`, padding/trimming to exactly `N_FRAMES`. This is the LSTM-head input.
- `build_embedding_dataset()` — loops over all 2000 clips, extracts the mean
  embedding for each, and **caches** the result to `X_embeddings.npy` / `y_labels.npy`.
  Skips re-extraction if the cache exists (unless `force=True`).
- `build_frame_dataset()` — same but for frame sequences → `X_frames.npy`.

> "Is YAMNet trained?" → **No.** It is loaded frozen and only used to produce
> features. The only thing trained is the head (next file).

### `src/model.py` — the two trainable heads (the actual ML contribution)
- `build_model(...)` — the **Dense head**. `Input(1024) → Dense(256) → BatchNorm
  → Dropout(0.3) → Dense(128) → Dropout(0.2) → Dense(5, softmax)`. ~296k params.
  The `use_dropout` / `use_batchnorm` flags exist so the same builder can produce
  the ablation variants (baseline vs +dropout) for the Week-3 experiments.
- `build_lstm_model(...)` — the **LSTM head**. `Input(10,1024) → LSTM(128) →
  Dropout(0.3) → Dense(64) → Dense(5, softmax)`. ~599k params. Reads the frames
  in order instead of averaging them.
- Both compile with **Adam**, **sparse categorical cross-entropy**, accuracy metric.

### `src/train.py` — splitting and the training loop
- `split_data(X, y)` — **stratified** 70/15/15 train/val/test split (seed 42).
  Stratification matters because the data is ~92% ambient; a naive split could
  starve a class of test samples.
- `train_model(...)` — `model.fit()` with two callbacks: **EarlyStopping**
  (patience 10, restores the best weights, so we keep the best epoch not the last)
  and **ReduceLROnPlateau** (halves the learning rate when validation stalls).
- `save_model(...)` — writes the trained Keras model to `models/`.

### `src/evaluate.py` — measuring everything
- `yamnet_baseline_accuracy(...)` — runs **raw YAMNet** on one ESC-50 category and
  checks whether YAMNet's own top prediction matches — the "before any training"
  baseline number, Row 1 of the results table.
- `evaluate_model(...)` — produces the **classification report** (precision/recall/
  F1 per class) and the **confusion matrix** PNG, saving both to `results/`.
- `plot_learning_curves(history)` — train-vs-validation accuracy over epochs.
- `measure_inference_time(model, X)` — mean single-sample latency in ms (after a
  warm-up call), which is where the "~46 ms" number comes from.

### `src/augment.py` — optional audio augmentation
- `build_augmenter()` — an **audiomentations** pipeline (Gaussian noise, time
  stretch, pitch shift, and background-noise overlay *if* `data/ambient_noise/`
  contains WAVs). Built but not required — the model already hits ~99% without it,
  so augmentation is documented as the obvious next step for real-mic robustness,
  not a fix for a current problem.
- `augment_clip(audio, n)` — returns `n` augmented variants of a clip.

### `src/export_tflite.py` — deployment
- `export_tflite(model, ...)` — converts a trained head to a **TFLite** file with
  dynamic-range quantization (full INT8 if a representative dataset is passed).
  Handles both Keras 2 and Keras 3 (Keras 3 needs the SavedModel→TFLite path).
  Returns and prints the file size. (Real artifacts: ~302 KB Dense, ~626 KB LSTM.)

### `src/realtime_dsp.py` — the live-audio preprocessing (important!)
Shared by **both** live frontends. The trained heads only ever saw full-loudness,
5-second ESC-50 clips, so raw quiet microphone audio looks like "ambient" to them.
`prepare_buffer(buf)` reshapes mic audio to match the training distribution:
1. **peak-normalize** to 0.9 (recovers training loudness — gain is linear), then
2. **noise-gate** 25 ms blocks below 8% of the loudest block (recovers the
   "event surrounded by near-silence" structure of ESC-50 clips).

It also defines `SILENCE_RMS` — below this level the audio is treated as silence
and the model isn't run at all (a simple **VAD / voice-activity gate**, which saves
compute and avoids classifying room tone). This file is *why* glass breaking is
detectable live; without it, quiet mic audio scored 0% on emergencies.

---

## 4. Layer 1 — the command-line tools (`scripts/`)

All scripts add the repo root to the import path, so run them **from the repo root**.

| Script | What it does | Command |
|---|---|---|
| `download_data.py` | Clones (or zip-downloads) ESC-50 into `data/ESC-50/`. ~600 MB. | `python scripts/download_data.py` |
| `run_pipeline.py` | **The main one.** Baseline → extract embeddings (cached) → split → build Dense head → train → learning curves → evaluate on test set → export TFLite. Flags: `--force-embeddings`, `--no-dropout`, `--no-batchnorm`, `--skip-baseline` (the flags drive the Week-3 ablations). | `python scripts/run_pipeline.py` |
| `run_lstm_pipeline.py` | Same end-to-end flow but for the LSTM head over frame sequences; also does the LSTM-specific TFLite export (needs `SELECT_TF_OPS` because LSTM uses TensorList ops). | `python scripts/run_lstm_pipeline.py` |
| `yamnet_comparison.py` | The **control experiment**. Hand-maps YAMNet's 521 AudioSet classes to our 5, predicts with fixed rules (no training), and compares against the trained head **on the exact same test split**. Saves `results/yamnet_comparison.json`. | `python scripts/yamnet_comparison.py` |
| `inspect_model.py` | Opens the `.h5` and prints the raw weight matrices — a teaching aid to show "a trained model is literally just a box of numbers." | `python scripts/inspect_model.py` |
| `make_ppt.py` | Builds the PowerPoint deck with python-pptx → `results/StreetSense_Presentation.pptx`. | `python scripts/make_ppt.py` |
| `make_pdf.py` | Builds the PDF report → `results/StreetSense_Report.pdf`. | `python scripts/make_pdf.py` |
| `smoke_test_app.py` | Runs every Streamlit page headlessly (via Streamlit's `AppTest`) with both heads, to catch crashes before a demo. | `python scripts/smoke_test_app.py` |

---

## 5. Layer 1 — the notebook (`notebooks/streetsense_training.ipynb`)

The **primary course deliverable**: 24 cells (13 markdown, 11 code) that walk
through the whole pipeline top-to-bottom, designed to run in Google Colab. Section
headers: install & clone → download ESC-50 → explore the 5-class mapping → load
YAMNet & sanity-check on one siren clip → **YAMNet baseline (before training)** →
extract all embeddings (cached) → stratified 70/15/15 split → build & train the
Dense head → learning curves → evaluate on the test set (touch once) → export to
TFLite → Week-3 experiment stubs. It imports the same `src/` modules, so the
notebook and the scripts never diverge.

---

## 6. Layer 2 — the Streamlit dashboard (`app.py` + `app_pages/` + `src/ui/`)

This is the **analysis dashboard** — the tool for exploring results and demoing.

### Entry points
- **`app.py`** — the real entry point. Uses Streamlit's `st.navigation` to register
  every page from `app_pages/` into two sidebar groups ("Explore" and "Results"),
  injects the shared CSS theme, and renders a global sidebar with the **Dense ↔ LSTM
  toggle** (stored in session state so every page reads the same choice).
- **`dashboard.py`** — a deprecated 3-line shim that just calls `app.main()`, so the
  old `streamlit run dashboard.py` command still works.

Run with: `streamlit run app.py`

### Shared UI layer (`src/ui/`)
- `theme.py` — colors, the class→emoji and class→color maps, custom CSS, and a
  `style()` helper that applies one consistent dark layout to every Plotly chart
  (so charts aren't styled by copy-paste). `class_title()` / `class_label()` turn
  `car_horn` into `Car Horn` / `📯 Car Horn`.
- `loaders.py` — **cached** resource loaders (`@st.cache_resource`): the Dense model,
  the LSTM model, YAMNet, and a `predict_probs()` helper that runs the full
  audio→head pipeline. TensorFlow is imported *inside* the functions so pages that
  don't need a model don't pay the import cost.
- `components.py` — reusable widgets: the animated Three.js particle banner, the
  upload-to-temp-file helper, the model-availability guard, the red/green prediction
  banner, and the per-class probability rows.

### The pages (`app_pages/`, one `render()` per file)
| Page | What it shows |
|---|---|
| `overview.py` | Project summary, headline metric cards, pipeline diagram, class distribution. |
| `predict.py` | Upload a WAV → waveform, 3D mel spectrogram, YAMNet's raw top-10 classes, the head's 5-class output, and a confidence-threshold tool. |
| `pipeline.py` | Traces one uploaded clip through **every stage** with real numbers (raw file → resample → pad/trim → YAMNet → pool/sequence → per-layer activations → softmax). The "show your working" page. |
| `embedding_space.py` | 3D **PCA** scatter of all 2000 cached embeddings — visually shows emergency classes cluster away from the ambient cloud — plus 2D projections. |
| `realtime.py` | **Live microphone** detection using `sounddevice`, classifying the rolling 5s window every second, with VAD gating, the shared `realtime_dsp` preprocessing, a per-second card strip, and an alert hold. |
| `results.py` | Final test-set metrics with Dense / LSTM / side-by-side tabs (confusion matrices, learning curves, per-class tables). |
| `experiments.py` | All training experiments compared (accuracy bar chart, full table, the baseline→fine-tuned gauge). |
| `yamnet_vs_head.py` | Loads `yamnet_comparison.json` and visualises rule-based YAMNet vs the trained head (bar / radar / table). The "do we even need training?" answer. |
| `overfitting.py` | The "is 99% suspicious?" page — train≈val≈test evidence, five reasons, an illustrative loss-landscape plot. |

---

## 7. Layer 3 — the web showcase (`web/` + `server/api.py`)

This is the **designed, marketing-style React site** ("Audio Aura"), separate
from the Streamlit dashboard. Its live-detection section talks to a small
inference API.

### The inference API — `server/api.py` (FastAPI)
A thin HTTP wrapper around the same models so a browser can use them:
- `GET /health` — liveness check; with `?warm=dense|lstm` it also runs one dummy
  prediction to trace the TF graph (the first real prediction is otherwise slow,
  ~10 s — this is what the "Loading model…" spinner covers).
- `POST /predict?model=dense|lstm` — body is raw float32 PCM (16 kHz mono, 5s);
  it pads/trims, applies the shared `realtime_dsp.prepare_buffer` + VAD gate, runs
  YAMNet + the chosen head, and returns the predicted class, confidence, all 5
  probabilities, and the inference time. CORS is open for local-demo convenience.
- Models are loaded **lazily** and cached in a module dict.

Run with: `uvicorn server.api:app --port 8000`

### The React app — `web/`
Tooling: **Vite** (dev server + bundler), **React 18**, **GSAP** (+ ScrollTrigger,
for scroll-triggered animations and count-ups), **Three.js** (the hero waveform).

- `index.html` — HTML shell, loads Space Grotesk + Inter fonts.
- `package.json` — JS dependencies and scripts: `dev` (hot-reload dev server),
  `build` (production bundle), `preview` (serve the build).
- `src/main.jsx` / `src/App.jsx` — React root and page composition
  (Hero → LiveDetection → ModelStats → DataGalaxy → footer).
- `src/styles/global.css` — **the design system.** Currently a **minimal monochrome
  theme**: black canvas, white type, hairline borders, and one accent colour
  (`--danger` red) used *only* to flag a live emergency. (An earlier version was a
  purple-neon cyberpunk theme; this file is where the whole look is controlled.)
- `src/data/stats.js` — the real model numbers (accuracy, latency, params) and the
  API base URL. **This is the "swap in real data later" file** — components read
  from here, nothing is hard-coded in JSX.
- `src/lib/gsap.js` — registers the ScrollTrigger plugin in one place.
- `src/lib/api.js` — `checkHealth()`, `warmModel()`, `predict()` fetch wrappers.
- `src/hooks/useMic.js` — captures the browser microphone into a rolling **5-second
  ring buffer** via the Web Audio API and resamples the last 5s to 16 kHz on demand
  (`getWindow()`), plus an `AnalyserNode` for the live equalizer.
- `src/components/CustomCursor.jsx` — the trailing ring cursor.
- `src/components/sections/` — one component (+ its CSS) per section:
  - `Hero.jsx` / `WaveformCanvas.jsx` — full-screen title over the Three.js
    animated waveform, with GSAP entrance + scroll parallax.
  - `LiveDetection.jsx` — **the real feature.** Start/stop toggle, Dense↔LSTM
    switch, model-loading states, live verdict, 5-class probability bars, real-time
    equalizer, and the **last-10-seconds card strip**. Streams the mic window to
    `/predict` once per second.
  - `ModelStats.jsx` — the two model cards with GSAP **count-up** metrics that tick
    from zero when scrolled into view.
  - `DataGalaxy.jsx` — placeholder for a future 3D embedding constellation.
- `web/src/scripts/` — dev-only Puppeteer scripts used to screenshot and verify the
  site during development (not part of the shipped app).

Run with: `cd web` then `npm install` then `npm run dev` (needs the API running for
the live-detection section).

---

## 8. The generated artifacts (`data/`, `models/`, `results/`)

These are **outputs**, not source. `data/` and `models/` are gitignored (large /
reproducible); most of `results/` is committed because it's small and is the
evidence for the report.

**`data/` (gitignored)**
- `ESC-50/` — the downloaded dataset (2000 WAVs + `meta/esc50.csv`).
- `X_embeddings.npy` — cached mean embeddings, shape `(2000, 1024)`. ~8 MB.
- `X_frames.npy` — cached frame sequences, shape `(2000, 10, 1024)`. ~82 MB.
- `y_labels.npy` — the integer labels, shape `(2000,)`.

**`models/` (gitignored)**
- `emergency_detector.h5` / `.tflite` — the trained Dense head + its export.
- `emergency_detector_lstm.h5` / `.tflite` — the LSTM head + its export.

**`results/`**
- `classification_report.txt`, `confusion_matrix.png`, `learning_curves.png` — Dense head.
- `lstm_*` versions of the same — LSTM head.
- `baseline/` and `dropout/` subfolders — saved outputs from the ablation runs.
- `yamnet_comparison.json` — the rule-vs-trained numbers (loaded by the dashboard).
- `StreetSense_Presentation.pptx`, `StreetSense_Report.pdf` — the generated deliverables.

---

## 9. The headline results (sourced from committed `results/`)

**Dense head (primary), test set, n = 300:**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| siren | 1.00 | 1.00 | 1.00 | 6 |
| car_horn | 1.00 | 0.83 | 0.91 | 6 |
| glass_breaking | 1.00 | 1.00 | 1.00 | 6 |
| clock_alarm | 1.00 | 0.83 | 0.91 | 6 |
| ambient | 0.99 | 1.00 | 1.00 | 276 |
| **accuracy** | | | **0.99** | 300 |
| **macro avg** | 1.00 | 0.93 | **0.96** | 300 |

**Rule-based YAMNet baseline vs trained Dense head** (same test split):

| | siren | car_horn | glass | clock_alarm | **ambient** | Overall |
|---|---|---|---|---|---|---|
| YAMNet rules | 100% | 83% | 100% | 83% | **89.1%** | **89.3%** |
| Dense head | 100% | 83% | 100% | 83% | **100%** | **99.3%** |

**The key sentence:** rules and the trained head are *identical on every emergency
class* — the **entire ~10-point improvement comes from the ambient class**, i.e.
the head learned to suppress false alarms on everyday sounds. Since "don't annoy
the user with false ducks" is the product's make-or-break property, the trained
model's contribution lands exactly where it matters most.

**LSTM head:** macro-F1 **0.95** vs Dense **0.96** — it **ties and slightly loses**
(one glass false positive). Reporting that the more complex model did *not* win is
deliberate scientific honesty, and it justifies shipping the smaller Dense head.

---

## 10. How to run each part (cheat sheet)

```bash
# ── one-time setup ───────────────────────────────────────────────
pip install -r requirements.txt
python scripts/download_data.py          # downloads ESC-50 (~600 MB)

# ── train / evaluate (the ML core) ───────────────────────────────
python scripts/run_pipeline.py           # Dense head: extract→train→eval→export
python scripts/run_lstm_pipeline.py      # LSTM head
python scripts/yamnet_comparison.py      # generate the baseline comparison JSON

# ── the Streamlit analysis dashboard ─────────────────────────────
streamlit run app.py                     # → http://localhost:8501

# ── the React showcase site + its inference API ──────────────────
uvicorn server.api:app --port 8000       # terminal 1: the model API
cd web && npm install && npm run dev      # terminal 2: the website
```

First-time notes: the first run downloads YAMNet from TF Hub (~17 MB) and extracts
all 2000 embeddings (slowest step, then cached). In the live demos, the first
prediction triggers a one-time TensorFlow warm-up shown by a "loading model"
spinner.

---

## 11. Likely teacher questions → which file answers them

| Question | Answer / file |
|---|---|
| "Where are the classes / sample rate / paths defined?" | `src/config.py` (only there). |
| "Is YAMNet trained?" | No — frozen feature extractor, `src/embeddings.py`. |
| "What did *you* actually train?" | The classification head(s), `src/model.py`; trained in `src/train.py`. |
| "Show me the training loop / callbacks." | `src/train.py` (`train_model`, EarlyStopping + ReduceLROnPlateau). |
| "How do you avoid an unfair split?" | Stratified 70/15/15, seed 42, `src/train.py::split_data`. |
| "How do you know it's not just YAMNet?" | The rule-based control, `scripts/yamnet_comparison.py` + the ambient-gap result. |
| "Why two models?" | Dense (mean-pool) vs LSTM (sequence), `src/model.py`; comparison in `app_pages/results.py` and the rationale doc. |
| "How is overfitting ruled out?" | `app_pages/overfitting.py` + train≈val≈test evidence. |
| "How does it run on a phone?" | TFLite export, `src/export_tflite.py` (~300 KB). |
| "How does the live mic work, and why 5 seconds?" | `useMic.js`/`realtime.py` capture a rolling 5s window (the trained clip length); `server/api.py` runs it; `src/realtime_dsp.py` normalizes it. Shorter windows fail because the model only recognises the 5s training shape. |
| "Why does the live demo sometimes miss quiet sounds?" | Clean-data vs real-mic domain shift; mitigated by `realtime_dsp.prepare_buffer`; full fix = augmentation (`src/augment.py`). |
| "Where do the numbers in the report/site come from?" | `results/` artifacts; the site reads `web/src/data/stats.js`. |

---

## 12. Honest limitations (state these before you're asked)

1. **Tiny per-class test sets (6 each).** One misclassification swings a class F1
   by ~17 points; macro-F1 is solid but per-class numbers are noisy by construction.
2. **Clean-data vs real-mic domain shift.** Models trained on isolated, full-length
   ESC-50 clips; a real mic adds reverb, codec artefacts, and partial events. This
   is why `src/realtime_dsp.py` exists, and why augmentation is the documented next step.
3. **TFLite is ~300 KB (dynamic-range), not the <200 KB INT8 target.** Full INT8 is
   a one-line converter change (constrain `target_spec`); both builds are still
   phone-deployable.
4. **The LSTM barely uses temporal *order*.** Tested by shuffling frames at test
   time: accuracy barely moved, so the LSTM is closer to a smarter pooling function
   than a true sequence model on these mostly-stationary 5s sounds. Honest finding,
   good to report.
5. **Two frontends were built rapidly on top of the core.** They are real and
   verified working, but the rigor lives in the `src/` pipeline and the evaluation.

---

*This report documents the codebase as it actually exists, verified by reading
every source file. Metrics are sourced from the committed `results/` artifacts.
For the machine-learning decision rationale and the spoken viva script, see
`docs/ML_MODEL_RATIONALE.md`.*
