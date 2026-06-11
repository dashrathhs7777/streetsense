# StreetSense

Smart ambient sound detection for earphone users. Detects emergency sounds
(sirens, car horns, glass breaking, clock alarms) on-device and is designed to
duck music volume when a threat is detected.

This is a 4-week 2nd-year engineering ML project. The primary deliverable is a
Google Colab notebook + trained model + evaluation metrics. The full project
plan, locked technical approach, and sprint schedule live in
[`CLAUDE.md`](./CLAUDE.md) — read that first.

## Approach (locked)

Transfer learning on **YAMNet** (Google's pretrained audio classifier):

```
audio (16kHz mono) → YAMNet [FROZEN] → 1024-dim embedding → Dense head → 5 classes
```

YAMNet is a frozen feature extractor. The custom Dense head (~296k params) is the
original ML contribution. Classes: `siren`, `car_horn`, `glass_breaking`,
`clock_alarm`, `ambient`.

## Layout

```
src/        importable pipeline modules (config, data, embeddings, augment,
            model, train, evaluate, export_tflite)
scripts/    download_data.py (clone ESC-50), run_pipeline.py (end-to-end)
notebooks/  streetsense_training.ipynb (the Colab deliverable)
data/       ESC-50 dataset + generated .npy embeddings (gitignored)
models/     trained .h5 / exported .tflite (gitignored)
results/    confusion matrix, learning curves, reports (gitignored)
```

## Quick start (local)

```bash
pip install -r requirements.txt
python scripts/download_data.py          # clones ESC-50 into data/
python scripts/run_pipeline.py           # extract → split → train → evaluate → export
```

The first run downloads YAMNet from TF Hub (~17MB) and extracts embeddings for
all 2000 clips (slowest step; cached to `data/X_embeddings.npy`).

## Quick start (Colab)

Open `notebooks/streetsense_training.ipynb` in Colab and run cells top to bottom.
It clones this repo so it can import the `src` modules.
