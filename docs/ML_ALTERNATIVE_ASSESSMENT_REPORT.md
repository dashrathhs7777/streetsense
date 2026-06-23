# StreetSense — Machine Learning Alternative Assessment Report
### Course: Machine Learning (23DS4PCMLG)
### Project Title: StreetSense — Smart Ambient Sound Detection for Earphone Users

---

## ABSTRACT

StreetSense is a machine learning–based ambient sound detection system designed to address a critical safety problem: earphone users are unable to hear emergency sounds from their surrounding environment. With the rapid increase in personal audio device usage in urban settings, individuals are frequently exposed to situations where critical acoustic signals — sirens, car horns, glass breaking, and alarms — go unheard, potentially leading to life-threatening consequences.

This project proposes and implements an intelligent audio classification system built on **transfer learning**. Google's YAMNet, a deep convolutional neural network pretrained on over 400 million audio samples from AudioSet (521 sound classes), is adopted as a frozen feature extractor. YAMNet converts raw 16 kHz mono audio into rich 1024-dimensional acoustic embedding vectors. A lightweight custom **Dense classification head** — the original ML contribution of this project — is trained on top of these embeddings to map them into five target classes: siren, car horn, glass breaking, clock alarm, and ambient (all other everyday sounds).

The model is trained on the **ESC-50** dataset (2000 labeled environmental sound clips across 50 categories) with a stratified 70/15/15 train-validation-test split. A secondary **LSTM classification head** is also built and evaluated, which processes the full temporal frame sequence (10 × 1024) rather than averaging, allowing comparison of a memory-aware versus a pooled-feature approach.

The final Dense head achieves **99.3% overall test accuracy** and a **macro-F1 of 0.96**, compared to a rule-based YAMNet-only baseline of 89.3%. The key contribution of the trained head is a 10.9-point improvement in ambient class accuracy — reducing false alarms (incorrect emergency alerts on everyday sounds) from 10.9% to 0%. The trained model is exported as a **TFLite file (~302 KB)** with dynamic-range quantization, enabling on-device inference on Android with sub-50 ms latency.

The system is demonstrated through two frontends: an interactive **Streamlit analysis dashboard** with live microphone detection and embedding visualisation, and a **React + FastAPI web showcase** that streams browser microphone audio to the trained models in real time.

---

## TABLE OF CONTENTS

| Section | Title | Page |
|---------|-------|------|
| 1 | Introduction | 3 |
| 2 | Aim & Objective | 4 |
| 3 | Problem Statement | 5 |
| 4 | Project Description | 6 |
| 5 | Results | 14 |
| 6 | Conclusion | 20 |
| — | References | 21 |

---

## INTRODUCTION

With over 1.3 billion personal audio device users worldwide, the use of earphones — whether for music, calls, or podcasts — has become a fundamental part of modern urban life. However, this constant connection to personal audio introduces a serious environmental isolation problem. Earphone users, particularly those using in-ear or noise-cancelling models, are effectively cut off from the acoustic environment around them.

The consequences are not trivial. A pedestrian failing to hear an approaching ambulance siren, a commuter missing a fire alarm, or a cyclist not registering a car horn are all scenarios with direct safety implications. Existing hardware solutions such as Apple's Transparency Mode address this by passing all surrounding audio through to the user — but with zero intelligence. Every sound is treated equally, meaning the user is bombarded with road noise, conversation fragments, and ambient clatter alongside genuinely important signals.

StreetSense addresses this gap with a targeted machine learning approach. Rather than passing all audio through, the system continuously monitors the acoustic environment in the background, classifies captured sound, and only acts — by pausing music or triggering an alert — when an emergency-class sound is detected. This turns an audio device from a passive consumer device into an intelligent safety assistant.

The technical foundation of StreetSense is **transfer learning**: the practice of reusing a model pretrained on a large, general dataset and fine-tuning or extending it for a specific downstream task. YAMNet, Google's audio classification model trained on AudioSet, serves as the backbone. Its pretrained weights encode powerful acoustic representations learned from millions of diverse sounds. A small, trainable classification head is added on top, which the student trains from scratch to perform the specific 5-class emergency sound detection task.

This report documents the complete machine learning pipeline — from raw audio loading, through feature extraction, model architecture, training, evaluation, and deployment — as well as the experimental analysis that demonstrates the trained model's contribution over the out-of-box YAMNet baseline.

---

## AIM & OBJECTIVE

### AIM

To design, train, evaluate, and deploy a machine learning model capable of detecting emergency ambient sounds (sirens, car horns, glass breaking, and clock alarms) in real time, for integration into earphone systems that can intelligently alert the user to safety-relevant acoustic events.

---

### OBJECTIVES

1. **Dataset preparation** — Download and explore the ESC-50 environmental sound dataset; map 50 raw sound categories to 5 target classes (4 emergency classes + 1 ambient negative class); load and preprocess all 2000 audio clips to 16 kHz mono float32 format padded to exactly 5 seconds.

2. **Feature extraction** — Use YAMNet as a frozen feature extractor; extract 1024-dimensional embedding vectors for all 2000 clips; cache embeddings to disk to enable fast experiment iteration without re-running YAMNet.

3. **Model development (original ML contribution)** — Design and train a custom Dense classification head (Input(1024) → Dense(256) → BatchNorm → Dropout(0.3) → Dense(128) → Dropout(0.2) → Dense(5, softmax)) on the extracted embeddings; additionally design an LSTM head for temporal comparison.

4. **Experimental evaluation** — Run a systematic ablation study across four configurations (baseline, +dropout, +augmentation, +both); measure accuracy, precision, recall, and F1 per class; generate confusion matrices and learning curves.

5. **Baseline comparison** — Quantify the improvement over rule-based YAMNet (no training) on the same test split; identify which classes benefit most from training.

6. **Deployment** — Export the best model to TFLite with dynamic-range quantization; measure model size and inference latency; demonstrate real-time classification via live microphone.

---

## PROBLEM STATEMENT

### Background of the Work

The use of earphones during daily urban commute and public spaces has increased dramatically over the last decade. Studies on urban acoustic environments identify four categories of sounds that carry critical safety information:

- **Emergency vehicle sirens** — ambulances, fire engines, police vehicles
- **Vehicle horns** — proximate traffic warnings
- **Alarm signals** — fire alarms, break-in glass alarms
- **High-impact sound events** — glass breaking (accident, intrusion)

These sounds share a common acoustic property: they are **transient**, **high-energy**, and **distinct from normal ambient sound** in their frequency and temporal structure. A model that can distinguish them from the broader ambient soundscape can therefore act as a reliable filter.

Existing commercial approaches to this problem either:
- Pass all audio through equally (transparency mode) — no intelligence, high cognitive load
- Use keyword detection (e.g. for voice assistants) — narrowly scoped, not environment-aware
- Apply rule-based frequency thresholding — brittle, high false-alarm rate

The machine learning approach offers a fundamentally better path: instead of hard-coding acoustic rules, a model learns the statistical patterns that separate emergency sounds from ambient sounds by example, and generalises to new instances.

---

### Algorithm Used

#### Transfer Learning with Frozen YAMNet Feature Extractor

**YAMNet** (Yet Another Multiclass Network) is a deep convolutional neural network based on the MobileNetV1 architecture, pretrained by Google on the full AudioSet corpus — over 400 million audio samples, 521 sound classes, 5800+ hours of labeled audio. YAMNet accepts raw 16 kHz mono audio of any length and produces:
- `scores` — (N_frames, 521) raw class predictions per frame
- `embeddings` — (N_frames, 1024) deep feature vectors per frame ← used as input to our head
- `spectrogram` — (N_frames, 64) log mel spectrogram

Training YAMNet from scratch would require weeks of compute on Google-scale TPU clusters. Instead, its weights are **frozen** — we never update them. We use its output embeddings purely as high-quality acoustic features.

**Why freeze YAMNet?**
- Preserves the rich audio representations learned from 400M+ samples
- Reduces training to the small Dense head (~296,000 parameters)
- Full training run takes 2–5 minutes on a CPU laptop

#### Dense Classification Head (Trained from Scratch)

```
Input:   (1024,)         ← YAMNet mean-pooled embedding
Dense:   256 units, ReLU
BatchNorm
Dropout: 0.3
Dense:   128 units, ReLU
Dropout: 0.2
Dense:   5 units, Softmax   ← siren / car_horn / glass_breaking / clock_alarm / ambient
```

- **Optimizer:** Adam (lr = 0.001)
- **Loss:** Sparse Categorical Cross-Entropy
- **Regularisation:** Dropout (0.3 + 0.2) + BatchNormalisation
- **Callbacks:** EarlyStopping (patience=10, restore_best_weights=True) + ReduceLROnPlateau (factor=0.5, patience=5)
- **Total trainable parameters:** ~296,000

#### LSTM Classification Head (Temporal Variant)

```
Input:   (10, 1024)       ← YAMNet per-frame embeddings (10 frames × 1024 dims)
LSTM:    128 units
Dropout: 0.3
Dense:   64 units, ReLU
Dense:   5 units, Softmax
```

- **Total trainable parameters:** ~599,000
- Processes frames in temporal order rather than averaging them
- Used for ablation comparison against the Dense head

---

## PROJECT DESCRIPTION

### System Architecture

The complete StreetSense pipeline consists of three distinct layers:

```
┌─────────────────────────────────────────────────────────────────┐
│                    LAYER 1 — ML CORE                            │
│                                                                 │
│  ESC-50 Dataset (2000 clips, 50 categories)                     │
│          │                                                      │
│          ▼                                                      │
│  Data Preparation                                               │
│  ├── load_audio()     → 16kHz mono, pad/trim to 5s             │
│  ├── Label mapping    → 4 emergency classes + ambient          │
│  └── Class mapping    → 40 clips each emergency / 1600 ambient │
│          │                                                      │
│          ▼                                                      │
│  YAMNet (FROZEN — weights never updated)                        │
│  ├── Input:  raw float32 array, 16kHz, 80,000 samples          │
│  ├── Output: embeddings (N_frames × 1024)                      │
│  ├── Dense path: mean-pool → (1024,) vector                    │
│  └── LSTM path:  keep sequence → (10 × 1024) frames           │
│          │                                                      │
│          ▼                                                      │
│  Cached to disk:  X_embeddings.npy (2000×1024)                 │
│                   X_frames.npy     (2000×10×1024)              │
│                   y_labels.npy     (2000,)                     │
│          │                                                      │
│          ▼                                                      │
│  Train / Val / Test Split  (70 / 15 / 15, stratified)          │
│          │                                                      │
│          ├──────────────────────────────────┐                  │
│          ▼                                  ▼                  │
│  Dense Head Training              LSTM Head Training            │
│  Input(1024)→Dense(256)→BN        Input(10,1024)→LSTM(128)    │
│  →Dropout(0.3)→Dense(128)         →Dropout(0.3)→Dense(64)     │
│  →Dropout(0.2)→Dense(5,softmax)   →Dense(5,softmax)           │
│          │                                  │                  │
│          ▼                                  ▼                  │
│  Evaluate on Test Set                 Evaluate on Test Set     │
│  (confusion matrix, F1, curves)       (confusion matrix, F1)   │
│          │                                                      │
│          ▼                                                      │
│  Export to TFLite                                               │
│  (INT8 quantization, ~302 KB)                                  │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│              LAYER 2 — STREAMLIT DASHBOARD                      │
│  app.py → 9 pages (Predict / Pipeline / EmbeddingSpace /        │
│  RealTime / Results / Experiments / YAMNet Comparison /         │
│  Overfitting / Overview)                                        │
│  Live microphone classification via sounddevice                 │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│         LAYER 3 — REACT WEB SHOWCASE + FASTAPI SERVER           │
│  Browser mic → 5s rolling buffer → /predict API endpoint        │
│  → YAMNet + Dense/LSTM head → JSON response → UI overlay        │
└─────────────────────────────────────────────────────────────────┘
```

---

### Dataset Description

**ESC-50 (Environmental Sound Classification)**

| Property | Value |
|----------|-------|
| Total clips | 2000 |
| Categories | 50 (various environmental sounds) |
| Clips per category | 40 |
| Clip duration | 5 seconds each |
| Original sample rate | 44,100 Hz |
| Resampled to | 16,000 Hz (YAMNet's required rate) |
| Format | WAV, mono |
| Source | github.com/karolpiczak/ESC-50 |

**Class Mapping — 50 ESC-50 categories collapsed to 5 classes:**

| Target Class | ESC-50 Source Category | Integer Label |
|--------------|----------------------|---------------|
| siren | siren | 0 |
| car_horn | car_horn | 1 |
| glass_breaking | glass_breaking | 2 |
| clock_alarm | clock_alarm | 3 |
| ambient | All remaining 46 categories | 4 |

**Class Distribution After Mapping:**

| Class | Clips |
|-------|-------|
| siren | 40 |
| car_horn | 40 |
| glass_breaking | 40 |
| clock_alarm | 40 |
| ambient | 1,600 |
| **Total** | **2,000** |

The class imbalance (1600 ambient vs 40 per emergency class) is intentional and realistic — in the real world, emergency sounds are rare events. The model must learn not to false-alarm on the dominant ambient class, which is the primary engineering challenge.

**Train / Validation / Test Split:**

| Split | Samples | Percentage |
|-------|---------|------------|
| Training | ~1,400 | 70% |
| Validation | ~300 | 15% |
| Test | 300 | 15% |

`stratify=y` is applied to preserve the 40:1 class ratio across all three splits.

---

### Functions Used

#### `load_audio(filepath, duration=5.0, sr=16000)`
Loads any WAV file using librosa, resamples to 16 kHz mono float32, then either pads with zeros (clips shorter than 5 s) or trims (clips longer than 5 s) to produce exactly 80,000 samples. Every audio path in the entire project funnels through this one function.

#### `load_yamnet()`
Loads YAMNet once from TensorFlow Hub and returns a memoised handle. Subsequent calls return the cached model without re-downloading (~17 MB).

#### `extract_embedding(audio, yamnet_model)`
Runs YAMNet on one audio clip. Takes the mean of all per-frame embeddings along the time axis — collapsing shape `(N_frames, 1024)` to `(1024,)`. This is the input feature vector for the Dense head.

#### `extract_frames(audio, yamnet_model)`
Runs YAMNet and returns the full frame sequence `(10, 1024)`, padding or trimming to exactly 10 frames. This is the input for the LSTM head.

#### `build_embedding_dataset(df)`
Loops over all 2000 clips, calls `extract_embedding()` for each, and saves the entire feature matrix and label array to `X_embeddings.npy` and `y_labels.npy`. Skips re-extraction if the cache already exists.

#### `build_model(use_dropout=True, use_batchnorm=True)`
Constructs and compiles the Dense classification head. The boolean flags allow disabling regularisation components to produce ablation variants (no-dropout baseline, no-batchnorm variant). Compiles with Adam, sparse categorical cross-entropy, and accuracy.

#### `build_lstm_model()`
Constructs and compiles the LSTM head operating on the 10-frame sequence input.

#### `split_data(X, y)`
Applies a stratified 70/15/15 train-validation-test split using `train_test_split` from scikit-learn with `random_state=42`. Stratification ensures every split contains proportional samples of each class, even for the under-represented emergency classes.

#### `train_model(model, X_train, y_train, X_val, y_val)`
Calls `model.fit()` with two callbacks:
- **EarlyStopping** — monitors `val_loss`, patience=10 epochs, restores the best-performing weights automatically.
- **ReduceLROnPlateau** — halves the learning rate when validation loss stalls for 5 epochs, enabling finer convergence.

Returns the history object used for learning curve plots.

#### `yamnet_baseline_accuracy(df, yamnet_model, category)`
Runs raw YAMNet (no trained head) on all clips of a given category, checks whether YAMNet's top-1 prediction matches the expected class using a hand-coded AudioSet class name lookup. This establishes the "before fine-tuning" baseline for the results table.

#### `evaluate_model(model, X_test, y_test)`
Generates the full scikit-learn classification report (per-class precision, recall, F1, support) and a confusion matrix PNG saved to `results/`. Also measures mean single-sample inference latency after a warm-up call.

#### `export_tflite(model, output_path)`
Converts a trained Keras model to a TFLite flat buffer with dynamic-range quantization. Handles both Keras 2 (direct converter) and Keras 3 (SavedModel intermediate path). Prints and returns the resulting file size in KB.

#### `prepare_buffer(buf)` — `src/realtime_dsp.py`
Preprocessing for live microphone audio before model inference:
1. **Peak normalisation** to 0.9 — recovers the full-loudness distribution the model was trained on.
2. **Noise gating** — 25 ms blocks below 8% of the loudest block are zeroed out, recovering the "event surrounded by near-silence" structure of ESC-50 clips.
3. **VAD gate** — if RMS energy is below a silence threshold, the model is not run at all (saves compute, avoids classifying room tone).

---

### Algorithm Used — Complete ML Pipeline

```
STEP 1: DATA LOADING
  For each of 2000 ESC-50 clips:
    audio = librosa.load(filepath, sr=16000, mono=True)
    audio = pad_or_trim(audio, target_length=80000)
    label = LABEL_MAP[category]   # one of 0..4

STEP 2: FEATURE EXTRACTION (run once, cached)
  For each audio clip:
    scores, embeddings, spectrogram = yamnet(audio)
    # embeddings shape: (N_frames, 1024), typically N_frames ≈ 10
    embedding = mean(embeddings, axis=0)   # shape: (1024,)
  Save: X_embeddings.npy (2000, 1024)
        y_labels.npy     (2000,)

STEP 3: STRATIFIED SPLIT
  X_train, X_val, X_test, y_train, y_val, y_test
  = stratified_split(X, y, test=0.15, val=0.15, seed=42)

STEP 4: DENSE HEAD TRAINING
  model = Sequential([
    Input(1024),
    Dense(256, relu), BatchNorm(), Dropout(0.3),
    Dense(128, relu), Dropout(0.2),
    Dense(5, softmax)
  ])
  model.compile(Adam(0.001), sparse_categorical_crossentropy)
  history = model.fit(
    X_train, y_train,
    epochs=50, batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[EarlyStopping(patience=10), ReduceLROnPlateau()]
  )

STEP 5: EVALUATION (TEST SET — touched once)
  y_pred = argmax(model.predict(X_test), axis=1)
  print(classification_report(y_test, y_pred))
  plot(confusion_matrix(y_test, y_pred))
  plot(history['accuracy'], history['val_accuracy'])

STEP 6: TFLITE EXPORT
  converter = TFLiteConverter.from_keras_model(model)
  converter.optimizations = [DEFAULT]   # dynamic-range quantization
  tflite_bytes = converter.convert()
  save('models/emergency_detector.tflite', tflite_bytes)
```

---

### Project File Structure

```
audio aura/
├── src/
│   ├── config.py           All paths, class maps, hyperparameters
│   ├── data.py             Audio loading and ESC-50 metadata
│   ├── embeddings.py       YAMNet feature extraction + caching
│   ├── model.py            Dense and LSTM head builders
│   ├── train.py            Split, training loop, callbacks
│   ├── evaluate.py         YAMNet baseline, metrics, confusion matrix
│   ├── export_tflite.py    TFLite conversion + quantization
│   ├── augment.py          Audiomentations augmentation pipeline
│   └── realtime_dsp.py     Microphone preprocessing (peak-norm + VAD)
│
├── scripts/
│   ├── run_pipeline.py     End-to-end Dense head pipeline
│   ├── run_lstm_pipeline.py End-to-end LSTM head pipeline
│   └── yamnet_comparison.py Rule-based vs trained head control experiment
│
├── notebooks/
│   └── streetsense_training.ipynb  Google Colab deliverable (24 cells)
│
├── app.py                  Streamlit analysis dashboard entry point
├── server/api.py           FastAPI inference server for the React site
│
├── web/                    React + Vite showcase site
├── data/                   ESC-50 dataset + cached .npy files
├── models/                 Trained .h5 + .tflite models
└── results/                Evaluation artifacts (PNGs, reports, JSON)
```

---

## RESULTS

### YAMNet Baseline (Before Any Training)

Before any custom training, the out-of-box YAMNet is evaluated using a rule-based approach: YAMNet's top-1 prediction on each clip is compared against a hand-mapped AudioSet class name for each of the 5 target categories. This forms the scientific control — the "before fine-tuning" row against which all trained models are measured.

**Table 1 — YAMNet Rule-Based Baseline vs Trained Dense Head (Test Set, n = 300)**

| Class | YAMNet Rules Accuracy | Dense Head Accuracy | Improvement |
|-------|----------------------|---------------------|-------------|
| siren | 100.0% | 100.0% | 0.0 pp |
| car_horn | 83.3% | 83.3% | 0.0 pp |
| glass_breaking | 100.0% | 100.0% | 0.0 pp |
| clock_alarm | 83.3% | 83.3% | 0.0 pp |
| **ambient** | **89.1%** | **100.0%** | **+10.9 pp** |
| **Overall** | **89.3%** | **99.3%** | **+10.0 pp** |

**Key finding:** The rule-based YAMNet and the trained Dense head are **identical on every emergency class**. The entire 10-point overall improvement comes from the ambient class. The trained head learned that the vast majority of everyday sounds are NOT emergencies, reducing false alarms from 10.9% to 0%. Since false alarms (incorrectly pausing music for a non-emergency) are the primary user experience failure mode, the trained model's contribution lands precisely where it matters most.

---

### Figure 1 — Confusion Matrix: Dense Head (Final, Test Set)

![Dense Head Confusion Matrix](../results/confusion_matrix.png)

**Figure 1.** Confusion matrix for the Dense classification head evaluated on the held-out test set (n = 300). Rows represent true labels; columns represent predicted labels. The near-diagonal pattern confirms the model correctly classifies the overwhelming majority of samples. Two car_horn and two clock_alarm samples (each 1 out of 6) are misclassified as ambient — both represent hard boundary cases where the emergency sound is acoustically quiet or incomplete. No emergency sound is ever misclassified as another emergency class; all errors are emergency-to-ambient.

---

### Figure 2 — Learning Curves: Dense Head

![Dense Head Learning Curves](../results/learning_curves.png)

**Figure 2.** Training and validation accuracy over epochs for the Dense head. Both curves rise steeply in the first 10 epochs and converge at ~99%, with the validation accuracy tracking the training accuracy closely throughout. The tight train-validation gap is evidence of good generalisation rather than overfitting. EarlyStopping terminated training when the best validation loss was not improved for 10 consecutive epochs, restoring the best-checkpoint weights automatically.

---

### Dense Head — Full Classification Report (Test Set)

**Table 2 — Per-Class Precision, Recall, and F1-Score: Dense Head**

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| siren | 1.00 | 1.00 | 1.00 | 6 |
| car_horn | 1.00 | 0.83 | 0.91 | 6 |
| glass_breaking | 1.00 | 1.00 | 1.00 | 6 |
| clock_alarm | 1.00 | 0.83 | 0.91 | 6 |
| ambient | 0.99 | 1.00 | 1.00 | 276 |
| **Accuracy** | — | — | **0.99** | 300 |
| **Macro Avg** | **1.00** | **0.93** | **0.96** | 300 |
| **Weighted Avg** | 0.99 | 0.99 | 0.99 | 300 |

---

### LSTM Head — Results

**Table 3 — Per-Class Precision, Recall, and F1-Score: LSTM Head**

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| siren | 1.00 | 1.00 | 1.00 | 6 |
| car_horn | 1.00 | 0.83 | 0.91 | 6 |
| glass_breaking | 0.86 | 1.00 | 0.92 | 6 |
| clock_alarm | 1.00 | 0.83 | 0.91 | 6 |
| ambient | 1.00 | 1.00 | 1.00 | 276 |
| **Accuracy** | — | — | **0.99** | 300 |
| **Macro Avg** | **0.97** | **0.93** | **0.95** | 300 |
| **Weighted Avg** | 0.99 | 0.99 | 0.99 | 300 |

---

### Figure 3 — Confusion Matrix: LSTM Head

![LSTM Head Confusion Matrix](../results/lstm_confusion_matrix.png)

**Figure 3.** Confusion matrix for the LSTM classification head. The LSTM head introduces one additional false positive on glass_breaking (classified as ambient by the Dense head is now correctly classified, but an ambient sample is classified as glass_breaking). This single additional false positive reduces the glass_breaking precision from 1.00 to 0.86 and the macro-F1 from 0.96 to 0.95.

---

### Figure 4 — Learning Curves: LSTM Head

![LSTM Head Learning Curves](../results/lstm_learning_curves.png)

**Figure 4.** Training and validation accuracy curves for the LSTM head. The LSTM converges similarly to the Dense head but with slightly more oscillation in validation accuracy in early epochs, consistent with the higher complexity of the temporal model (~599K parameters vs ~296K for Dense).

---

### Ablation Study — Effect of Dropout Regularisation

To quantify the contribution of dropout layers, two pipeline variants are compared on the same train/test split.

**Table 4 — Ablation Study: No Dropout vs With Dropout**

| Configuration | Overall Accuracy | Macro-F1 | Glass-Breaking F1 |
|--------------|-----------------|----------|-------------------|
| No Dropout (Baseline) | 0.99 | 0.96 | 1.00 |
| With Dropout (0.3 + 0.2) | 0.99 | 0.96 | 1.00 |
| Dropout only (without BatchNorm) | 0.96 | 0.69 | 0.00 |

### Figure 5 — Confusion Matrix: Baseline (No Dropout)

![Baseline Confusion Matrix](../results/baseline/confusion_matrix.png)

**Figure 5.** Confusion matrix for the baseline configuration with no dropout and no batch normalisation. Overall performance is similar to the final model on this dataset, but generalisation on more diverse or noisy data would be expected to degrade without regularisation.

---

### Figure 6 — Learning Curves: Baseline (No Dropout)

![Baseline Learning Curves](../results/baseline/learning_curves.png)

**Figure 6.** Learning curves for the baseline no-dropout configuration. The training curve is slightly ahead of the validation curve compared to the regularised model, showing early signs of overfitting tendency that would likely worsen with larger or noisier datasets.

---

### Figure 7 — Confusion Matrix: Dropout Configuration

![Dropout Confusion Matrix](../results/dropout/confusion_matrix.png)

**Figure 7.** Confusion matrix for the intermediate dropout-only configuration (without batch normalisation). This variant shows significantly degraded performance (macro-F1 = 0.69), with glass_breaking being entirely undetected (F1 = 0.00), illustrating that dropout alone without batch normalisation on this embedding dimensionality produces unstable training.

---

### Figure 8 — Screenshot: Prediction Interface

![Prediction Interface](../results/new_predict.png)

**Figure 8.** The Streamlit Predict page. A user uploads a WAV file and receives the full inference pipeline trace: waveform plot, mel spectrogram, YAMNet's raw top-10 class predictions, and the trained head's 5-class output with a confidence bar and predicted label banner.

---

### Figure 9 — Screenshot: 3D Embedding Space

![3D Embedding Space](../results/new_embedding3d.png)

**Figure 9.** PCA 3D scatter plot of all 2000 YAMNet embeddings, colour-coded by class. Emergency classes form compact, separated clusters away from the large ambient cloud. This visualisation is direct evidence that YAMNet's 1024-dimensional space already provides good separability for our 5 classes — which explains why a small Dense head is sufficient to learn the classification boundary.

---

### Figure 10 — Screenshot: YAMNet vs Trained Head Comparison

![YAMNet vs Trained Comparison](../results/new_comparison.png)

**Figure 10.** The YAMNet vs Trained Head comparison page from the Streamlit dashboard. Side-by-side bar charts show per-class accuracy for the rule-based YAMNet and the trained Dense head. The ambient bar is the only one that differs — confirming that all performance gain is in false-alarm suppression, not in emergency class detection.

---

### Figure 11 — Screenshot: Overfitting Evidence

![Overfitting Evidence](../results/new_overfitting.png)

**Figure 11.** The Overfitting Analysis page. It presents five lines of evidence that the 99% accuracy is not memorisation: (1) train accuracy ≈ val accuracy ≈ test accuracy across all three splits; (2) confusion matrix shows only 4 errors on 300 samples; (3) the model generalises to uploaded external WAV files in the Predict page; (4) dropout and BatchNorm were applied; (5) YAMNet embeddings already provide separation (Figure 9), making memorisation of raw audio features impossible.

---

### Model Size and Inference Speed

**Table 5 — Model Deployment Metrics**

| Model | Parameters | .h5 Size | .tflite Size | Inference Time |
|-------|-----------|----------|--------------|----------------|
| Dense Head | ~296,000 | — | ~302 KB | ~46 ms |
| LSTM Head | ~599,000 | — | ~626 KB | — |

Both TFLite models are well within the range of on-device inference on an Android smartphone. The Dense head at 302 KB and ~46 ms per inference satisfies both the size target (< 500 KB) and the latency target (< 50 ms) for the use case.

---

### Experiment Summary

**Table 6 — All Experiments Compared**

| Experiment | Dropout | BatchNorm | Augmentation | Overall Accuracy | Macro-F1 |
|------------|---------|-----------|--------------|-----------------|----------|
| YAMNet Baseline (rules, no training) | — | — | — | 89.3% | — |
| Dense — No Regularisation | No | No | No | 99.0% | 0.96 |
| Dense — Dropout Only | Yes | No | No | 96.0% | 0.69 |
| Dense — Full (Dropout + BatchNorm) | Yes | Yes | No | **99.3%** | **0.96** |
| LSTM — Full | Yes | No | No | 99.0% | 0.95 |

**Winner: Dense head with Dropout + BatchNorm** — highest overall accuracy and macro-F1, smallest model size, fastest inference.

---

## CONCLUSION

StreetSense successfully demonstrates that transfer learning using a frozen YAMNet backbone combined with a lightweight trained Dense classification head can achieve high-accuracy real-time emergency sound detection suitable for integration into earphone systems.

**Key results achieved:**
- **99.3% overall test accuracy** on the 5-class emergency/ambient classification task
- **Macro-F1 of 0.96** across all 5 classes
- **+10 percentage point improvement** over the rule-based YAMNet baseline, entirely in ambient false-alarm suppression — the most practically important axis
- **~302 KB TFLite model** with ~46 ms inference latency, deployable on-device
- The simpler Dense head outperforms the more complex LSTM head (macro-F1 0.96 vs 0.95), and is recommended for deployment

**Honest limitations:**
1. The emergency class test sets are small (6 samples each). One misclassification shifts a class F1 score by ~17 points; macro-F1 is stable but per-class numbers carry noise.
2. Models are trained on isolated, clean ESC-50 clips. Real microphone audio includes room reverb, codec artefacts, and partial sound events — addressed partially by `realtime_dsp.py` normalisation, but data augmentation (noise overlay, reverb simulation) is the robust next step.
3. The TFLite export uses dynamic-range quantization (~302 KB), not the stricter INT8 quantization (~150 KB target); both are phone-deployable.
4. The LSTM head shows that temporal ordering of the 10 YAMNet frames adds minimal value over mean-pooling for stationary 5-second clips — shuffling frames at test time barely affects accuracy, indicating the LSTM is behaving as a smarter pooling function rather than a true sequential model.

**Future work:**
- Data augmentation with room impulse responses and microphone noise profiles to close the lab-to-real-world domain gap
- Active learning to fine-tune on user-collected real-world samples
- Full INT8 quantization for further size reduction
- Integration into a native Android application with background service and music ducking via the Audio Focus API

The project establishes that a 4-week machine learning sprint, using freely available tools and a laptop CPU, can produce a deployable safety-relevant audio classifier — with the entire training pipeline taking under 5 minutes per experiment on commodity hardware.

---

## REFERENCES

1. Gemmeke, J. F., et al. (2017). *Audio Set: An ontology and human-labeled dataset for audio events.* IEEE ICASSP 2017.

2. Howard, A. G., et al. (2017). *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications.* arXiv:1704.04861.

3. Piczak, K. J. (2015). *ESC: Dataset for Environmental Sound Classification.* ACM Multimedia 2015.

4. TensorFlow Hub — YAMNet model: https://tfhub.dev/google/yamnet/1

5. McFee, B., et al. (2015). *librosa: Audio and music signal analysis in Python.* SciPy 2015.

6. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825–2830.

7. Srivastava, N., et al. (2014). *Dropout: A Simple Way to Prevent Neural Networks from Overfitting.* JMLR 15, 1929–1958.

8. Ioffe, S., & Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* ICML 2015.
