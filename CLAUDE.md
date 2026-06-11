# CLAUDE.md — StreetSense Project Context

## Project Overview

StreetSense is a smart ambient sound detection system for earphone users.
The goal is to detect emergency sounds (sirens, car horns, alarms) using
on-device ML and automatically duck music volume when a threat is detected.

This is a 2nd year engineering ML course project with a 4-week sprint.
The deliverable is a Google Colab notebook + trained model + evaluation
metrics. An Android app is optional bonus only.

---

## Problem Statement

People wearing earphones miss important ambient sounds:
- Their name being called (social/professional context)
- Emergency sounds — sirens, car horns, fire alarms (safety context)
- Public announcements — PA systems, intercoms

Existing solutions (transparency mode) pass all sound through equally
with zero intelligence. StreetSense solves this with targeted ML detection.

---

## Final Technical Approach (Locked)

### ML Strategy: Transfer Learning on YAMNet

- YAMNet is Google's pretrained audio classifier (trained on AudioSet —
  400M+ YouTube audio samples, 521 sound classes)
- YAMNet is used as a FROZEN feature extractor only — it is NOT retrained
- YAMNet takes raw 16kHz mono audio and outputs 1024-dim embeddings
- A custom Dense classification head is trained ON TOP of YAMNet embeddings
- This Dense head is the student's original ML contribution
- The Dense head collapses N frames of 1024-dim embeddings into one vector
  via averaging, then classifies into 5 classes

### Why This Approach

- Training YAMNet from scratch is impossible (Google used TPU clusters,
  millions of clips, weeks of compute)
- Using YAMNet out of box with no training = integration project, not ML
- Fine-tuning = real ML work (training, evaluation, analysis) that is
  achievable on a laptop CPU in 2-5 minutes
- Dense head has ~296,000 parameters — extremely lightweight

---

## Dataset

### Primary: ESC-50
- 2000 labeled environmental sound clips
- 50 categories, 40 clips per category
- Each clip exactly 5 seconds long, 44.1kHz (resampled to 16kHz)
- Free download: github.com/karolpiczak/ESC-50

### File Structure After Download
```
ESC-50/
├── audio/          # 2000 .wav files
│   ├── 1-100032-A-0.wav
│   └── ...
└── meta/
    └── esc50.csv   # filename, fold, target, category, esc10 columns
```

### Class Mapping (5 classes)
```python
TARGET_CLASSES = ['siren', 'car_horn', 'glass_breaking', 'clock_alarm']
# Everything not in TARGET_CLASSES → 'ambient' (negative class)

LABEL_MAP = {
    'siren':          0,
    'car_horn':       1,
    'glass_breaking': 2,
    'clock_alarm':    3,
    'ambient':        4
}
```

### Class Distribution After Mapping
```
siren          → 40 clips
car_horn       → 40 clips
glass_breaking → 40 clips
clock_alarm    → 40 clips
ambient        → 1600 clips (all remaining categories)
```

### Data Split
```
70% Training   → model learns from this
15% Validation → hyperparameter tuning
15% Test       → final honest evaluation, touch ONCE at the end
```

Use stratify=y in train_test_split to preserve class balance.

---

## Full ML Pipeline

```
ESC-50 Dataset (2000 clips)
      ↓
Data Preparation
  - Filter and map to 5 classes
  - Load audio at 16kHz mono
  - Pad/trim to exactly 5 seconds
      ↓
Data Augmentation (expand small classes)
  - Gaussian noise
  - Time stretch (0.8x to 1.2x)
  - Pitch shift (-2 to +2 semitones)
  - Background noise overlay
  Target: 200+ clips per emergency class
      ↓
YAMNet Feature Extraction (FROZEN — runs ONCE)
  - Input: raw float32 audio array at 16kHz
  - Output: embeddings shape (N_frames, 1024)
  - Average across frames → shape (1024,)
  - Save all embeddings to disk as .npy files
      ↓
Train/Val/Test Split (70/15/15)
      ↓
Dense Head Training (YOUR MODEL)
  - Input: (1024,) embedding vector
  - Output: (5,) class probabilities
  - Training time: 2-5 minutes on CPU
      ↓
Evaluation & Metrics
  - Accuracy, Precision, Recall, F1
  - Confusion matrix
  - Learning curves (train vs val)
  - Inference time measurement
      ↓
Export to TFLite
  - INT8 quantization
  - Target size: under 200KB
      ↓
(Optional) Android App Demo
```

---

## Model Architecture

### YAMNet (frozen — do not modify)
```python
import tensorflow_hub as hub
yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')
# Input:  float32 array, 16kHz mono, any length
# Output: scores (N,521), embeddings (N,1024), spectrogram (N,64)
```

### Custom Dense Head (train this)
```python
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1024,)),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(5, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
```

Total trainable parameters: ~296,000
Training hardware required: CPU only (laptop or free Colab tier)

---

## Core Logic — All Functions

### Audio Loading
```python
import librosa
import numpy as np

def load_audio(filepath, duration=5.0, sr=16000):
    audio, _ = librosa.load(filepath, sr=sr, mono=True)
    target_length = int(sr * duration)
    if len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))
    else:
        audio = audio[:target_length]
    return audio.astype(np.float32)
```

### Embedding Extraction (run once, save results)
```python
def extract_embedding(audio, yamnet_model):
    scores, embeddings, spectrogram = yamnet_model(audio)
    return np.mean(embeddings.numpy(), axis=0)  # shape: (1024,)

# Extract all embeddings and save
X, y = [], []
for _, row in df.iterrows():
    audio = load_audio(f"ESC-50/audio/{row['filename']}")
    embedding = extract_embedding(audio, yamnet_model)
    X.append(embedding)
    y.append(LABEL_MAP[row['label']])

np.save('X_embeddings.npy', np.array(X))
np.save('y_labels.npy', np.array(y))
```

### Data Augmentation
```python
import audiomentations as A

augment = A.Compose([
    A.AddGaussianNoise(p=0.5),
    A.TimeStretch(min_rate=0.8, max_rate=1.2, p=0.5),
    A.PitchShift(min_semitones=-2, max_semitones=2, p=0.4),
    A.AddBackgroundNoise(sounds_path="./ambient_noise/", p=0.5),
])

# For each original clip generate 5 augmented versions
def augment_clip(audio, n=5):
    return [augment(samples=audio, sample_rate=16000) for _ in range(n)]
```

### Train/Val/Test Split
```python
from sklearn.model_selection import train_test_split

X = np.load('X_embeddings.npy')
y = np.load('y_labels.npy')

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.18, random_state=42, stratify=y_temp
)

print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
```

### Training with Callbacks
```python
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            patience=10,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            patience=5,
            factor=0.5
        )
    ]
)
```

### Evaluation
```python
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

y_pred = np.argmax(model.predict(X_test), axis=1)

# Classification report
print(classification_report(
    y_test, y_pred,
    target_names=['siren','car_horn','glass_breaking',
                  'clock_alarm','ambient']
))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm)
disp.plot()
plt.title('Confusion Matrix')
plt.savefig('results/confusion_matrix.png')

# Learning curves
plt.figure()
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Learning Curves')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('results/learning_curves.png')
```

### YAMNet Baseline (run this FIRST before any training)
```python
# Measure raw YAMNet accuracy on your classes before fine-tuning
# This is Row 1 of your results table — your fine-tuned model must beat it

CLASS_NAMES = yamnet_model.class_names
siren_idx = list(CLASS_NAMES).index('Siren')

correct = 0
siren_files = df[df['category'] == 'siren']['filename'].values

for fname in siren_files:
    audio = load_audio(f'ESC-50/audio/{fname}')
    scores, _, _ = yamnet_model(audio)
    mean_scores = np.mean(scores.numpy(), axis=0)
    if np.argmax(mean_scores) == siren_idx:
        correct += 1

baseline_accuracy = correct / len(siren_files)
print(f"YAMNet baseline on sirens: {baseline_accuracy*100:.0f}%")
```

### TFLite Export
```python
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('models/emergency_detector.tflite', 'wb') as f:
    f.write(tflite_model)

print(f"Model size: {len(tflite_model)/1024:.1f} KB")
```

---

## Project File Structure

```
streetsense/
├── CLAUDE.md                       # this file
├── notebooks/
│   └── streetsense_training.ipynb   # main Colab notebook
├── data/
│   ├── ESC-50/                     # downloaded dataset
│   │   ├── audio/                  # 2000 .wav files
│   │   └── meta/
│   │       └── esc50.csv
│   ├── X_embeddings.npy            # extracted embeddings (generated)
│   ├── y_labels.npy                # labels (generated)
│   └── ambient_noise/              # background noise for augmentation
├── models/
│   ├── emergency_detector.h5       # trained Keras model
│   └── emergency_detector.tflite   # exported TFLite model
├── results/
│   ├── confusion_matrix.png
│   ├── learning_curves.png
│   └── classification_report.txt
└── requirements.txt
```

---

## Requirements

```
tensorflow>=2.10
tensorflow-hub
librosa
scikit-learn
audiomentations
numpy
pandas
matplotlib
```

Install command:
```bash
pip install tensorflow tensorflow-hub librosa scikit-learn audiomentations numpy pandas matplotlib
```

---

## 4-Week Sprint Plan

### Week 1 — Data
- Download ESC-50
- Explore CSV metadata, understand structure
- Write load_audio() function
- Filter and map to 5 classes
- Load YAMNet, run on one clip to verify setup
- Extract all 2000 embeddings, save as .npy files
- Run train/val/test split
- Checkpoint: X_train, X_val, X_test arrays ready

### Week 2 — Train First Model
- Build Dense head architecture
- First training run — no augmentation, no dropout
- Plot learning curves
- Get baseline accuracy number
- Debug whatever breaks (something always will)
- Checkpoint: working model, first accuracy number recorded

### Week 3 — Improve and Evaluate
- Add dropout layers, retrain
- Add data augmentation pipeline, retrain
- Generate confusion matrix
- Generate full classification report
- Compare all experiments in a table
- Checkpoint: 4 experiments compared, metrics documented

### Week 4 — Polish and Present
- Final evaluation on test set (touch test set ONCE here)
- Export to TFLite, measure model size
- Measure inference time
- Build presentation slides
- Practice explaining every result out loud
- Checkpoint: notebook + model + slides submitted

---

## Experiments to Run (Week 3)

| Experiment     | Change                        | Purpose                        |
|----------------|-------------------------------|--------------------------------|
| Baseline       | No augmentation, no dropout   | Starting reference point       |
| + Dropout      | Add 0.3 and 0.2 dropout       | Reduce overfitting             |
| + Augmentation | Add noise/pitch/time stretch  | Improve real-world accuracy    |
| + Both         | Dropout + augmentation        | Best combined configuration    |

---

## Evaluation Targets

| Metric            | Minimum acceptable | Target  |
|-------------------|--------------------|---------|
| Overall accuracy  | 65%                | 80%+    |
| Siren F1          | 0.60               | 0.80+   |
| Car horn F1       | 0.60               | 0.75+   |
| Ambient precision | 0.80               | 0.90+   |
| Inference time    | under 50ms         | under 30ms |

The most important number: your fine-tuned model accuracy vs YAMNet
baseline accuracy. That gap is your contribution. Always report both.

---

## Pipeline Components Explained

| Component          | Job                                              | ML work? |
|--------------------|--------------------------------------------------|----------|
| ESC-50             | Labeled training data                            | No       |
| load_audio()       | Resample to 16kHz mono, pad to 5s               | No       |
| Data augmentation  | Expand small classes synthetically               | Yes      |
| YAMNet (frozen)    | Extract 1024-dim acoustic embeddings             | No       |
| np.mean(embeddings)| Collapse N frames into one vector                | No       |
| Dense head         | Learn your 5-class mapping — YOUR contribution   | Yes      |
| Evaluation         | Measure accuracy, F1, confusion matrix           | Yes      |
| TFLite export      | Quantize for on-device inference                 | No       |
| VAD gating         | Filter silence before running ML (optional)      | No       |

---

## Key Concepts Quick Reference

**Transfer learning:** Using a model trained on one task (YAMNet on 521
general sounds) as a starting point for a different but related task
(your 5 emergency classes).

**Frozen layers:** YAMNet weights are not updated during your training.
Only your Dense head weights change. This preserves YAMNet's learned
audio understanding.

**Embeddings:** The 1024-dim numerical fingerprint YAMNet produces for
any audio clip. Rich acoustic features — not human readable but
meaningful to your Dense head.

**Dense head:** Your small neural network (256 → 128 → 5 neurons) that
sits on top of YAMNet embeddings and learns your specific classification.

**VAD gating:** Voice Activity Detection — a signal processing check
(not ML) that asks "is there meaningful sound?" before waking the ML
model. Keeps battery usage low. Runs the ML model only ~5% of the time.

**Confusion matrix:** A grid showing which classes your model confuses
with each other. The most important evaluation output. Required for
your presentation.

**Baseline:** YAMNet out-of-box accuracy on your classes before any
fine-tuning. Always measure and report this first.

---

## What NOT to Do

- Do NOT train YAMNet from scratch
- Do NOT attempt iOS — Android only if app is built
- Do NOT use PyTorch — stay on TensorFlow/Keras
- Do NOT evaluate on test set until model is completely finalised
- Do NOT attempt name detection — out of scope for 4 weeks
- Do NOT build Android app unless all ML work is complete
- Do NOT use React Native or cross-platform frameworks
- Do NOT report only accuracy — always include F1 and confusion matrix
- Do NOT use FSD50K or UrbanSound8K — ESC-50 is enough for 4 weeks

---

## Immediate Next Steps (Start Here)

1. Open colab.research.google.com — new notebook
2. Run: !pip install tensorflow tensorflow-hub librosa audiomentations
3. Run: !git clone https://github.com/karolpiczak/ESC-50.git
4. Load and print df['category'].value_counts() — explore the data
5. Load YAMNet and run on one ESC-50 siren clip
6. Print top 5 YAMNet predictions for that clip
7. Measure YAMNet baseline accuracy on all 40 siren clips
8. Write load_audio() and extract_embedding() functions
9. Extract and save all 2000 embeddings to .npy files
10. Build and train Dense head — first run, record accuracy
11. Plot learning curves after first run
12. Generate confusion matrix
13. Add augmentation, retrain, compare
14. Export best model to TFLite
15. Build final presentation

---

## Student Context

- 2nd year engineering student, Bengaluru, India
- 4-week sprint deadline
- Course requires: proof of concept, model training evidence,
  accuracy metrics, learning curves, confusion matrix
- Project already pitched to teacher — scope is locked
- Primary deliverable: Google Colab notebook + trained model + slides
- Android app: optional bonus only
- No prior deep ML experience — integration-level knowledge is enough