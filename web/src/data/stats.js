// Real numbers from the StreetSense training runs (results/).
// Every component reads from here — nothing is hard-coded in the JSX.

export const API_BASE = "http://127.0.0.1:8000";

export const MODELS = [
  {
    id: "dense",
    name: "Dense Head",
    tagline: "Mean-pooled embedding · the production pick",
    architecture: "Dense(256) → Dense(128) → Dense(5)",
    metrics: [
      { label: "Test Accuracy", value: 99.3, suffix: "%", decimals: 1 },
      { label: "Macro F1", value: 0.96, suffix: "", decimals: 2 },
      { label: "Latency", value: 46.6, suffix: " ms", decimals: 1 },
      { label: "Parameters", value: 296, suffix: "k", decimals: 0 },
    ],
  },
  {
    id: "lstm",
    name: "LSTM Head",
    tagline: "Full 10-frame sequence · temporal aggregator",
    architecture: "LSTM(128) → Dense(64) → Dense(5)",
    metrics: [
      { label: "Test Accuracy", value: 99.0, suffix: "%", decimals: 1 },
      { label: "Macro F1", value: 0.95, suffix: "", decimals: 2 },
      { label: "Latency", value: 45.8, suffix: " ms", decimals: 1 },
      { label: "Parameters", value: 599, suffix: "k", decimals: 0 },
    ],
  },
];

export const HEADLINE_STATS = [
  { label: "Baseline → Fine-tuned", value: 99.3, suffix: "%", decimals: 1, note: "vs 89.3% YAMNet rules" },
  { label: "On-device model size", value: 302, suffix: " KB", decimals: 0, note: "INT8 TFLite export" },
  { label: "Sound classes", value: 5, suffix: "", decimals: 0, note: "siren · horn · glass · alarm · ambient" },
  { label: "Training clips", value: 2000, suffix: "", decimals: 0, note: "ESC-50 dataset" },
];

export const DETECTION_CLASSES = [
  { id: "siren", label: "Siren", short: "SIR", emergency: true },
  { id: "car_horn", label: "Car Horn", short: "HRN", emergency: true },
  { id: "glass_breaking", label: "Glass Breaking", short: "GLS", emergency: true },
  { id: "clock_alarm", label: "Clock Alarm", short: "ALM", emergency: true },
  { id: "ambient", label: "Ambient", short: "AMB", emergency: false },
];

// ── Model architecture (for the animated pipeline diagram) ─────────────
// Param counts from model.summary(): Dense ≈296k, LSTM ≈599k trainable.
export const ARCHITECTURE = {
  shared: [
    { label: "Raw Audio", sub: "5 s · 16 kHz mono", shape: "(80,000)" },
    { label: "YAMNet", sub: "3.7M params · AudioSet", shape: "(10 × 1024)", frozen: true },
  ],
  dense: [
    { label: "Mean Pool", sub: "10 frames → 1 vector", shape: "(1024)" },
    { label: "Dense 256", sub: "ReLU · 262k params", shape: "(256)" },
    { label: "Dense 128", sub: "ReLU · 33k params", shape: "(128)" },
    { label: "Softmax", sub: "5 classes", shape: "(5)", out: true },
  ],
  lstm: [
    { label: "Sequence", sub: "keep all 10 frames", shape: "(10 × 1024)" },
    { label: "LSTM 128", sub: "590k params", shape: "(128)" },
    { label: "Dense 64", sub: "ReLU · 8k params", shape: "(64)" },
    { label: "Softmax", sub: "5 classes", shape: "(5)", out: true },
  ],
};

// ── Confusion matrix — Dense head, held-out test set, n = 300 ──────────
// Rows = true class, cols = predicted (order = DETECTION_CLASSES).
// Reconstructed from results/classification_report.txt.
export const CONFUSION_MATRIX = [
  [6, 0, 0, 0, 0],
  [0, 5, 0, 0, 1],
  [0, 0, 6, 0, 0],
  [0, 0, 0, 5, 1],
  [0, 0, 0, 0, 276],
];

// ── Rule-based YAMNet vs trained head (results/yamnet_comparison.json) ─
export const BASELINE_VS_TRAINED = [
  { label: "Siren", rules: 100.0, trained: 100.0 },
  { label: "Car Horn", rules: 83.3, trained: 83.3 },
  { label: "Glass Breaking", rules: 100.0, trained: 100.0 },
  { label: "Clock Alarm", rules: 83.3, trained: 83.3 },
  { label: "Ambient", rules: 89.1, trained: 100.0, gap: "+10.9 pp — the entire improvement" },
  { label: "Overall", rules: 89.3, trained: 99.3, overall: true },
];
