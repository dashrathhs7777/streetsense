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
