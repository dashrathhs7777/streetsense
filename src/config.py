"""Central configuration: paths, class mapping, and audio/training constants.

Everything that another module might need to agree on lives here so the
notebook and the scripts stay in sync. Paths are resolved relative to the
project root (the parent of this ``src`` package), so imports work the same
whether you run from the repo root or from inside ``notebooks/``.
"""

from pathlib import Path

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
ESC50_DIR = DATA_DIR / "ESC-50"
ESC50_AUDIO_DIR = ESC50_DIR / "audio"
ESC50_META_CSV = ESC50_DIR / "meta" / "esc50.csv"
AMBIENT_NOISE_DIR = DATA_DIR / "ambient_noise"

X_EMBEDDINGS_PATH = DATA_DIR / "X_embeddings.npy"
Y_LABELS_PATH     = DATA_DIR / "y_labels.npy"

# LSTM pipeline — raw frame sequences instead of mean-pooled embeddings
X_FRAMES_PATH     = DATA_DIR / "X_frames.npy"   # shape (2000, 10, 1024)

MODELS_DIR = PROJECT_ROOT / "models"
KERAS_MODEL_PATH      = MODELS_DIR / "emergency_detector.h5"
TFLITE_MODEL_PATH     = MODELS_DIR / "emergency_detector.tflite"
LSTM_MODEL_PATH       = MODELS_DIR / "emergency_detector_lstm.h5"
LSTM_TFLITE_PATH      = MODELS_DIR / "emergency_detector_lstm.tflite"

# YAMNet produces exactly 10 frames for a 5-second 16kHz clip
N_FRAMES = 10

RESULTS_DIR = PROJECT_ROOT / "results"

# --- Classes ---------------------------------------------------------------
# ESC-50 category names that map to a dedicated emergency class. Anything not
# listed here collapses into the negative "ambient" class.
TARGET_CLASSES = ["siren", "car_horn", "glass_breaking", "clock_alarm"]

LABEL_MAP = {
    "siren": 0,
    "car_horn": 1,
    "glass_breaking": 2,
    "clock_alarm": 3,
    "ambient": 4,
}

# Index-ordered names for reports / confusion matrices.
CLASS_NAMES = [name for name, _ in sorted(LABEL_MAP.items(), key=lambda kv: kv[1])]
NUM_CLASSES = len(LABEL_MAP)

# --- Audio -----------------------------------------------------------------
SAMPLE_RATE = 16000          # YAMNet requires 16kHz mono
CLIP_DURATION = 5.0          # ESC-50 clips are exactly 5 seconds
EMBEDDING_DIM = 1024         # YAMNet embedding width

# --- Model / training ------------------------------------------------------
YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"
RANDOM_SEED = 42

# Split sizes. test=0.15 of all; val=0.18 of the remaining 0.85 ≈ 0.15 of all.
TEST_SIZE = 0.15
VAL_SIZE_OF_REMAINING = 0.18

EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001


def ensure_dirs() -> None:
    """Create output directories if they do not exist yet."""
    for d in (DATA_DIR, AMBIENT_NOISE_DIR, MODELS_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
