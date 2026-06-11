"""Inference API for the Audio Aura web frontend.

Serves the trained Dense / LSTM heads (+ frozen YAMNet) over HTTP so the
browser can stream microphone windows to the real model.

Run from the repo root:
    uvicorn server.api:app --port 8000
or:
    python server/api.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from src import config
from src.realtime_dsp import SILENCE_RMS, prepare_buffer

app = FastAPI(title="Audio Aura Inference API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local demo — browser pages on any localhost port
    allow_methods=["*"],
    allow_headers=["*"],
)

_models: dict = {}  # lazy: "yamnet" | "dense" | "lstm"


def _get_yamnet():
    if "yamnet" not in _models:
        from src.embeddings import load_yamnet

        _models["yamnet"] = load_yamnet()
    return _models["yamnet"]


def _get_head(name: str):
    if name not in _models:
        import tensorflow as tf

        path = config.LSTM_MODEL_PATH if name == "lstm" else config.KERAS_MODEL_PATH
        _models[name] = tf.keras.models.load_model(str(path))
    return _models[name]


def _classify(audio: np.ndarray, model_name: str) -> np.ndarray:
    """YAMNet embeddings -> selected head -> (5,) probabilities."""
    _, embeddings_t, _ = _get_yamnet()(audio)
    emb = embeddings_t.numpy()

    if model_name == "lstm":
        n = config.N_FRAMES
        if len(emb) < n:
            pad = np.zeros((n - len(emb), config.EMBEDDING_DIM), dtype=np.float32)
            emb = np.vstack([emb, pad])
        x = emb[:n].reshape(1, n, config.EMBEDDING_DIM).astype(np.float32)
    else:
        x = emb.mean(axis=0).reshape(1, -1).astype(np.float32)

    return _get_head(model_name).predict(x, verbose=0)[0]


@app.get("/health")
def health(warm: str | None = Query(default=None, pattern="^(dense|lstm)$")):
    """Liveness + optional model warm-up (first TF call is slow)."""
    t0 = time.perf_counter()
    if warm:
        silence = np.zeros(int(config.SAMPLE_RATE * config.CLIP_DURATION), np.float32)
        _classify(silence, warm)
    return {
        "status": "ok",
        "dense_available": config.KERAS_MODEL_PATH.exists(),
        "lstm_available": config.LSTM_MODEL_PATH.exists(),
        "warmed": warm,
        "warm_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.post("/predict")
async def predict(request: Request, model: str = Query(default="dense", pattern="^(dense|lstm)$")):
    """Classify one audio window.

    Body: raw little-endian float32 PCM, 16 kHz mono, ideally 5 s (80 000
    samples). Shorter windows are zero-padded — accuracy suffers below ~5 s
    because the heads were trained on full 5 s clips.
    """
    raw = await request.body()
    audio = np.frombuffer(raw, dtype=np.float32).copy()

    target = int(config.SAMPLE_RATE * config.CLIP_DURATION)
    if len(audio) < target:
        audio = np.pad(audio, (0, target - len(audio)))
    audio = audio[:target]

    rms = float(np.sqrt(np.mean(audio[-config.SAMPLE_RATE :] ** 2)))
    if rms < SILENCE_RMS:
        return {"silent": True, "rms": rms, "pred": "ambient", "confidence": None,
                "probs": {c: 0.0 for c in config.CLASS_NAMES}, "inference_ms": 0.0}

    t0 = time.perf_counter()
    probs = _classify(prepare_buffer(audio), model)
    elapsed = (time.perf_counter() - t0) * 1000

    idx = int(np.argmax(probs))
    return {
        "silent": False,
        "rms": rms,
        "pred": config.CLASS_NAMES[idx],
        "confidence": float(probs[idx]),
        "probs": {c: float(p) for c, p in zip(config.CLASS_NAMES, probs)},
        "inference_ms": round(elapsed, 1),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
