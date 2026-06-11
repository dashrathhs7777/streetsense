"""Real-Time Detection: classify the laptop microphone once per second.

Audio is captured directly with ``sounddevice`` (no browser/WebRTC hop —
the app runs on the same machine as the mic). A background PortAudio
callback fills a rolling 5-second buffer; a Streamlit fragment wakes every
second, runs YAMNet + the selected head, and appends the verdict to a
card strip.

The buffer is preprocessed to match the training distribution — the head
only saw full-loudness 5s ESC-50 clips, so quiet mic audio looks like
"ambient" to it:

1. peak-normalize to 0.9 (recovers training loudness), then
2. noise-gate 25ms blocks below 8% of the loudest block (recovers the
   crash-surrounded-by-near-silence structure of ESC-50 clips).
"""

import threading
import time
from datetime import datetime

import numpy as np
import streamlit as st

from src import config
from src.realtime_dsp import SILENCE_RMS, prepare_buffer
from src.ui import components, loaders, theme

HISTORY_LEN = 12
# keep showing an emergency banner for this many ticks after the last hit
ALERT_HOLD = 3


class MicCapture:
    """Background microphone capture into a rolling 5-second buffer."""

    def __init__(self, seconds: float = config.CLIP_DURATION):
        import sounddevice as sd

        self._lock = threading.Lock()
        try:
            # ask PortAudio for 16kHz directly so no resampling is needed
            self.device_sr = config.SAMPLE_RATE
            stream = sd.InputStream(
                samplerate=self.device_sr, channels=1, dtype="float32",
                callback=self._callback,
            )
        except Exception:
            # device refuses 16kHz — capture at its native rate, resample later
            self.device_sr = int(sd.query_devices(kind="input")["default_samplerate"])
            stream = sd.InputStream(
                samplerate=self.device_sr, channels=1, dtype="float32",
                callback=self._callback,
            )
        self._buffer = np.zeros(int(self.device_sr * seconds), dtype=np.float32)
        self._stream = stream
        self._stream.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        chunk = indata[:, 0].copy()
        with self._lock:
            self._buffer = np.roll(self._buffer, -len(chunk))
            self._buffer[-len(chunk):] = chunk

    def latest(self, seconds: float) -> np.ndarray:
        """The most recent ``seconds`` of audio, resampled to 16kHz."""
        with self._lock:
            buf = self._buffer.copy()
        buf = buf[-int(self.device_sr * seconds):]
        if self.device_sr != config.SAMPLE_RATE:
            import librosa

            buf = librosa.resample(
                buf, orig_sr=self.device_sr, target_sr=config.SAMPLE_RATE
            )
        return buf.astype(np.float32)

    def stop(self) -> None:
        self._stream.stop()
        self._stream.close()


def render() -> None:
    lstm = components.use_lstm()

    theme.page_header(
        "🎙️ Real-Time Sound Detection",
        "The microphone is captured directly on this machine. YAMNet + the "
        "selected head classify the latest audio window every second — each "
        "result drops into the card strip below.",
    )

    try:
        import sounddevice  # noqa: F401
    except ImportError:
        st.error("Missing package. Run: `pip install sounddevice` then restart the app.")
        st.stop()

    components.require_model(lstm)

    threshold = st.slider(
        "Alert threshold (lower = more sensitive)", 0.20, 0.90, 0.40, 0.05,
        help="The model classifies the last 5 seconds of audio once per "
        "second — 5s matches the clips it was trained on.",
    )

    listening = st.toggle("🎙️ Microphone", value=False)
    st.session_state.setdefault("rt_history", [])

    if not listening:
        if "rt_mic" in st.session_state:
            st.session_state.rt_mic.stop()
            del st.session_state["rt_mic"]
        st.info("Flip the toggle to start the microphone. Audio never leaves this machine.")
        if st.session_state.rt_history:
            st.subheader("Last session")
            _history_cards(st.session_state.rt_history)
        return

    if "rt_mic" not in st.session_state:
        try:
            st.session_state.rt_mic = MicCapture()
        except Exception as exc:
            st.error(f"Could not open the microphone: {exc}")
            st.stop()
        with st.spinner("Warming up YAMNet + model (first run only)…"):
            silence = np.zeros(
                int(config.SAMPLE_RATE * config.CLIP_DURATION), dtype=np.float32
            )
            loaders.predict_probs(silence, lstm)

    @st.fragment(run_every=1.0)
    def live_panel() -> None:
        mic = st.session_state.get("rt_mic")
        if mic is None:
            return

        audio = mic.latest(config.CLIP_DURATION)
        level = float(np.sqrt(np.mean(audio[-config.SAMPLE_RATE:] ** 2)))
        stamp = datetime.now().strftime("%H:%M:%S")

        if level < SILENCE_RMS:
            # VAD gate: no meaningful sound, don't wake the model
            entry = {"time": stamp, "class": "ambient", "conf": None,
                     "triggered": False, "silent": True, "ms": 0.0}
            probs = None
        else:
            t0 = time.perf_counter()
            probs = loaders.predict_probs(prepare_buffer(audio), lstm)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            emergencies = [
                (c, float(p))
                for c, p in zip(config.CLASS_NAMES, probs)
                if c != "ambient" and float(p) >= threshold
            ]
            if emergencies:
                cls, conf = max(emergencies, key=lambda x: x[1])
            else:
                idx = int(np.argmax(probs))
                cls, conf = config.CLASS_NAMES[idx], float(probs[idx])
            entry = {"time": stamp, "class": cls, "conf": conf,
                     "triggered": bool(emergencies), "silent": False,
                     "ms": elapsed_ms}

        st.session_state.rt_history = (
            st.session_state.rt_history + [entry]
        )[-HISTORY_LEN:]

        # --- verdict (held for a few ticks so brief sounds stay visible) -----
        recent = st.session_state.rt_history[-ALERT_HOLD:]
        held = next((h for h in reversed(recent) if h["triggered"]), None)
        if held is not None:
            ago = "" if held is entry else "  ·  a moment ago"
            st.error(
                f"## {theme.CLASS_EMOJI[held['class']]} EMERGENCY DETECTED: "
                f"{held['class'].replace('_', ' ').upper()} — "
                f"{held['conf'] * 100:.0f}%{ago}"
            )
        elif entry["silent"]:
            st.info("## 🔇 Silence — VAD gate keeping the model idle")
        else:
            st.success(
                f"## {theme.CLASS_EMOJI['ambient']} Safe — Ambient  ·  "
                f"{entry['conf'] * 100:.0f}%"
            )

        st.progress(min(1.0, level * 12), text=f"Mic level (RMS {level:.4f})")

        if probs is not None:
            cols = st.columns(len(config.CLASS_NAMES))
            pairs = sorted(
                zip(config.CLASS_NAMES, probs), key=lambda x: x[1], reverse=True
            )
            for col, (cls, p) in zip(cols, pairs):
                delta = None
                if cls != "ambient" and float(p) >= threshold:
                    delta = "⚠️ alert!"
                col.metric(theme.class_label(cls), f"{float(p) * 100:.1f}%", delta=delta)
            st.caption(
                f"Inference: {entry['ms']:.0f} ms · classifying the last 5s, "
                "normalized + noise-gated to match training loudness"
            )

        st.subheader("Every second, one card")
        _history_cards(st.session_state.rt_history)

    live_panel()


def _history_cards(history: list[dict]) -> None:
    """Rolling strip of per-second results, newest first."""
    cards = []
    for i, h in enumerate(reversed(history)):
        newest = i == 0
        if h["silent"]:
            color, icon, title, conf = "#475569", "🔇", "Silence", "—"
        else:
            color = theme.CLASS_COLORS[h["class"]]
            icon = theme.CLASS_EMOJI[h["class"]]
            title = theme.class_title(h["class"])
            conf = f"{h['conf'] * 100:.0f}%"
        glow = f"box-shadow:0 0 12px {color}66;" if (newest and h["triggered"]) else ""
        cards.append(
            f'<div style="background:{theme.PANEL};border:1px solid '
            f'{color if h["triggered"] or newest else theme.BORDER};'
            f"border-top:3px solid {color};border-radius:10px;"
            f'padding:.55rem .8rem;min-width:96px;text-align:center;{glow}">'
            f'<div style="font-size:1.3rem">{icon}</div>'
            f'<div style="font-weight:600;font-size:.8rem">{title}</div>'
            f'<div style="color:{color};font-weight:700">{conf}</div>'
            f'<div style="color:{theme.MUTED};font-size:.7rem">{h["time"]}'
            f'{" · now" if newest else ""}</div></div>'
        )
    st.markdown(
        '<div style="display:flex;gap:.5rem;flex-wrap:wrap">'
        + "".join(cards)
        + "</div>",
        unsafe_allow_html=True,
    )
