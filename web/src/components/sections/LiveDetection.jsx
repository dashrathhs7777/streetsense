import { useCallback, useEffect, useRef, useState } from "react";

import { DETECTION_CLASSES } from "../../data/stats.js";
import { useMic } from "../../hooks/useMic.js";
import { checkHealth, predict, warmModel } from "../../lib/api.js";
import "./live-detection.css";

const HISTORY_LEN = 10; // one card per second, last 10 seconds
const EQ_BARS = 32;

export default function LiveDetection() {
  const mic = useMic();

  const [api, setApi] = useState("checking"); // checking | ok | offline
  const [phase, setPhase] = useState("idle"); // idle | starting | loading-model | live
  const [model, setModel] = useState("dense");
  const [latest, setLatest] = useState(null);
  const [history, setHistory] = useState([]);
  const [errorMsg, setErrorMsg] = useState(null);

  const tickRef = useRef(null);
  const modelRef = useRef(model);
  modelRef.current = model;

  // ── API availability: poll until found, then trust it ───────────────
  useEffect(() => {
    let stop = false;
    const probe = async () => {
      const h = await checkHealth();
      if (!stop) setApi(h ? "ok" : "offline");
      if (!stop && !h) setTimeout(probe, 5000);
    };
    probe();
    return () => {
      stop = true;
    };
  }, []);

  const stopAll = useCallback(() => {
    clearInterval(tickRef.current);
    mic.stop();
    setPhase("idle");
  }, [mic]);

  useEffect(() => () => stopAll(), []); // teardown on unmount

  // ── one classification per second ────────────────────────────────────
  const tick = useCallback(async () => {
    const win = mic.getWindow();
    if (!win) return;
    try {
      const r = await predict(win, modelRef.current);
      const entry = {
        t: new Date().toLocaleTimeString([], { minute: "2-digit", second: "2-digit" }),
        cls: r.pred,
        conf: r.confidence,
        silent: r.silent,
        threat: !r.silent && r.pred !== "ambient" && r.confidence >= 0.4,
        ms: r.inference_ms,
        probs: r.probs,
      };
      setLatest(entry);
      setHistory((h) => [...h, entry].slice(-HISTORY_LEN));
    } catch {
      setApi("offline");
      stopAll();
    }
  }, [mic, stopAll]);

  const begin = useCallback(async () => {
    setErrorMsg(null);
    setPhase("starting");
    const ok = await mic.start();
    if (!ok) {
      setErrorMsg(mic.error ?? "Microphone unavailable");
      setPhase("idle");
      return;
    }
    setPhase("loading-model");
    try {
      await warmModel(modelRef.current); // first TF call traces the graph (~10 s)
    } catch {
      setApi("offline");
      mic.stop();
      setPhase("idle");
      return;
    }
    setPhase("live");
    tickRef.current = setInterval(tick, 1000);
  }, [mic, tick]);

  const switchModel = useCallback(
    async (next) => {
      if (next === modelRef.current) return;
      setModel(next);
      if (phase === "live") {
        clearInterval(tickRef.current);
        setPhase("loading-model");
        try {
          await warmModel(next);
          setPhase("live");
          tickRef.current = setInterval(tick, 1000);
        } catch {
          setApi("offline");
          stopAll();
        }
      }
    },
    [phase, tick, stopAll],
  );

  const threat = latest?.threat ?? false;

  return (
    <section id="live" className="section">
      <div className="stats-head" style={{ marginBottom: "2.5rem" }}>
        <p className="section-kicker">Live Detection</p>
        <h2 className="section-title gradient-text">Real Model. Real Microphone.</h2>
        <p>
          The browser streams a sliding 5-second window — the exact clip length
          the model was trained on — to the local YAMNet pipeline once per second.
        </p>
      </div>

      <div className="live-panel glass glow-edge">
        {/* ── controls ─────────────────────────────────────────────── */}
        <div className="live-controls">
          <button
            type="button"
            className={`live-toggle ${phase === "live" ? "is-live" : ""}`}
            disabled={api !== "ok" || phase === "starting" || phase === "loading-model"}
            onClick={phase === "live" ? stopAll : begin}
            data-hover
          >
            <span className="dot" />
            {phase === "live" ? "Stop" : "Start Detection"}
          </button>

          <div className="model-switch" role="group" aria-label="Classification head">
            {["dense", "lstm"].map((m) => (
              <button
                key={m}
                type="button"
                className={model === m ? "is-active" : ""}
                disabled={phase === "loading-model" || phase === "starting"}
                onClick={() => switchModel(m)}
                data-hover
              >
                {m === "dense" ? "Dense Head" : "LSTM Head"}
              </button>
            ))}
          </div>

          <div className="live-status-text">
            {api === "checking" && <span><span className="spin" />Checking API…</span>}
            {api === "offline" && <span className="bad">API offline</span>}
            {api === "ok" && phase === "idle" && <span className="ok">API connected · model ready to load</span>}
            {phase === "starting" && <span><span className="spin" />Requesting microphone…</span>}
            {phase === "loading-model" && (
              <span><span className="spin" />Loading {model === "dense" ? "Dense" : "LSTM"} head…</span>
            )}
            {phase === "live" && (
              <span className="ok">
                Live · {model === "dense" ? "Dense" : "LSTM"} head
                {latest ? ` · ${latest.ms} ms inference` : ""}
              </span>
            )}
          </div>
        </div>

        {/* ── states ──────────────────────────────────────────────── */}
        {api === "offline" && (
          <div className="live-notice">
            Start the inference server first, then come back:
            <br />
            <br />
            <code>uvicorn server.api:app --port 8000</code>
          </div>
        )}

        {errorMsg && <div className="live-notice">{errorMsg}</div>}

        {api === "ok" && phase === "idle" && !errorMsg && (
          <div className="live-notice">
            Press <strong>Start Detection</strong> — your mic audio is processed
            locally and never leaves this machine.
          </div>
        )}

        {(phase === "live" || phase === "loading-model") && (
          <>
            <div className="live-body">
              <div>
                <div className={`verdict ${threat ? "is-threat" : ""}`}>
                  <div className="verdict-label">Detection Status</div>
                  <div className="verdict-value">
                    {!latest && "Listening…"}
                    {latest?.silent && "Silence — model idle"}
                    {latest && !latest.silent && (threat
                      ? `Emergency: ${labelOf(latest.cls)} · ${(latest.conf * 100).toFixed(0)}%`
                      : `${labelOf(latest.cls)} · ${(latest.conf * 100).toFixed(0)}%`)}
                  </div>
                  <div className="verdict-meta">
                    VAD-gated · normalized + noise-gated to training loudness
                  </div>
                </div>
                <Equalizer analyserRef={mic.analyserRef} threat={threat} />
              </div>

              <div className="prob-list">
                {DETECTION_CLASSES.map((c) => {
                  const p = latest?.probs?.[c.id] ?? 0;
                  const isTop = latest && !latest.silent && latest.cls === c.id;
                  return (
                    <div
                      key={c.id}
                      className={`prob-row ${isTop ? "is-top" : ""} ${
                        isTop && c.emergency && threat ? "is-danger" : ""
                      }`}
                    >
                      <span className="name">{c.label}</span>
                      <span className="track">
                        <span className="fill" style={{ width: `${p * 100}%` }} />
                      </span>
                      <span className="pct">{(p * 100).toFixed(0)}%</span>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="history">
              <div className="history-label">Last 10 seconds</div>
              <div className="history-strip">
                {Array.from({ length: HISTORY_LEN }).map((_, i) => {
                  const h = history[history.length - HISTORY_LEN + i];
                  if (!h) return <div key={i} className="tick-card is-empty" />;
                  return (
                    <div key={i} className={`tick-card ${h.threat ? "is-danger" : ""}`}>
                      <div className="cls">{h.silent ? "—" : shortOf(h.cls)}</div>
                      <div className="conf">{h.silent ? "quiet" : `${(h.conf * 100).toFixed(0)}%`}</div>
                      <div className="when">{h.t}</div>
                    </div>
                  );
                })}
              </div>
            </div>
          </>
        )}
      </div>
    </section>
  );
}

function labelOf(id) {
  return DETECTION_CLASSES.find((c) => c.id === id)?.label ?? id;
}

function shortOf(id) {
  return DETECTION_CLASSES.find((c) => c.id === id)?.short ?? id;
}

/** Real-time frequency bars driven by the mic's AnalyserNode. */
function Equalizer({ analyserRef, threat }) {
  const barsRef = useRef([]);

  useEffect(() => {
    let raf;
    const data = new Uint8Array(64);
    const loop = () => {
      raf = requestAnimationFrame(loop);
      const analyser = analyserRef.current;
      if (!analyser) return;
      analyser.getByteFrequencyData(data);
      barsRef.current.forEach((bar, i) => {
        if (!bar) return;
        const v = data[Math.floor((i * data.length) / EQ_BARS)] / 255;
        bar.style.transform = `scaleY(${Math.max(0.05, v)})`;
      });
    };
    loop();
    return () => cancelAnimationFrame(raf);
  }, [analyserRef]);

  return (
    <div className={`live-eq ${threat ? "is-threat" : ""}`} aria-hidden="true">
      {Array.from({ length: EQ_BARS }).map((_, i) => (
        <div key={i} ref={(el) => (barsRef.current[i] = el)} className="bar" />
      ))}
    </div>
  );
}
