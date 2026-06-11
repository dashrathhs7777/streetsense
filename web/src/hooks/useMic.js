import { useCallback, useRef, useState } from "react";

const TARGET_SR = 16000;
const WINDOW_S = 5; // the heads were trained on exactly 5-second clips

/**
 * Microphone capture into a rolling 5-second ring buffer.
 *
 * - start(): asks for mic permission, begins buffering
 * - getWindow(): last 5 s resampled to 16 kHz Float32Array(80000)
 * - analyser: an AnalyserNode for visualizers
 */
export function useMic() {
  const [active, setActive] = useState(false);
  const [error, setError] = useState(null);

  const ctxRef = useRef(null);
  const streamRef = useRef(null);
  const nodesRef = useRef([]);
  const analyserRef = useRef(null);
  const ringRef = useRef(null);
  const writeRef = useRef(0);
  const srRef = useRef(48000);

  const start = useCallback(async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new AudioContext();
      const source = ctx.createMediaStreamSource(stream);

      const analyser = ctx.createAnalyser();
      analyser.fftSize = 128;
      source.connect(analyser);

      // ring buffer at the device sample rate
      srRef.current = ctx.sampleRate;
      ringRef.current = new Float32Array(ctx.sampleRate * WINDOW_S);
      writeRef.current = 0;

      const proc = ctx.createScriptProcessor(4096, 1, 1);
      proc.onaudioprocess = (e) => {
        const input = e.inputBuffer.getChannelData(0);
        const ring = ringRef.current;
        let w = writeRef.current;
        for (let i = 0; i < input.length; i++) {
          ring[w] = input[i];
          w = (w + 1) % ring.length;
        }
        writeRef.current = w;
      };
      // ScriptProcessor only fires when routed to the destination;
      // mute it so the mic doesn't feed back through the speakers.
      const mute = ctx.createGain();
      mute.gain.value = 0;
      source.connect(proc);
      proc.connect(mute);
      mute.connect(ctx.destination);

      ctxRef.current = ctx;
      streamRef.current = stream;
      analyserRef.current = analyser;
      nodesRef.current = [source, proc, mute, analyser];
      setActive(true);
      return true;
    } catch (e) {
      setError(e.name === "NotAllowedError" ? "Microphone permission denied" : String(e));
      return false;
    }
  }, []);

  const stop = useCallback(() => {
    nodesRef.current.forEach((n) => n.disconnect());
    nodesRef.current = [];
    streamRef.current?.getTracks().forEach((t) => t.stop());
    ctxRef.current?.close();
    ctxRef.current = null;
    analyserRef.current = null;
    setActive(false);
  }, []);

  /** Last 5 s, oldest→newest, linearly resampled to 16 kHz. */
  const getWindow = useCallback(() => {
    const ring = ringRef.current;
    if (!ring) return null;
    const w = writeRef.current;
    const ordered = new Float32Array(ring.length);
    ordered.set(ring.subarray(w));
    ordered.set(ring.subarray(0, w), ring.length - w);

    const ratio = srRef.current / TARGET_SR;
    const out = new Float32Array(TARGET_SR * WINDOW_S);
    for (let i = 0; i < out.length; i++) {
      const pos = i * ratio;
      const i0 = Math.floor(pos);
      const frac = pos - i0;
      out[i] = ordered[i0] * (1 - frac) + (ordered[i0 + 1] ?? ordered[i0]) * frac;
    }
    return out;
  }, []);

  return { active, error, start, stop, getWindow, analyserRef };
}
