import { API_BASE } from "../data/stats.js";

/** True if the local inference server answers. */
export async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(2500) });
    return res.ok ? await res.json() : null;
  } catch {
    return null;
  }
}

/** Warm a head so the first real prediction isn't slow (~10 s TF tracing). */
export async function warmModel(model) {
  const res = await fetch(`${API_BASE}/health?warm=${model}`);
  if (!res.ok) throw new Error(`warm-up failed: ${res.status}`);
  return res.json();
}

/** Classify one 5 s Float32Array window. */
export async function predict(window5s, model) {
  const res = await fetch(`${API_BASE}/predict?model=${model}`, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: window5s.buffer,
  });
  if (!res.ok) throw new Error(`predict failed: ${res.status}`);
  return res.json();
}
