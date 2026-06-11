"""Reusable Streamlit components: banners, prediction displays, guards."""

from __future__ import annotations

import tempfile

import streamlit as st
import streamlit.components.v1 as components

from src import config
from src.ui import theme


def particle_banner(height: int = 150) -> None:
    """Animated Three.js sound-wave particle banner."""
    components.html(
        """
<!DOCTYPE html><html><head>
<style>body{margin:0;background:#0d0d1f;overflow:hidden}canvas{display:block}</style>
</head><body>
<canvas id="c"></canvas>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const W=window.innerWidth,H="""
        + str(height)
        + """;
const renderer=new THREE.WebGLRenderer({canvas:document.getElementById('c'),antialias:true});
renderer.setSize(W,H); renderer.setClearColor(0x0d0d1f,1);
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(60,W/H,0.1,1000);
camera.position.set(0,0,18);
const N=500,geo=new THREE.BufferGeometry();
const pos=new Float32Array(N*3),col=new Float32Array(N*3);
const phases=[],speeds=[];
const palette=[[0.94,0.27,0.27],[0.98,0.60,0.09],[0.66,0.33,0.97],[0.23,0.51,0.98],[0.13,0.77,0.37]];
for(let i=0;i<N;i++){
  pos[i*3]=(Math.random()-0.5)*32; pos[i*3+1]=0; pos[i*3+2]=(Math.random()-0.5)*4;
  phases.push(Math.random()*Math.PI*2); speeds.push(0.4+Math.random()*0.9);
  const c=palette[Math.floor(Math.random()*palette.length)];
  col[i*3]=c[0];col[i*3+1]=c[1];col[i*3+2]=c[2];
}
geo.setAttribute('position',new THREE.BufferAttribute(pos,3));
geo.setAttribute('color',new THREE.BufferAttribute(col,3));
const pts=new THREE.Points(geo,new THREE.PointsMaterial({size:0.2,vertexColors:true,transparent:true,opacity:0.9}));
scene.add(pts);
let t=0;
(function animate(){requestAnimationFrame(animate);t+=0.013;
  const pa=geo.attributes.position.array;
  for(let i=0;i<N;i++){const f=1.1+Math.sin(phases[i])*0.4;
    pa[i*3+1]=Math.sin(t*speeds[i]+phases[i])*f+Math.sin(t*speeds[i]*.5+phases[i]*2)*.35;}
  geo.attributes.position.needsUpdate=true;renderer.render(scene,camera);})();
</script></body></html>""",
        height=height,
    )


def use_lstm() -> bool:
    """Read the globally selected classification head (set in the sidebar)."""
    return bool(st.session_state.get("use_lstm", False))


def require_model(lstm: bool) -> None:
    """Stop the page with instructions if the selected model isn't trained yet."""
    if lstm and not config.LSTM_MODEL_PATH.exists():
        st.error(
            "LSTM model not found at `models/emergency_detector_lstm.h5`. "
            "Run `python scripts/run_lstm_pipeline.py` first."
        )
        st.stop()
    if not lstm and not config.KERAS_MODEL_PATH.exists():
        st.error(
            "Dense Head model not found at `models/emergency_detector.h5`. "
            "Run `python scripts/run_pipeline.py` first."
        )
        st.stop()


def save_upload_to_tmp(uploaded) -> str:
    """Persist an uploaded WAV to a temp file and return its path."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(uploaded.read())
        return tmp.name


def prediction_banner(pred_class: str, confidence: float | None = None) -> None:
    """Big red/green verdict banner for a classified clip."""
    conf = f"  ·  {confidence * 100:.1f}% confidence" if confidence is not None else ""
    if pred_class == "ambient":
        st.success(f"## {theme.CLASS_EMOJI['ambient']} Safe — Ambient Sound{conf}")
    else:
        st.error(
            f"## {theme.CLASS_EMOJI[pred_class]} EMERGENCY: "
            f"{pred_class.replace('_', ' ').upper()}{conf}"
        )


def probability_rows(probs, highlight: str | None = None) -> None:
    """One emoji + progress bar + percentage row per class, sorted by probability."""
    pairs = sorted(zip(config.CLASS_NAMES, probs), key=lambda kv: kv[1], reverse=True)
    for cls, prob in pairs:
        label = f"{theme.CLASS_EMOJI[cls]} **{theme.class_title(cls)}**"
        if cls == highlight:
            label += " ← predicted"
        c1, c2, c3 = st.columns([2.5, 5, 1])
        c1.markdown(label)
        c2.progress(float(prob))
        c3.markdown(f"**{prob * 100:.1f}%**")
