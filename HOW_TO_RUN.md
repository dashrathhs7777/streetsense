# How to run Audio Aura (StreetSense)

There are **two separate apps** in this project. Pick one.

| App | What it is | How to start |
|---|---|---|
| **Website** (`web/`) | The designed React site with live mic detection. Needs the model API running too. | Double-click **`run-web.bat`** |
| **Dashboard** (`app.py`) | The Streamlit analysis dashboard, also has a live mic page. Single app, no API. | Double-click **`run-dashboard.bat`** |

> **Why does it stop when I close the terminal?**
> Each server runs *inside* its window. Closing the window stops the server —
> that's normal. Just leave the window(s) open and minimized while you use the
> app. The `.bat` files keep them open for you.

---

## Option A — the website (fancy site, two servers)

**Easiest:** double-click `run-web.bat`. Two windows open, then go to
**http://localhost:5173** in your browser.

**Or type it yourself — needs TWO terminals:**

Terminal 1 (the model API):
```
cd "C:\dev\Projects\multple lang projects\audio aura"
uvicorn server.api:app --port 8000
```

Terminal 2 (the website):
```
cd "C:\dev\Projects\multple lang projects\audio aura\web"
npm run dev
```
Then open the URL it prints (usually http://localhost:5173).

If the live-detection section says **"API offline"**, Terminal 1 isn't running.

---

## Option B — the Streamlit dashboard (single app)

**Easiest:** double-click `run-dashboard.bat`. It opens at
**http://localhost:8501**.

**Or type it yourself — ONE terminal:**
```
cd "C:\dev\Projects\multple lang projects\audio aura"
streamlit run app.py
```

---

## To stop any app
Close its window, or click inside it and press **Ctrl + C**.

---

## First-time-only setup (you have already done this on this machine)

Only needed on a fresh computer:
```
pip install -r requirements.txt          # Python dependencies
cd web && npm install && cd ..            # website dependencies
python scripts/download_data.py           # ESC-50 dataset (~600 MB, only for training/3D page)
```

---

## Notes
- **First detection is slow (~10 seconds).** The model warms up once per
  session — a "Loading model" spinner shows while it happens. Every detection
  after that is fast.
- For a **siren demo**, play the siren steadily for several seconds (a brief
  blip won't fill the 5-second window). Siren is the most reliable sound;
  glass breaking is the hardest.
- To retrain the models, see `scripts/run_pipeline.py` and
  `scripts/run_lstm_pipeline.py` (documented in `docs/TECHNICAL_REPORT.md`).
