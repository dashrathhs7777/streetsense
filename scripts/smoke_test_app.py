"""Smoke test: execute every app page's render() (both heads) via AppTest.

Run from the repo root:
    python scripts/smoke_test_app.py
"""

import logging

from streamlit.testing.v1 import AppTest

logging.getLogger("streamlit").setLevel(logging.ERROR)

# realtime is excluded: streamlit-webrtc requires a real browser session,
# which AppTest's mocked runtime cannot provide.
MODULES = [
    "overview", "predict", "pipeline", "embedding_space",
    "results", "experiments", "yamnet_vs_head", "overfitting",
]

TEMPLATE = """
import sys
from pathlib import Path

sys.path.insert(0, r"C:\\dev\\Projects\\multple lang projects\\audio aura")

import streamlit as st

st.session_state.setdefault("use_lstm", {use_lstm})

from app_pages import {mod}

{mod}.render()
"""

failures = 0
for mod in MODULES:
    for use_lstm in (False, True):
        at = AppTest.from_string(
            TEMPLATE.format(mod=mod, use_lstm=use_lstm), default_timeout=180
        )
        label = f"{mod} (lstm={use_lstm})"
        try:
            at.run()
            if at.exception:
                failures += 1
                print(f"FAIL {label}: {at.exception[0].value}")
            else:
                errs = [e.value for e in at.error]
                note = f"  [page st.error: {errs[0][:80]}]" if errs else ""
                print(f"OK   {label}{note}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {label}: {exc}")

print("RESULT:", "FAILURES" if failures else "ALL PAGES OK")
