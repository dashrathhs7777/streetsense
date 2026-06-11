"""Deprecated entry point — the results dashboard merged into the main app.

All of its pages (Overview, Model Results, Experiment Comparison, Live
Prediction) now live in the unified app under ``app_pages/``. Prefer:

    streamlit run app.py

This shim keeps ``streamlit run dashboard.py`` working.
"""

from app import main

main()
