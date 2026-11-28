"""ZeroTrust-IDS security console.   streamlit run app.py"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="ZeroTrust-IDS · Security Console", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")

from dashboard.pages import PAGES  # noqa: E402

st.logo(str(Path(__file__).parent / "dashboard" / "logo.svg"), size="large")
st.sidebar.markdown(
    "<div style='font-family:JetBrains Mono,monospace; font-size:11.5px; line-height:1.7; opacity:.8; margin-top:8px'>"
    "POLICY&nbsp;&nbsp;hybrid v1<br>DATA&nbsp;&nbsp;&nbsp;&nbsp;nsl-kdd<br>MODE&nbsp;&nbsp;&nbsp;&nbsp;never trust, always verify</div>",
    unsafe_allow_html=True)
st.navigation(list(PAGES.values()), position="sidebar").run()
