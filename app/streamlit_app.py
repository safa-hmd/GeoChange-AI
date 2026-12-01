import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.components.sidebar import render_sidebar
from app.views import about, dashboard

st.set_page_config(
    page_title="GeoChange AI",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

css = (Path(__file__).parent / "styles" / "theme.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

page, settings = render_sidebar()

if page == "Dashboard":
    dashboard.render(settings)
else:
    about.render()
