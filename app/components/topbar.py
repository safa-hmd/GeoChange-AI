from html import escape

import streamlit as st


def render_topbar(trail, badge):
    crumbs = " <span>›</span> ".join(
        f"<b>{escape(item)}</b>" if i == len(trail) - 1 else escape(item)
        for i, item in enumerate(trail)
    )
    st.markdown(
        f'<div class="gc-topbar"><div class="gc-crumbs">{crumbs}</div>'
        f'<div class="gc-badge">{escape(badge)}</div></div>',
        unsafe_allow_html=True,
    )
