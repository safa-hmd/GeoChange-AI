import streamlit as st

PAGES = {"Dashboard": "▦  Dashboard", "About": "ⓘ  About"}


def render_sidebar():
    with st.sidebar:
        st.markdown(
            '<div class="gc-brand"><span class="gc-logo">🛰️</span>'
            '<div><div class="gc-brand-name">GeoChange AI</div>'
            '<div class="gc-brand-sub">Change Monitoring Platform</div></div></div>',
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            list(PAGES),
            format_func=PAGES.get,
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown('<div class="gc-section-label">Model settings</div>', unsafe_allow_html=True)

        threshold = st.slider("Detection threshold", 0.10, 0.95, 0.70, 0.05)
        gsd = st.number_input(
            "Ground resolution (m / pixel)",
            min_value=0.1,
            max_value=100.0,
            value=2.0,
            step=0.5,
            help="Size of one model pixel on the ground. LEVIR-CD tiles are "
                 "0.5 m/px at 1024 px, i.e. 2 m/px once resized to 256 px.",
        )

        st.divider()
        st.caption("Deep Learning | Remote Sensing | GIS")

    return page, {"threshold": threshold, "gsd": gsd}
