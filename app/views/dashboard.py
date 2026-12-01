import streamlit as st

from app.components import charts, panels
from app.components.topbar import render_topbar
from app.services import run_detection
from src.analysis import CLASSES, change_summary, class_areas, classify

IMAGE_TYPES = ["png", "jpg", "jpeg"]
VIEWS = ["Overlay", "Change mask", "After", "Before"]


def render(settings):
    render_topbar(["Urban Monitor", "Change Monitor", "Change Detection"], "Siamese U-Net")

    c1, c2, c3 = st.columns(3)
    aoi = c1.text_input("Area of interest", value="My area")
    c2.selectbox("Service", ["Change Detection"])
    c3.selectbox("Source", ["Uploaded imagery"])

    left, right = st.columns([5, 7], gap="large")

    # ---------- Inputs (left) ----------
    with left:
        col_cur, col_cmp = st.columns(2)
        with col_cur:
            cur_label = st.text_input("Current date", "2022")
            file_after = st.file_uploader("Current image (After)", type=IMAGE_TYPES, key="img_after")
        with col_cmp:
            cmp_label = st.text_input("Compare date", "2021")
            file_before = st.file_uploader("Compare image (Before)", type=IMAGE_TYPES, key="img_before")

    if cur_label == cmp_label:
        cmp_label = f"{cmp_label} (before)"

    if not (file_after and file_before):
        with right:
            st.markdown(panels.empty_state(), unsafe_allow_html=True)
        return

    try:
        data = run_detection(file_before.getvalue(), file_after.getvalue(), settings["threshold"])
    except FileNotFoundError as error:
        st.error(str(error))
        return
    except Exception as error:
        st.error(f"Prediction failed: {error}")
        return

    gsd = settings["gsd"]
    cur_areas = class_areas(classify(data["after"]), gsd)
    cmp_areas = class_areas(classify(data["before"]), gsd)
    summary = change_summary(data["mask"], gsd)

    # ---------- Stat panels + chart (left) ----------
    with col_cur:
        st.markdown(panels.stat_panel("Current date", cur_label, cur_areas), unsafe_allow_html=True)
    with col_cmp:
        st.markdown(panels.stat_panel("Compare date", cmp_label, cmp_areas), unsafe_allow_html=True)

    with left:
        with st.container(border=True):
            st.markdown('<div class="gc-section-label">Data analysis — land cover area (km²)</div>',
                        unsafe_allow_html=True)
            selected = st.multiselect("Classes", CLASSES, default=CLASSES, label_visibility="collapsed")
            st.plotly_chart(
                charts.stacked_bar(cmp_label, cur_label, cmp_areas, cur_areas, selected),
                width="stretch",
                config={"displayModeBar": False},
            )
        st.caption("Land-cover classes are indicative (colour-index based, not a trained classifier). "
                   "Change detection comes from the Siamese U-Net.")

    # ---------- Map + legend (right) ----------
    with right:
        view = st.radio("View", VIEWS, horizontal=True, label_visibility="collapsed")
        with st.container(border=True):
            st.markdown(f'<div class="gc-section-label">{aoi} — {view}</div>', unsafe_allow_html=True)
            st.plotly_chart(
                charts.map_figure(charts.build_view(view, data)),
                width="stretch",
                config={"scrollZoom": True, "displaylogo": False},
            )

        st.markdown(panels.compare_header(cur_label, cmp_label), unsafe_allow_html=True)
        st.markdown(
            f'<div class="gc-card">{panels.change_legend(cur_areas, cmp_areas, summary)}</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Device: {data['device']} | Threshold: {settings['threshold']:.2f} | "
                   f"Resolution: {gsd:g} m/px")
