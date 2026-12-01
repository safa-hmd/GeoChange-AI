import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.analysis import CLASS_COLORS


BG = "rgba(0,0,0,0)"
GRID = "#292D40"
CHANGE_RGB = np.array([249, 115, 22])
DARK_RGB = np.array([16, 17, 27])


def stacked_bar(cmp_label, cur_label, cmp_areas, cur_areas, selected):
    fig = go.Figure()
    for name in selected:
        fig.add_bar(
            name=name,
            x=[cmp_label, cur_label],
            y=[cmp_areas[name], cur_areas[name]],
            marker_color=CLASS_COLORS[name],
        )
    fig.update_layout(
        barmode="stack",
        template="plotly_dark",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        height=320,
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", y=-0.18),
        xaxis=dict(type="category"),
        yaxis=dict(title="km²", gridcolor=GRID),
    )
    return fig


def build_view(view, data):
    """Return the RGB array shown on the map for the chosen view."""
    mask = data["mask"]
    if view == "Before":
        return data["before"]
    if view == "After":
        return data["after"]
    if view == "Change mask":
        canvas = np.tile(DARK_RGB, (*mask.shape, 1)).astype(np.uint8)
        canvas[mask] = CHANGE_RGB
        return canvas

    overlay = data["after"].copy()
    overlay[mask] = (0.35 * overlay[mask] + 0.65 * CHANGE_RGB).astype(np.uint8)
    return overlay


def map_figure(image):
    fig = px.imshow(image, aspect="equal")
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        height=500,
        margin=dict(l=0, r=0, t=0, b=0),
        dragmode="pan",
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig
