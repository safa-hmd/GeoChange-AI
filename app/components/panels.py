"""HTML building blocks for the stat panels and the change legend."""

from html import escape

from src.analysis import CLASSES, CLASS_COLORS


def stat_panel(title, date_label, areas):
    rows = "".join(
        f'<div class="gc-row"><span style="color:{CLASS_COLORS[c]}">{c}</span>'
        f'<span>{areas[c]:.3f} km²</span></div>'
        for c in CLASSES
    )
    total = sum(areas.values())
    return (
        f'<div class="gc-card"><div class="gc-card-label">{escape(title)}</div>'
        f'<div class="gc-card-value">{escape(date_label)}</div>{rows}'
        f'<div class="gc-row gc-row-total"><span>Total area</span>'
        f'<span>{total:.3f} km²</span></div></div>'
    )


def _trend(delta):
    if delta > 0:
        return "▲", "gc-up"
    if delta < 0:
        return "▼", "gc-down"
    return "–", "gc-flat"


def _legend_row(title, subtitle, color, value_text):
    return (
        f'<div class="gc-legend-row"><div><div class="gc-muted">{title}</div>'
        f'<div>{subtitle}</div></div>'
        f'<div class="gc-legend-bar"><span class="gc-pill" style="background:{color}"></span>'
        f'<span>{value_text}</span></div></div>'
    )


def change_legend(cur_areas, cmp_areas, summary):
    total = sum(cur_areas.values()) or 1.0
    rows = []

    for c in CLASSES:
        delta = cur_areas[c] - cmp_areas[c]
        arrow, css = _trend(delta)
        pct = abs(delta) / total * 100
        rows.append(_legend_row(
            f"{c} change in",
            f'{c} area: <span class="{css}">{pct:.2f}% {arrow}</span>',
            CLASS_COLORS[c],
            f"{delta:+.3f} km² in {c} area",
        ))

    rows.append(_legend_row(
        "AI-detected change",
        f'<span class="gc-accent">{summary["percent"]:.2f}%</span> of the scene',
        "#F97316",
        f'{summary["area_km2"]:.3f} km² in {summary["regions"]} regions',
    ))
    return "".join(rows)


def compare_header(cur_label, cmp_label):
    return (
        f'<div class="gc-compare"><span>Compare change between</span>'
        f'<span><b class="gc-accent">{escape(cur_label)}</b> & {escape(cmp_label)}</span></div>'
    )


def empty_state():
    steps = [
        ("01", "Upload images", "Add the current (After) and compare (Before) satellite images."),
        ("02", "AI analysis", "The Siamese U-Net compares both images pixel by pixel."),
        ("03", "Read results", "Explore the change map, area statistics and trends."),
    ]
    items = "".join(
        f'<div class="gc-step"><div class="gc-step-n">{n}</div>'
        f'<div><b>{t}</b><div class="gc-muted">{d}</div></div></div>'
        for n, t, d in steps
    )
    return (
        '<div class="gc-card gc-empty"><div class="gc-card-value">Waiting for imagery</div>'
        f'{items}</div>'
    )
