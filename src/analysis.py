"""Area statistics used by the dashboard (no deep-learning dependency)."""

import cv2
import numpy as np

CLASSES = ["Vegetation", "Water / Shadow", "Built-up / Bare"]

CLASS_COLORS = {
    "Vegetation": "#4CAF50",
    "Water / Shadow": "#3B82F6",
    "Built-up / Bare": "#C9A66B",
}


def classify(image_rgb: np.ndarray) -> np.ndarray:
    """Indicative land-cover map (0=Vegetation, 1=Water/Shadow, 2=Built-up/Bare).

    Uses a simple Excess-Green index and brightness on RGB pixels.
    It is NOT a trained classifier: treat the result as an estimate.
    """
    rgb = image_rgb.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    exg = 2 * g - r - b
    brightness = rgb.mean(axis=-1)

    labels = np.full(r.shape, 2, dtype=np.uint8)
    labels[exg > 0.05] = 0
    dark = (brightness < 0.18) & (exg <= 0.05)
    bluish = (b > g) & (b > r + 0.05) & (brightness < 0.5)
    labels[dark | bluish] = 1
    return labels


def pixel_area_km2(gsd_m: float) -> float:
    return (gsd_m ** 2) / 1e6


def class_areas(labels: np.ndarray, gsd_m: float) -> dict:
    """Area in km² for each land-cover class."""
    px = pixel_area_km2(gsd_m)
    return {
        name: float((labels == index).sum() * px)
        for index, name in enumerate(CLASSES)
    }


def change_summary(mask: np.ndarray, gsd_m: float, min_pixels: int = 20) -> dict:
    """Changed area, percentage and number of distinct change regions."""
    binary = mask.astype(np.uint8)
    px = pixel_area_km2(gsd_m)

    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    sizes = [int(s) for s in stats[1:, cv2.CC_STAT_AREA] if s >= min_pixels]

    return {
        "area_km2": float(binary.sum() * px),
        "percent": float(binary.mean() * 100),
        "regions": len(sizes),
        "largest_km2": float(max(sizes) * px) if sizes else 0.0,
    }
