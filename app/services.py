"""Model loading and cached inference."""

import io
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from src.predict import load_model, predict_change

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "results" / "best_model.pth"
IMAGE_SIZE = 256


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model weights not found: {MODEL_PATH}. "
            "Place best_model.pth in the results/ folder."
        )
    return load_model(str(MODEL_PATH))


@st.cache_data(show_spinner="Analysing images...")
def run_detection(bytes_before: bytes, bytes_after: bytes, threshold: float):
    model, device = get_model()

    before = Image.open(io.BytesIO(bytes_before)).convert("RGB")
    after = Image.open(io.BytesIO(bytes_after)).convert("RGB")

    mask = predict_change(model, device, before, after, threshold=threshold)

    size = (IMAGE_SIZE, IMAGE_SIZE)
    return {
        "before": np.array(before.resize(size)),
        "after": np.array(after.resize(size)),
        "mask": mask.astype(bool),
        "device": str(device),
    }
