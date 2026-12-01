
import streamlit as st
import numpy as np
import cv2
from PIL import Image

from src.predict import load_model, predict_change


# --------------------------------
# Page configuration
# --------------------------------

st.set_page_config(
    page_title="GeoChange AI",
    page_icon="🛰️",
    layout="wide"
)


# --------------------------------
# Load AI model only once
# --------------------------------

@st.cache_resource
def get_model():
    return load_model()


# --------------------------------
# Main interface
# --------------------------------

st.title("🛰️ GeoChange AI")

st.subheader("Satellite Image Change Detection")

st.write(
    "An AI-powered platform for detecting changes "
    "between two satellite images using Deep Learning."
)

st.divider()


# --------------------------------
# Sidebar navigation
# --------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Home", "Change Detection", "About"]
)


# --------------------------------
# Home page
# --------------------------------

if page == "Home":

    st.header("Welcome to GeoChange AI")

    st.write(
        "Detect changes between satellite images "
        "using our Siamese U-Net deep learning model."
    )

    st.info(
        "Upload two satellite images to discover "
        "the changes between them."
    )


# --------------------------------
# Change Detection page
# --------------------------------

elif page == "Change Detection":

    st.header("🔍 Change Detection")

    col1, col2 = st.columns(2)

    with col1:
        image_A_file = st.file_uploader(
            "Upload Image A (Before)",
            type=["png", "jpg", "jpeg"],
            key="image_A"
        )

    with col2:
        image_B_file = st.file_uploader(
            "Upload Image B (After)",
            type=["png", "jpg", "jpeg"],
            key="image_B"
        )

    if image_A_file and image_B_file:

        image_A = Image.open(image_A_file).convert("RGB")
        image_B = Image.open(image_B_file).convert("RGB")

        st.divider()
        st.subheader("Input Images")

        col1, col2 = st.columns(2)

        with col1:
            st.image(image_A, caption="Image A - Before")

        with col2:
            st.image(image_B, caption="Image B - After")

        if st.button("🚀 Detect Changes", type="primary"):

            try:
                with st.spinner("AI model is analyzing the images..."):

                    model, device = get_model()

                    mask = predict_change(
                        model,
                        device,
                        image_A,
                        image_B,
                        threshold=0.7
                    )

                    # Resize Image A for visualization
                    original = np.array(
                        image_A.resize((256, 256))
                    )

                    # Convert mask to binary image
                    binary_mask = mask.astype(bool)

                    # Create red overlay
                    overlay = original.copy()

                    red = np.array([255, 0, 0])

                    overlay[binary_mask] = (
                        0.5 * original[binary_mask]
                        + 0.5 * red
                    ).astype(np.uint8)

                    changed_percentage = mask.mean() * 100

                st.success("Change detection completed successfully!")

                st.divider()
                st.subheader("AI Prediction Results")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.image(
                        original,
                        caption="Original Image",
                        use_container_width=True
                    )

                with col2:
                    st.image(
                        mask,
                        caption="Predicted Change Mask",
                        clamp=True,
                        use_container_width=True
                    )

                with col3:
                    st.image(
                        overlay,
                        caption="Change Detection Overlay",
                        use_container_width=True
                    )

                st.divider()
                st.subheader("Detection Statistics")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Changed Pixels",
                        f"{int(mask.sum()):,}"
                    )

                with col2:
                    st.metric(
                        "Detected Changes",
                        f"{changed_percentage:.2f}%"
                    )

                st.caption(
                    f"Model: Siamese U-Net | "
                    f"Device: {device} | Threshold: 0.7"
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")

    else:
        st.info("Please upload both satellite images.")


# --------------------------------
# About page
# --------------------------------

elif page == "About":

    st.header("About GeoChange AI")

    st.write(
        "GeoChange AI is a satellite image change detection "
        "project based on Deep Learning."
    )

    st.markdown("""
    **Technologies:**
    - Python
    - PyTorch
    - Siamese U-Net
    - OpenCV
    - Streamlit
    - LEVIR-CD Dataset
    """)

    st.write("Developed by Safa Hamdi.")
