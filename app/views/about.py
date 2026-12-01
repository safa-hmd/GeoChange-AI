import streamlit as st


def render():
    st.markdown('<div class="gc-section-label">About</div>', unsafe_allow_html=True)
    st.header("GeoChange AI")
    st.write(
        "GeoChange AI detects changes between two satellite images "
        "using a Siamese U-Net trained on the LEVIR-CD dataset."
    )

    st.subheader("Technologies")
    st.markdown("- Python, PyTorch (Siamese U-Net)\n- OpenCV, NumPy\n- Plotly, Streamlit")

    st.subheader("Project information")
    st.write("**Task:** Satellite image change detection")
    st.write("**Training dataset:** LEVIR-CD (not included in this repository)")
    st.write("**Developer:** Safa Hamdi")
