from __future__ import annotations
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.grayscale import (
    METHODS, svd_weighted_gray
)
from src.metrics import evaluate_gray

st.set_page_config(
    page_title="Perceptual Grayscale Lab",
    page_icon="🖼️",
    layout="wide"
)

st.title("Perceptual Grayscale Lab")
st.caption("RGB-to-grayscale conversion and comparative image-quality analysis")

with st.sidebar:
    st.header("Conversion settings")
    selected = st.multiselect(
        "Methods to compare",
        ["Average", "Lightness", "Luminosity", "OpenCV", "SVD-based (research)"],
        default=["Luminosity", "OpenCV", "SVD-based (research)"]
    )
    st.divider()
    st.subheader("SVD based conversion parameters")
    channel = st.selectbox("Weighted RGB channel", ["Red", "Green", "Blue"], index=1)
    weight = st.slider("Channel weight", min_value=1.0, max_value=8.0, value=3.0, step=0.5)
    divisor = st.slider("Divisor (k)", min_value=1.0, max_value=8.0, value=2.0, step=0.5)
    st.caption("Adjust the RGB channel, channel weight, and divisor "
               "to explore their effects on the grayscale output. ")

uploaded = st.file_uploader(
    "Upload an RGB image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"]
)


if uploaded is None:
    st.info("Upload an image to compare grayscale conversion methods.")
    st.markdown("""
**Project Workflow**
1. Upload an original RGB image.
2. Select grayscale conversion methods.
3. Configure the SVD-based conversion parameters.
4. Generate and compare grayscale images.
5. Evaluate image statistics and structural similarity.
6. Download grayscale results and evaluation reports.
""")
    st.stop()

try:
    original = Image.open(uploaded).convert("RGB")
    rgb = np.asarray(original)
except Exception as exc:
    st.error(f"Could not read this image: {exc}")
    st.stop()

st.subheader("Input image")
left, right = st.columns([1, 2])
with left:
    st.image(original, caption=f"Original RGB image · {rgb.shape[1]} × {rgb.shape[0]}", use_container_width=True)
with right:
    st.write("**Image information**")
    st.write(f"- Width: {rgb.shape[1]} pixels")
    st.write(f"- Height: {rgb.shape[0]} pixels")
    st.write("- Channels: Red, Green, Blue (RGB)")
    st.write("- Input format: converted to RGB internally")

if not selected:
    st.warning("Select at least one conversion method in the sidebar.")
    st.stop()

results = {}
for method in selected:
    if method == "SVD-based (research)":
        results[method] = svd_weighted_gray(rgb, channel=channel, weight=weight, divisor=divisor)
    else:
        results[method] = METHODS[method](rgb)

# Use standard luminosity output as a consistent structural reference.
reference = METHODS["Luminosity"](rgb)
st.divider()
st.subheader("Grayscale comparison")
cols = st.columns(min(3, len(results)))
for idx, (name, gray) in enumerate(results.items()):
    with cols[idx % len(cols)]:
        st.image(gray, caption=name, use_container_width=True, clamp=True)

st.divider()
st.subheader("Image Quality Evaluation")
st.caption(
     "This section compares the grayscale outputs using "
    "Mean Intensity, Standard Deviation, Entropy, "
    "Edge Density, and Structural Similarity (SSIM)."
)
rows = []
for name, gray in results.items():
    row = {"Method": name}
    row.update(evaluate_gray(gray, reference=reference))
    rows.append(row)
metrics_df = pd.DataFrame(rows).set_index("Method")
st.dataframe(metrics_df.style.format("{:.4f}"), use_container_width=True)

st.subheader("Intensity histograms")
hist_cols = st.columns(min(3, len(results)))
for idx, (name, gray) in enumerate(results.items()):
    with hist_cols[idx % len(hist_cols)]:
        hist = np.bincount(gray.ravel(), minlength=256)
        st.caption(name)
        st.line_chart(pd.DataFrame({"Pixel count": hist}, index=range(256)), height=180)

st.divider()
st.subheader("Download results")
download_cols = st.columns(2)
for idx, (name, gray) in enumerate(results.items()):
    buffer = io.BytesIO()
    Image.fromarray(gray).save(buffer, format="PNG")
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    download_cols[idx % 2].download_button(
        f"Download {name} PNG",
        data=buffer.getvalue(),
        file_name=f"{safe_name}_grayscale.png",
        mime="image/png"
    )

csv_bytes = metrics_df.reset_index().to_csv(index=False).encode("utf-8")
st.download_button(
    "Download evaluation report (CSV)",
    data=csv_bytes,
    file_name="grayscale_evaluation_report.csv",
    mime="text/csv",
    type="primary"
)


