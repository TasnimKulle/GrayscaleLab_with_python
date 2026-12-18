# PerceptualGrayscaleLab

A Python computer-vision application for RGB-to-grayscale conversion, algorithm comparison and image-statistics evaluation.

## Features

- Upload an RGB image.
- Compare Average, Lightness, Luminosity, OpenCV and SVD-based weighted conversion.
- Adjust the SVD channel, channel weight and divisor `k`.
- View grayscale outputs and intensity histograms.
- Calculate mean intensity, contrast standard deviation, entropy, edge density and SSIM against a luminosity reference.
- Download grayscale PNG files and a CSV evaluation report.

## Research method

The SVD-based method follows the paper's pixel-vector approach:

\[
G(i,j)=\frac{\|\Sigma\|_F}{k}
\]

where the RGB vector can be weighted before decomposition. For one 1×3 vector, the Frobenius norm of its singular-value matrix equals the Euclidean norm of the weighted RGB vector. The program computes this equivalent norm directly.

## Requirements

- Python 3.10 or newer (tested design target: Python 3.12)
- macOS, Windows or Linux

## Installation (macOS / Linux)

```bash
cd PerceptualGrayscaleLab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```bash
streamlit run main.py
```

The app opens in your browser. Upload an image, select conversion methods and compare results.

## Project structure

```text
PerceptualGrayscaleLab/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── grayscale.py
│   └── metrics.py
├── tests/
│   └── test_grayscale.py
└── data/
    ├── input/
    └── output/
```

## Evaluation interpretation

The reported measurements are descriptive, not a universal quality ranking:
- Contrast standard deviation measures intensity spread.
- Entropy measures grayscale intensity distribution.
- Edge density measures the proportion of Canny edge pixels.
- SSIM compares the output with the luminosity grayscale reference.

A higher value is not automatically better for contrast, entropy or edge density. NIQE and PIQE are not included in this version because they require additional model/tooling; they can be integrated as a separate evaluation stage.

## Research reference

Khudhair, Z. N., et al. (2023). *Color to Grayscale Image Conversion Based on Singular Value Decomposition*. IEEE Access, 11. DOI: 10.1109/ACCESS.2023.3279734.
# GrayscaleLab_with_python
# GrayscaleLab_with_python
