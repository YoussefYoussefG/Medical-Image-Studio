<div align="center">

# 🩻 Medical Image Studio — Clinical DIP Workbench

**From-Scratch Digital Medical Image Processing Engine · Interactive 6-Tab Streamlit Web Studio · DICOM (`.dcm` / `.IMA`) Support · CustomTkinter Desktop Workstation**

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/Streamlit-Web%20Workbench-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit Workbench" />
  <img src="https://img.shields.io/badge/DICOM-.dcm%20%7C%20.IMA-0EA5E9?style=for-the-badge" alt="DICOM Support" />
  <img src="https://img.shields.io/badge/Tests-10%2F10%20Passed-10B981?style=for-the-badge&logo=pytest&logoColor=white" alt="Tests Passed" />
  <a href="https://share.streamlit.io/deploy?repository=YoussefYoussefG/Medical-Image-Studio&branch=main&mainModule=app.py">
    <img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open in Streamlit" height="28" />
  </a>
</p>

</div>

---

## ✨ Key Capabilities

| Module | What It Implements (From Scratch in NumPy) |
| :--- | :--- |
| **Multi-Format & DICOM I/O** (`Core/image_io.py`) | Native `.dcm`, `.dicom`, Siemens `.IMA`, `.png`, `.jpg`, `.bmp`, and `.tif` loading from disk or in-memory bytes; supports `RescaleSlope`/`RescaleIntercept`, `MONOCHROME1` inversion, multi-frame/RGB DICOMs, and full clinical header extraction. |
| **2D Stride Convolution & Spatial Filters** (`Core/convolution.py`, `Core/filters.py`) | Vectorized `as_strided` 2D convolution (`constant`, `reflect`, `replicate` padding), Average & Gaussian smoothing, non-linear Median filtering, Sobel & Prewitt edge detection (`Gx`, `Gy`, magnitude), 4/8-connected Laplacian, and Unsharp Masking. |
| **Histogram & Adaptive Contrast Lab** (`Core/histogram.py`) | 256-bin discrete histogram & CDF, Global Histogram Equalization, Overlapping Sliding-Window Local Histogram Equalization with optional CLAHE-style contrast clipping, Percentile Contrast Stretching, and Gamma Correction. |
| **2D FFT & Notch Reject Studio** (`Core/frequency.py`) | Centered 2D FFT log-magnitude spectrum, conjugate-symmetric Ideal / Butterworth / Gaussian Notch Reject filters, automatic periodic noise peak detection, and radial Low-Pass / High-Pass frequency filters. |
| **ROI Statistical Inspector & Noise Lab** (`Core/roi_stats.py`, `Core/noise.py`) | Histogram-based from-scratch Mean, Variance, Std Dev, Median, SNR ($\mu/\sigma$), and Shannon Entropy on any rectangular ROI, paired with Gaussian, Uniform, Salt & Pepper, and Periodic Sinusoidal noise generators. |
| **Morphological Engine** (`Core/morphology.py`) | Global thresholding + from-scratch Otsu automatic thresholding ($\max \sigma_B^2(t)$), Square / Cross / Disk structuring elements, Erosion, Dilation, Opening, Closing, Morphological Gradient, White Top-Hat, and Black-Hat. |
| **Sequential Pipeline & Metrics** (`Core/pipeline.py`, `Core/metrics.py`) | Full Undo / Redo / Reset / Step-Jump history stack with live MSE, MAE, PSNR (dB), and Shannon Entropy telemetry, plus PNG & JSON pipeline audit export. |

---

## 🖥️ Interactive 6-Tab Streamlit Workbench (`app.py`)

| Tab | Capabilities |
| :--- | :--- |
| **1. Viewer & DICOM** | Side-by-side Original vs. Current, 3× Amplified Difference Map, 6 clinical colormaps, Window Width / Window Level (WW/WL), Nearest-Neighbor & Bilinear Zoom, DICOM metadata table, and PSNR/MSE/Entropy metrics. |
| **2. Spatial Filters** | Average, Gaussian (with live normalized kernel heatmap), Median, Sobel/Prewitt (`Gx`, `Gy`, Combined), Laplacian, and Unsharp Masking with live preview and quantitative deltas. |
| **3. Histogram & Contrast** | Dual dark-mode Histogram + CDF overlay comparing input vs. preview for Local Adaptive Equalization (CLAHE), Global Equalization, Percentile Stretching, and Gamma Correction. |
| **4. Frequency & Notch** | 2D FFT spectrum with conjugate notch overlays, 1-click Periodic Noise Demo, Auto-Detect Periodic Peaks, manual `(u, v)` coordinate entry, Transfer Mask $H(u,v)$, and Radial LP/HP filters. |
| **5. ROI & Noise Lab** | Deterministic synthetic noise injection + interactive X/Y ROI selection with live cyan bounding box, zoomed ROI crop, local histogram, and 6 statistical metrics. |
| **6. Morphology Engine** | Manual & Auto-Otsu binarization, live Square/Cross/Disk SE grid preview, and 7 binary morphological operators with foreground area telemetry. |

---

## 🚀 Quick Start

### 1. Run the Streamlit Web Workbench (Recommended)

```bash
git clone https://github.com/YoussefYoussefG/Medical-Image-Studio.git
cd Medical-Image-Studio

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
```

### 2. Run the Desktop Workstation (CustomTkinter)

```bash
pip install -r requirements-desktop.txt
python main.py
```

### 3. Run the Automated Test Suite

```bash
pytest -v
# or using Python's built-in unittest:
python3 -m unittest discover -s tests -v
```

---

## ☁️ Deploy on Streamlit Community Cloud

This repository is pre-configured for **Streamlit Community Cloud** (same deployment platform as [`RNA-secondary-structure-dp`](https://github.com/YoussefYoussefG/RNA-secondary-structure-dp)):

- **Main file path:** `app.py`
- **Dependencies:** `requirements.txt` (headless cloud-safe, no GUI/Tkinter dependency)
- **Theme config:** `.streamlit/config.toml`

Click below to deploy directly from GitHub:

[![Deploy to Streamlit Community Cloud](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=YoussefYoussefG/Medical-Image-Studio&branch=main&mainModule=app.py)

---

## 📁 Project Architecture

```text
Medical-Image-Studio/
├── app.py                     # 6-tab Interactive Streamlit Web Workbench
├── main.py                    # Desktop CustomTkinter entry point
├── requirements.txt           # Cloud-safe Streamlit & Core dependencies
├── requirements-desktop.txt   # Optional desktop CustomTkinter dependency
├── .streamlit/
│   └── config.toml            # Clinical dark-mode theme & server config
├── Core/                      # From-scratch medical image processing library
│   ├── image_io.py            # DICOM (.dcm/.IMA) & standard image I/O
│   ├── convolution.py         # Vectorized stride-based 2D convolution
│   ├── filters.py             # Average, Gaussian, Median, Sobel, Prewitt, Laplacian, Unsharp
│   ├── histogram.py           # Global/Local Eq, CLAHE clip, Contrast Stretch, Gamma
│   ├── frequency.py           # 2D FFT, Notch Reject, Peak Auto-Detect, LP/HP filters
│   ├── interpolation.py       # Nearest-Neighbor & Bilinear resizing
│   ├── morphology.py          # Otsu, Square/Cross/Disk SE, Erode/Dilate/Open/Close/Grad/Hat
│   ├── noise.py               # Gaussian, Uniform, Salt & Pepper, Periodic noise
│   ├── roi_stats.py           # From-scratch histogram ROI statistics
│   ├── metrics.py             # MSE, MAE, PSNR (dB), Shannon Entropy
│   ├── pipeline.py            # Sequential Undo/Redo/Reset/Jump pipeline manager
│   └── utils.py               # Clamping, normalization & clinical Window/Level
├── gui/                       # Original CustomTkinter desktop GUI tabs
├── assets/                    # Clinical DICOM (.IMA, .dcm) & benchmark images
└── tests/
    └── test_core.py           # End-to-end automated verification suite
```
