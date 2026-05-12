# Image Processing Platform

This is a comprehensive computer vision and medical image processing application, featuring both a core processing library and a rich Graphical User Interface (GUI). It is capable of handling standard image formats as well as medical DICOM datasets.

## Project Architecture

The project is structured into three main modules:

### 1. Core (`/Core`)
The computational backend that implements various image processing algorithms from scratch or wrapping efficient libraries.
* **`image_io.py`**: Handles reading and writing standard images and medical DICOM files (`.dcm`, `.IMA`).
* **`filters.py`**: Spatial domain filtering (smoothing, sharpening, etc.).
* **`frequency.py`**: Frequency domain analysis and filtering (Fourier transforms, high-pass, low-pass).
* **`morphology.py`**: Morphological operations (erosion, dilation, opening, closing).
* **`noise.py`**: Synthesis and reduction of different noise profiles.
* **`histogram.py`**: Histogram equalization and statistical analysis of pixel distributions.
* **`convolution.py`**: Implementation of 2D image convolution.
* **`interpolation.py`**: Image scaling and geometric transformations.
* **`roi_stats.py`**: Region of Interest definition and statistical extraction.
* **`pipeline.py`**: Orchestrates sequential applications of the above operations.
* **`utils.py`**: Shared helper functions.

### 2. GUI (`/gui`)
A modular desktop interface providing interactive tools for the underlying `Core` functions.
* **`app_window.py`**: The main application container that unifies the interface.
* **`viewer_tab.py`**: The central image canvas for visualizing inputs/outputs and DICOM slices.
* **`filters_tab.py` / `morphology_tab.py` / `notch_tab.py`**: Interactive controls for spatial, morphological, and notch filtering.
* **`histogram_tab.py`**: Visualizations for image histograms and intensity adjustments.
* **`roi_tab.py`**: Tools for selecting regions of interest and analyzing local statistics.
* **`pipeline_panel.py`**: A UI component to build, reorder, and apply a stack of operations.

### 3. Entry Point
* **`main.py`**: Bootstraps the application, instantiates the main window, and starts the event loop.

## Setup Instructions

1. Ensure you have Python installed.
2. Create and activate a virtual environment (`python -m venv venv`, then `source venv/bin/activate` or `venv\Scripts\activate` on Windows).
3. Install dependencies (e.g., NumPy, OpenCV, PyQt/PySide6, pydicom) based on the `requirements.txt` if available.
4. Run the application:
```bash
python main.py
```

## Roadmap / Potential Improvements
- Abstract the base `Filter` classes to allow for custom user plugins.
- Introduce multithreading in `pipeline.py` to prevent GUI blocking during heavy convolutions.
- Expand support for 3D volumetric rendering of DICOM series.
