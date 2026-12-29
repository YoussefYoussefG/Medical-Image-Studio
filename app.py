"""Interactive Streamlit Medical Image Processing Workbench.

Medical Image Studio — Clinical DICOM & Digital Image Processing Suite
From-scratch spatial filtering, frequency/notch filtering, adaptive histogram
equalization, ROI statistical analysis, and binary morphological engine.

Launch locally with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import streamlit as st

from Core.filters import (
    apply_edge_detection,
    apply_laplacian,
    apply_median_filter,
    apply_smoothing,
    apply_unsharp_mask,
    build_average_kernel,
    build_gaussian_kernel,
)
from Core.frequency import (
    apply_notch_filter,
    build_frequency_filter_mask,
    build_notch_reject_mask,
    compute_spectrum,
    detect_periodic_peaks,
    spectrum_to_display,
)
from Core.histogram import (
    compute_histogram,
    contrast_stretch,
    gamma_correction,
    global_histogram_equalization,
    local_histogram_equalization,
)
from Core.image_io import (
    extract_metadata,
    extract_metadata_from_bytes,
    image_to_png_bytes,
    load_image,
    load_image_from_bytes,
)
from Core.interpolation import zoom_image
from Core.metrics import compute_entropy, compute_image_metrics
from Core.morphology import (
    black_hat,
    build_structuring_element,
    closing,
    dilate,
    erode,
    morphological_gradient,
    opening,
    otsu_threshold,
    threshold_image,
    top_hat,
)
from Core.noise import (
    inject_gaussian_noise,
    inject_periodic_noise,
    inject_salt_pepper_noise,
    inject_uniform_noise,
)
from Core.pipeline import PipelineManager
from Core.roi_stats import compute_roi_statistics
from Core.utils import apply_window_level

# -----------------------------------------------------------------------------
# Page Configuration & Clinical Dark-Mode Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Medical Image Studio | Clinical DIP Workbench",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .studio-header {
            background: linear-gradient(135deg, #0F172A 0%, #111827 60%, #083344 100%);
            border: 1px solid #1E293B;
            border-radius: 0.85rem;
            padding: 1.2rem 1.5rem;
            margin-bottom: 1rem;
        }
        .studio-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .studio-subtitle {
            color: #94A3B8;
            font-size: 0.94rem;
            margin: 0.3rem 0 0 0;
        }
        .badge-row {
            margin-top: 0.65rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .studio-badge {
            display: inline-block;
            background: rgba(6, 182, 212, 0.14);
            color: #22D3EE;
            border: 1px solid rgba(6, 182, 212, 0.32);
            border-radius: 999px;
            padding: 0.18rem 0.68rem;
            font-size: 0.76rem;
            font-weight: 600;
            font-family: "JetBrains Mono", "Fira Code", monospace;
        }
        .pipeline-step {
            background-color: #0F172A;
            border: 1px solid #1E293B;
            border-left: 3px solid #06B6D4;
            border-radius: 0.45rem;
            padding: 0.42rem 0.65rem;
            margin-bottom: 0.35rem;
            font-family: "JetBrains Mono", "Fira Code", monospace;
            font-size: 0.80rem;
            color: #E2E8F0;
        }
        .pipeline-step-active {
            border-left: 3px solid #10B981;
            background-color: #064E3B33;
        }
        .section-caption {
            color: #94A3B8;
            font-size: 0.88rem;
            margin-top: -0.35rem;
            margin-bottom: 0.8rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sample Dataset Registry
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

SAMPLE_DATASETS: Dict[str, Tuple[str, str]] = {
    "Brain MRI (DICOM .IMA)": (
        os.path.join(ASSETS_DIR, "01_Head_SPACE_CS.IMA"),
        "Clinical Siemens MR Head SPACE_CS scan in native DICOM (.IMA) format.",
    ),
    "Carotid Angiography CE-MRA (DICOM .dcm)": (
        os.path.join(ASSETS_DIR, "02_Angio_Carotids_CE-MRA.dcm"),
        "Contrast-Enhanced MR Angiography of carotid arteries in DICOM (.dcm) format.",
    ),
    "Brain MRI Reference (JPEG)": (
        os.path.join(ASSETS_DIR, "01_Head_SPACE_CS.jpg"),
        "High-resolution brain MRI reference slice (1181×1181 JPEG).",
    ),
    "Diagnostic Benchmark (Grayscale JPEG)": (
        os.path.join(ASSETS_DIR, "12987770865_fe17618f19_c.jpg"),
        "Standard 512×512 reference image for spatial & frequency filter testing.",
    ),
    "Classic Test Image (Airplane BMP)": (
        os.path.join(ASSETS_DIR, "airplane.bmp"),
        "Classic 512×512 uncompressed BMP benchmark image.",
    ),
}

COLORMAPS = ["gray", "bone", "viridis", "inferno", "magma", "cividis"]


# -----------------------------------------------------------------------------
# Visualization Helpers (Dark Clinical Theme)
# -----------------------------------------------------------------------------
def _apply_cmap(image: np.ndarray, cmap_name: str = "gray") -> np.ndarray:
    """Maps a 2D uint8 grayscale image through a Matplotlib colormap to RGB uint8."""
    if cmap_name == "gray":
        return image
    cmap = plt.get_cmap(cmap_name)
    colored = cmap(image.astype(np.float64) / 255.0)[..., :3]
    return np.clip(np.round(colored * 255.0), 0, 255).astype(np.uint8)


def _plot_histogram_comparison(
    original: np.ndarray,
    current: np.ndarray,
    label_orig: str = "Original",
    label_curr: str = "Current / Preview",
) -> plt.Figure:
    """Creates a dual-panel dark-mode Matplotlib histogram & CDF comparison figure."""
    hist_o = compute_histogram(original)
    hist_c = compute_histogram(current)
    cdf_o = np.cumsum(hist_o) / max(hist_o.sum(), 1)
    cdf_c = np.cumsum(hist_c) / max(hist_c.sum(), 1)
    bins = np.arange(256)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6), dpi=130)
    fig.patch.set_facecolor("#0F172A")

    for ax in (ax1, ax2):
        ax.set_facecolor("#0B1120")
        ax.tick_params(colors="#CBD5E1", labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, color="#1E293B", linestyle="--", linewidth=0.6, alpha=0.8)

    ax1.fill_between(bins, hist_o, color="#64748B", alpha=0.35, label=label_orig)
    ax1.plot(bins, hist_o, color="#94A3B8", linewidth=1.1)
    ax1.fill_between(bins, hist_c, color="#06B6D4", alpha=0.35, label=label_curr)
    ax1.plot(bins, hist_c, color="#22D3EE", linewidth=1.3)
    ax1.set_title("Intensity Distribution (256-Bin Histogram)", color="#F8FAFC", fontsize=10, pad=8)
    ax1.set_xlabel("Pixel Intensity (0–255)", color="#CBD5E1", fontsize=8.5)
    ax1.set_ylabel("Pixel Count", color="#CBD5E1", fontsize=8.5)
    ax1.set_xlim(0, 255)
    ax1.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=8)

    ax2.plot(bins, cdf_o, color="#94A3B8", linewidth=1.5, linestyle="--", label=f"{label_orig} CDF")
    ax2.plot(bins, cdf_c, color="#10B981", linewidth=1.8, label=f"{label_curr} CDF")
    ax2.set_title("Cumulative Distribution Function (CDF)", color="#F8FAFC", fontsize=10, pad=8)
    ax2.set_xlabel("Pixel Intensity (0–255)", color="#CBD5E1", fontsize=8.5)
    ax2.set_ylabel("Cumulative Probability", color="#CBD5E1", fontsize=8.5)
    ax2.set_xlim(0, 255)
    ax2.set_ylim(0, 1.03)
    ax2.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=8)

    fig.tight_layout()
    return fig


def _plot_single_histogram(hist: np.ndarray, title: str = "ROI Intensity Histogram") -> plt.Figure:
    bins = np.arange(256)
    fig, ax = plt.subplots(figsize=(5.6, 3.0), dpi=130)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0B1120")
    ax.bar(bins, hist, width=1.0, color="#06B6D4", alpha=0.85)
    ax.set_title(title, color="#F8FAFC", fontsize=9.5, pad=6)
    ax.set_xlabel("Intensity", color="#CBD5E1", fontsize=8.5)
    ax.set_ylabel("Frequency", color="#CBD5E1", fontsize=8.5)
    ax.set_xlim(0, 255)
    ax.tick_params(colors="#CBD5E1", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, color="#1E293B", linestyle="--", linewidth=0.5, alpha=0.7)
    fig.tight_layout()
    return fig


def _plot_kernel_heatmap(kernel: np.ndarray, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(3.4, 3.2), dpi=130)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0B1120")
    im = ax.imshow(kernel, cmap="viridis")
    ax.set_title(title, color="#F8FAFC", fontsize=9.5, pad=6)
    ax.tick_params(colors="#CBD5E1", labelsize=7.5)
    if kernel.shape[0] <= 7:
        for r in range(kernel.shape[0]):
            for c in range(kernel.shape[1]):
                ax.text(
                    c, r, f"{kernel[r, c]:.3f}",
                    ha="center", va="center", color="#F8FAFC", fontsize=6.5,
                )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#CBD5E1", labelsize=7)
    fig.tight_layout()
    return fig


def _plot_spectrum_with_notches(
    spec_disp: np.ndarray,
    points: List[Tuple[int, int]],
    radius: float,
) -> plt.Figure:
    rows, cols = spec_disp.shape
    cr, cc = rows // 2, cols // 2
    fig, ax = plt.subplots(figsize=(4.6, 4.6), dpi=130)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0B1120")
    ax.imshow(spec_disp, cmap="magma")
    ax.set_title("2D FFT Log-Magnitude Spectrum", color="#F8FAFC", fontsize=9.5, pad=6)
    ax.tick_params(colors="#CBD5E1", labelsize=7.5)

    for (u, v) in points:
        mu, mv = 2 * cr - u, 2 * cc - v
        c1 = patches.Circle((v, u), radius=radius, edgecolor="#22D3EE", facecolor="none", linewidth=1.4)
        c2 = patches.Circle((mv, mu), radius=radius, edgecolor="#F59E0B", facecolor="none", linewidth=1.2, linestyle="--")
        ax.add_patch(c1)
        ax.add_patch(c2)
        ax.plot(v, u, marker="+", color="#22D3EE", markersize=6)
        ax.plot(mv, mu, marker="+", color="#F59E0B", markersize=6)

    fig.tight_layout()
    return fig


def _plot_roi_overlay(image: np.ndarray, x1: int, y1: int, x2: int, y2: int, cmap: str = "gray") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.4, 5.4), dpi=130)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0B1120")
    ax.imshow(image, cmap=cmap, vmin=0, vmax=255)
    rect = patches.Rectangle(
        (x1, y1),
        max(1, x2 - x1),
        max(1, y2 - y1),
        linewidth=2.0,
        edgecolor="#22D3EE",
        facecolor=(6 / 255, 182 / 255, 212 / 255, 0.14),
    )
    ax.add_patch(rect)
    ax.set_title(f"Selected ROI: X[{x1}:{x2}], Y[{y1}:{y2}]", color="#F8FAFC", fontsize=9.5, pad=6)
    ax.tick_params(colors="#CBD5E1", labelsize=8)
    fig.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# Session State Management
# -----------------------------------------------------------------------------
def _load_sample_into_pipeline(sample_name: str) -> None:
    path, _ = SAMPLE_DATASETS[sample_name]
    img = load_image(path)
    meta = extract_metadata(path)
    pm = PipelineManager()
    pm.set_original(img, label=f"Loaded: {sample_name}")
    st.session_state["pipeline"] = pm
    st.session_state["metadata"] = meta
    st.session_state["source_label"] = sample_name
    st.session_state["notch_points"] = []


def _init_session_state() -> None:
    if "pipeline" not in st.session_state:
        default_name = next(iter(SAMPLE_DATASETS.keys()))
        _load_sample_into_pipeline(default_name)
    if "source_mode" not in st.session_state:
        st.session_state["source_mode"] = "Sample Medical Scans"
    if "selected_sample" not in st.session_state:
        st.session_state["selected_sample"] = next(iter(SAMPLE_DATASETS.keys()))
    if "last_upload_key" not in st.session_state:
        st.session_state["last_upload_key"] = None
    if "notch_points" not in st.session_state:
        st.session_state["notch_points"] = []


_init_session_state()

# -----------------------------------------------------------------------------
# Sidebar: Image Source, Sequential Pipeline Stack & Export
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🩻 Medical Image Studio")
    st.caption("Clinical DICOM & Digital Image Processing Workbench")

    st.markdown("### 1. Image Input")
    source_mode = st.radio(
        "Input Source",
        options=["Sample Medical Scans", "Upload Image / DICOM"],
        index=0 if st.session_state["source_mode"] == "Sample Medical Scans" else 1,
        label_visibility="collapsed",
    )
    st.session_state["source_mode"] = source_mode

    if source_mode == "Sample Medical Scans":
        chosen_sample = st.selectbox(
            "Curated Clinical & Benchmark Scans",
            options=list(SAMPLE_DATASETS.keys()),
            index=list(SAMPLE_DATASETS.keys()).index(st.session_state["selected_sample"]),
        )
        st.caption(SAMPLE_DATASETS[chosen_sample][1])
        if chosen_sample != st.session_state["selected_sample"] or st.button(
            "Reload Selected Sample", use_container_width=True
        ):
            st.session_state["selected_sample"] = chosen_sample
            _load_sample_into_pipeline(chosen_sample)
            st.rerun()
    else:
        uploaded = st.file_uploader(
            "Upload DICOM (.dcm, .IMA) or Standard Image (.png, .jpg, .bmp, .tif)",
            type=["dcm", "dicom", "ima", "png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        )
        if uploaded is not None:
            upload_key = (uploaded.name, uploaded.size)
            if upload_key != st.session_state["last_upload_key"]:
                raw_bytes = uploaded.getvalue()
                try:
                    img = load_image_from_bytes(raw_bytes, filename=uploaded.name)
                    meta = extract_metadata_from_bytes(raw_bytes, filename=uploaded.name)
                    pm = PipelineManager()
                    pm.set_original(img, label=f"Uploaded: {uploaded.name}")
                    st.session_state["pipeline"] = pm
                    st.session_state["metadata"] = meta
                    st.session_state["source_label"] = uploaded.name
                    st.session_state["last_upload_key"] = upload_key
                    st.session_state["notch_points"] = []
                    st.success(f"Loaded `{uploaded.name}` ({img.shape[1]}×{img.shape[0]})")
                except Exception as exc:
                    st.error(f"Failed to decode file: {exc}")

    st.divider()
    st.markdown("### 2. Sequential Pipeline")
    pipeline: PipelineManager = st.session_state["pipeline"]

    c_undo, c_redo, c_reset = st.columns(3)
    with c_undo:
        if st.button("↩ Undo", disabled=not pipeline.can_undo(), use_container_width=True):
            pipeline.undo()
            st.rerun()
    with c_redo:
        if st.button("↪ Redo", disabled=not pipeline.can_redo(), use_container_width=True):
            pipeline.redo()
            st.rerun()
    with c_reset:
        if st.button("⟲ Reset", disabled=not pipeline.can_undo(), use_container_width=True):
            pipeline.reset()
            st.rerun()

    history = pipeline.get_history()
    for idx, label in enumerate(history):
        active_cls = " pipeline-step-active" if idx == len(history) - 1 else ""
        st.markdown(
            f'<div class="pipeline-step{active_cls}"><b>{idx}.</b> {label}</div>',
            unsafe_allow_html=True,
        )

    if len(history) > 1:
        jump_idx = st.selectbox(
            "Jump back to step",
            options=list(range(len(history))),
            index=len(history) - 1,
            format_func=lambda i: f"Step {i}: {history[i]}",
        )
        if jump_idx != len(history) - 1:
            pipeline.jump_to(jump_idx)
            st.rerun()

    st.divider()
    st.markdown("### 3. Display & Export")
    cmap_choice = st.selectbox("Clinical Colormap", options=COLORMAPS, index=0)

    current_img = pipeline.current_image()
    if current_img is not None:
        png_bytes = image_to_png_bytes(current_img)
        st.download_button(
            "⬇️ Download Processed PNG",
            data=png_bytes,
            file_name="medical_image_processed.png",
            mime="image/png",
            use_container_width=True,
        )
        pipeline_report = json.dumps(
            {
                "source": st.session_state.get("source_label", "Unknown"),
                "shape": list(current_img.shape),
                "steps": history,
                "metadata": st.session_state.get("metadata", {}),
            },
            indent=2,
        )
        st.download_button(
            "📄 Export Pipeline Log (JSON)",
            data=pipeline_report,
            file_name="pipeline_audit.json",
            mime="application/json",
            use_container_width=True,
        )

# -----------------------------------------------------------------------------
# Main Workspace Header & Live Telemetry
# -----------------------------------------------------------------------------
original_img = pipeline.original_image()
current_img = pipeline.current_image()
metadata = st.session_state.get("metadata", {})
metrics = compute_image_metrics(original_img, current_img)

st.markdown(
    """
    <div class="studio-header">
        <p class="studio-title">🩻 Medical Image Studio — Clinical DIP Workbench</p>
        <p class="studio-subtitle">
            Interactive Digital Medical Image Processing Platform · Native From-Scratch Algorithms · DICOM (.dcm / .IMA) Support
        </p>
        <div class="badge-row">
            <span class="studio-badge">2D Stride Convolution</span>
            <span class="studio-badge">Spatial & Edge Filters</span>
            <span class="studio-badge">Adaptive Histogram + CLAHE</span>
            <span class="studio-badge">2D FFT & Notch Reject</span>
            <span class="studio-badge">From-Scratch ROI Stats</span>
            <span class="studio-badge">Otsu + Morphology Engine</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Dimensions", f"{current_img.shape[1]} × {current_img.shape[0]}")
k2.metric("Modality / Format", f"{metadata.get('Modality', 'N/A')} · {metadata.get('Format', 'Image')}")
k3.metric("Pipeline Steps", f"{pipeline.depth() - 1} applied")
psnr_val = metrics["psnr_db"]
k4.metric("PSNR vs Original", "∞ dB" if psnr_val == float("inf") else (f"{psnr_val} dB" if psnr_val is not None else "Resized"))
k5.metric(
    "Shannon Entropy",
    f"{metrics['entropy_current']:.3f} bits",
    delta=f"{metrics['entropy_current'] - metrics['entropy_original']:+.3f}",
)

# -----------------------------------------------------------------------------
# 6-Tab Clinical Workbench
# -----------------------------------------------------------------------------
tab_viewer, tab_filters, tab_hist, tab_freq, tab_roi, tab_morph = st.tabs(
    [
        "🩻 Viewer & DICOM",
        "🎛️ Spatial Filters",
        "📊 Histogram & Contrast",
        "🌊 Frequency & Notch",
        "🔬 ROI & Noise Lab",
        "🧬 Morphology Engine",
    ]
)

# =============================================================================
# TAB 1: Viewer, DICOM Window/Level, Zoom/Interpolation & Metadata
# =============================================================================
with tab_viewer:
    st.markdown("#### Multi-Format Clinical Viewport, Window/Level & Interpolation")
    st.markdown(
        '<p class="section-caption">Inspect DICOM headers, adjust clinical Window Width / Level (WW/WL), compare original vs. processed output, and evaluate Nearest-Neighbor vs. Bilinear zoom.</p>',
        unsafe_allow_html=True,
    )

    v_ctrl, v_main = st.columns([1, 2.6], gap="large")
    with v_ctrl:
        view_mode = st.radio(
            "Viewport Mode",
            options=["Side-by-Side (Original vs Current)", "Current Image Only", "Absolute Difference Map"],
        )

        st.markdown("**Clinical Window / Level (WW / WL)**")
        ww = st.slider("Window Width (WW)", min_value=10, max_value=255, value=255, step=1)
        wl = st.slider("Window Level (WL)", min_value=0, max_value=255, value=128, step=1)
        ww_active = (ww != 255 or wl != 128)
        if st.button("Apply Window/Level to Pipeline", disabled=not ww_active, use_container_width=True):
            mapped = apply_window_level(current_img, ww, wl)
            pipeline.push(mapped, f"Window/Level (WW={ww}, WL={wl})")
            st.rerun()

        st.divider()
        st.markdown("**Spatial Zoom & Interpolation**")
        zoom_factor = st.slider("Zoom Factor", min_value=0.25, max_value=3.0, value=1.0, step=0.25)
        interp_method = st.selectbox("Interpolation Method", options=["nearest", "bilinear"])
        if st.button("Apply Zoom to Pipeline", disabled=abs(zoom_factor - 1.0) < 1e-3, use_container_width=True):
            zoomed = zoom_image(current_img, zoom_factor, method=interp_method)
            pipeline.push(zoomed, f"Zoom {zoom_factor:.2f}x ({interp_method})")
            st.rerun()

    with v_main:
        display_curr = apply_window_level(current_img, ww, wl) if ww_active else current_img
        if abs(zoom_factor - 1.0) > 1e-3:
            display_curr = zoom_image(display_curr, zoom_factor, method=interp_method)

        if view_mode == "Side-by-Side (Original vs Current)":
            c_left, c_right = st.columns(2)
            with c_left:
                st.image(
                    _apply_cmap(original_img, cmap_choice),
                    caption=f"Original ({original_img.shape[1]}×{original_img.shape[0]})",
                    use_container_width=True,
                )
            with c_right:
                cap = f"Current ({display_curr.shape[1]}×{display_curr.shape[0]})"
                if ww_active:
                    cap += f" · WW={ww}/WL={wl}"
                st.image(
                    _apply_cmap(display_curr, cmap_choice),
                    caption=cap,
                    use_container_width=True,
                )
        elif view_mode == "Current Image Only":
            st.image(
                _apply_cmap(display_curr, cmap_choice),
                caption=f"Current View ({display_curr.shape[1]}×{display_curr.shape[0]})",
                use_container_width=True,
            )
        else:
            if original_img.shape == current_img.shape:
                diff = np.abs(current_img.astype(np.int16) - original_img.astype(np.int16)).astype(np.uint8)
                boosted = np.clip(diff.astype(np.float64) * 3.0, 0, 255).astype(np.uint8)
                st.image(
                    _apply_cmap(boosted, "inferno"),
                    caption="3× Amplified |Current − Original| Difference Map",
                    use_container_width=True,
                )
            else:
                st.info("Difference map requires Original and Current images to have matching dimensions.")

    st.divider()
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.markdown("##### 📋 DICOM & File Metadata")
        meta_df = pd.DataFrame(
            [{"Field": k, "Value": str(v)} for k, v in metadata.items()]
        )
        st.dataframe(meta_df, use_container_width=True, hide_index=True)
    with m_col2:
        st.markdown("##### 📐 Quantitative Telemetry")
        metrics_df = pd.DataFrame(
            [
                {"Metric": "Mean Squared Error (MSE)", "Value": str(metrics["mse"])},
                {"Metric": "Mean Absolute Error (MAE)", "Value": str(metrics["mae"])},
                {"Metric": "Peak Signal-to-Noise Ratio (PSNR)", "Value": "∞ dB" if psnr_val == float("inf") else f"{psnr_val} dB"},
                {"Metric": "Original Entropy (bits)", "Value": f"{metrics['entropy_original']:.4f}"},
                {"Metric": "Current Entropy (bits)", "Value": f"{metrics['entropy_current']:.4f}"},
                {"Metric": "Intensity Range [min, max]", "Value": f"[{int(current_img.min())}, {int(current_img.max())}]"},
            ]
        )
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)


# =============================================================================
# TAB 2: Spatial Filters & Sharpening
# =============================================================================
with tab_filters:
    st.markdown("#### Spatial Domain Filtering, Edge Detection & Sharpening")
    st.markdown(
        '<p class="section-caption">All convolutions, Gaussian/Average kernels, non-linear Median windows, Sobel/Prewitt gradients, and Unsharp Masks run natively from scratch.</p>',
        unsafe_allow_html=True,
    )

    f_ctrl, f_view = st.columns([1, 2.5], gap="large")
    preview_kernel: Optional[np.ndarray] = None

    with f_ctrl:
        filter_choice = st.selectbox(
            "Spatial Filter",
            options=[
                "Average Smoothing",
                "Gaussian Smoothing",
                "Median Filter (Non-Linear)",
                "Sobel Edge Detection",
                "Prewitt Edge Detection",
                "Laplacian Edge / Sharpen",
                "Unsharp Masking (Sharpen)",
            ],
        )

        if filter_choice == "Average Smoothing":
            k_size = st.select_slider("Kernel Size", options=[3, 5, 7, 9, 11], value=3)
            preview_kernel = build_average_kernel(k_size)
            preview_img = apply_smoothing(current_img, preview_kernel)
            step_desc = f"Average Filter ({k_size}×{k_size})"

        elif filter_choice == "Gaussian Smoothing":
            k_size = st.select_slider("Kernel Size", options=[3, 5, 7, 9, 11], value=5)
            variance = st.slider("Gaussian Variance (σ²)", min_value=0.2, max_value=10.0, value=1.5, step=0.1)
            preview_kernel = build_gaussian_kernel(k_size, variance)
            preview_img = apply_smoothing(current_img, preview_kernel)
            step_desc = f"Gaussian Filter ({k_size}×{k_size}, σ²={variance:.1f})"

        elif filter_choice == "Median Filter (Non-Linear)":
            k_size = st.select_slider("Window Size", options=[3, 5, 7, 9], value=3)
            preview_img = apply_median_filter(current_img, k_size)
            step_desc = f"Median Filter ({k_size}×{k_size})"

        elif filter_choice in ("Sobel Edge Detection", "Prewitt Edge Detection"):
            op = "sobel" if "Sobel" in filter_choice else "prewitt"
            edge_mode = st.radio("Edge Component", options=["Combined Magnitude", "Horizontal (Gx)", "Vertical (Gy)"])
            eh, ev, em = apply_edge_detection(current_img, operator=op)
            if edge_mode == "Horizontal (Gx)":
                preview_img = eh
            elif edge_mode == "Vertical (Gy)":
                preview_img = ev
            else:
                preview_img = em
            step_desc = f"{op.capitalize()} Edge ({edge_mode})"

        elif filter_choice == "Laplacian Edge / Sharpen":
            conn = st.radio("Neighborhood Connectivity", options=[4, 8], horizontal=True)
            sharpen_mode = st.checkbox("Add to Original (Sharpen Mode)", value=True)
            alpha = st.slider("Sharpening Strength (α)", min_value=0.1, max_value=2.0, value=0.5, step=0.1, disabled=not sharpen_mode)
            preview_img = apply_laplacian(current_img, connectivity=conn, sharpen=sharpen_mode, alpha=alpha)
            step_desc = f"Laplacian {conn}-conn ({'Sharpen α=' + str(alpha) if sharpen_mode else 'Edges'})"

        else:  # Unsharp Masking
            k_size = st.select_slider("Blur Kernel Size", options=[3, 5, 7, 9], value=5)
            variance = st.slider("Blur Variance (σ²)", min_value=0.3, max_value=8.0, value=1.5, step=0.1)
            amount = st.slider("Sharpen Amount", min_value=0.2, max_value=3.0, value=1.2, step=0.1)
            preview_img = apply_unsharp_mask(current_img, kernel_size=k_size, variance=variance, amount=amount)
            step_desc = f"Unsharp Mask (k={k_size}, σ²={variance:.1f}, amt={amount:.1f})"

        if st.button("✅ Apply Spatial Filter to Pipeline", type="primary", use_container_width=True):
            pipeline.push(preview_img, step_desc)
            st.rerun()

        if preview_kernel is not None:
            fig_k = _plot_kernel_heatmap(preview_kernel, f"Normalized Kernel ({preview_kernel.shape[0]}×{preview_kernel.shape[1]})")
            st.pyplot(fig_k, use_container_width=True)
            plt.close(fig_k)

    with f_view:
        fc1, fc2 = st.columns(2)
        with fc1:
            st.image(_apply_cmap(current_img, cmap_choice), caption="Active Input", use_container_width=True)
        with fc2:
            st.image(_apply_cmap(preview_img, cmap_choice), caption=f"Live Preview: {step_desc}", use_container_width=True)

        f_metrics = compute_image_metrics(current_img, preview_img)
        fm1, fm2, fm3 = st.columns(3)
        fm1.metric("Preview Entropy", f"{f_metrics['entropy_current']:.3f} bits", delta=f"{f_metrics['entropy_current'] - f_metrics['entropy_original']:+.3f}")
        fm2.metric("MSE vs Input", f"{f_metrics['mse']}")
        fm3.metric("PSNR vs Input", "∞ dB" if f_metrics["psnr_db"] == float("inf") else f"{f_metrics['psnr_db']} dB")


# =============================================================================
# TAB 3: Histogram & Adaptive Contrast Lab
# =============================================================================
with tab_hist:
    st.markdown("#### Histogram Equalization, Adaptive Sliding-Window CLAHE & Contrast")
    st.markdown(
        '<p class="section-caption">Enhance low-contrast clinical scans using Global Equalization, Overlapping Local Equalization (with optional CLAHE clip limit), Percentile Stretching, or Gamma Correction.</p>',
        unsafe_allow_html=True,
    )

    h_ctrl, h_view = st.columns([1, 2.5], gap="large")
    with h_ctrl:
        hist_method = st.selectbox(
            "Enhancement Method",
            options=[
                "Local Histogram Equalization (Adaptive)",
                "Global Histogram Equalization",
                "Percentile Contrast Stretching",
                "Gamma Correction (Power-Law)",
            ],
        )

        if hist_method == "Local Histogram Equalization (Adaptive)":
            blk_size = st.select_slider("Local Block Size", options=[8, 16, 32, 64, 128], value=32)
            use_clip = st.checkbox("Enable CLAHE Contrast Clip Limit", value=True)
            clip_val = st.slider("Clip Limit Multiplier", min_value=1.0, max_value=8.0, value=3.0, step=0.5, disabled=not use_clip)
            with st.spinner("Computing overlapping local histogram equalization..."):
                hist_preview = local_histogram_equalization(
                    current_img,
                    block_size=blk_size,
                    clip_limit=clip_val if use_clip else None,
                )
            hist_desc = f"Local Hist Eq (blk={blk_size}" + (f", clip={clip_val})" if use_clip else ")")

        elif hist_method == "Global Histogram Equalization":
            hist_preview = global_histogram_equalization(current_img)
            hist_desc = "Global Histogram Equalization"

        elif hist_method == "Percentile Contrast Stretching":
            p_low, p_high = st.slider("Percentile Window (%)", min_value=0.0, max_value=100.0, value=(2.0, 98.0), step=0.5)
            hist_preview = contrast_stretch(current_img, low_percentile=p_low, high_percentile=p_high)
            hist_desc = f"Contrast Stretch ({p_low:.1f}%–{p_high:.1f}%)"

        else:
            gamma_val = st.slider("Gamma (γ)", min_value=0.2, max_value=3.5, value=0.7, step=0.05)
            hist_preview = gamma_correction(current_img, gamma=gamma_val)
            hist_desc = f"Gamma Correction (γ={gamma_val:.2f})"

        if st.button("✅ Apply Contrast Enhancement", type="primary", use_container_width=True):
            pipeline.push(hist_preview, hist_desc)
            st.rerun()

    with h_view:
        hc1, hc2 = st.columns(2)
        with hc1:
            st.image(_apply_cmap(current_img, cmap_choice), caption="Active Input", use_container_width=True)
        with hc2:
            st.image(_apply_cmap(hist_preview, cmap_choice), caption=f"Preview: {hist_desc}", use_container_width=True)

    fig_h = _plot_histogram_comparison(current_img, hist_preview, label_orig="Active Input", label_curr="Preview")
    st.pyplot(fig_h, use_container_width=True)
    plt.close(fig_h)


# =============================================================================
# TAB 4: Frequency Domain & Notch Reject Studio
# =============================================================================
with tab_freq:
    st.markdown("#### 2D Fast Fourier Transform (FFT), Notch Reject & Frequency Filtering")
    st.markdown(
        '<p class="section-caption">Eliminate periodic scanner interference using conjugate-symmetric Ideal, Butterworth, or Gaussian Notch Reject filters, or apply radial Low-Pass / High-Pass filters.</p>',
        unsafe_allow_html=True,
    )

    spectrum = compute_spectrum(current_img)
    spec_disp = spectrum_to_display(spectrum)
    rows, cols = current_img.shape

    fr_ctrl, fr_view = st.columns([1, 2.6], gap="large")
    with fr_ctrl:
        freq_mode = st.radio("Frequency Tool", options=["Notch Reject Filter", "Radial Low-Pass / High-Pass"])
        filter_shape = st.selectbox("Filter Transfer Function", options=["butterworth", "gaussian", "ideal"])
        bw_order = st.slider("Butterworth Order (n)", min_value=1, max_value=6, value=2, disabled=(filter_shape != "butterworth"))
        preserve_range = st.checkbox("Preserve Radiometric [0–255] Scale", value=True)

        if freq_mode == "Notch Reject Filter":
            notch_radius = st.slider("Notch Cutoff Radius (D₀)", min_value=2, max_value=45, value=10, step=1)

            st.markdown("**Quick Periodic Noise Demo & Auto-Detection**")
            d_col1, d_col2 = st.columns(2)
            with d_col1:
                if st.button("⚡ Inject Periodic Noise", use_container_width=True):
                    noisy = inject_periodic_noise(current_img, amplitude=38.0, freq_u=24.0, freq_v=18.0)
                    pipeline.push(noisy, "Periodic Noise (u=24, v=18)")
                    st.session_state["notch_points"] = []
                    st.rerun()
            with d_col2:
                if st.button("🎯 Auto-Detect Peaks", use_container_width=True):
                    detected = detect_periodic_peaks(spectrum, num_peaks=2, exclude_dc_radius=14, min_separation=10)
                    st.session_state["notch_points"] = detected
                    st.rerun()

            st.markdown("**Add Manual Notch Coordinate (u, v)**")
            mc1, mc2 = st.columns(2)
            with mc1:
                u_in = st.number_input("Row (u)", min_value=0, max_value=rows - 1, value=max(0, rows // 2 - 24))
            with mc2:
                v_in = st.number_input("Col (v)", min_value=0, max_value=cols - 1, value=max(0, cols // 2 - 18))
            b_add, b_clr = st.columns(2)
            with b_add:
                if st.button("➕ Add Point", use_container_width=True):
                    pts = list(st.session_state["notch_points"])
                    pts.append((int(u_in), int(v_in)))
                    st.session_state["notch_points"] = pts
                    st.rerun()
            with b_clr:
                if st.button("🗑️ Clear Points", use_container_width=True):
                    st.session_state["notch_points"] = []
                    st.rerun()

            notch_points = st.session_state["notch_points"]
            st.caption(f"Active Notch Pairs: `{len(notch_points)}` → {notch_points}")

            freq_mask = build_notch_reject_mask(
                current_img.shape,
                notch_points,
                radius=notch_radius,
                filter_type=filter_shape,
                order=bw_order,
            )
            freq_result = apply_notch_filter(spectrum, freq_mask, preserve_range=preserve_range)
            freq_desc = f"Notch {filter_shape.capitalize()} (r={notch_radius}, {len(notch_points)} pairs)"

            if st.button("✅ Apply Notch Filter to Pipeline", type="primary", disabled=len(notch_points) == 0, use_container_width=True):
                pipeline.push(freq_result, freq_desc)
                st.session_state["notch_points"] = []
                st.rerun()
        else:
            radial_mode = st.radio("Pass Mode", options=["lowpass", "highpass"], horizontal=True)
            max_r = min(rows, cols) // 2
            cutoff = st.slider("Cutoff Frequency (D₀)", min_value=5, max_value=max(10, max_r), value=min(45, max_r))
            freq_mask = build_frequency_filter_mask(
                current_img.shape,
                cutoff=cutoff,
                filter_type=filter_shape,
                mode=radial_mode,
                order=bw_order,
            )
            freq_result = apply_notch_filter(spectrum, freq_mask, preserve_range=preserve_range if radial_mode == "lowpass" else False)
            freq_desc = f"FFT {filter_shape.capitalize()} {radial_mode.upper()} (D₀={cutoff})"
            notch_points = []
            notch_radius = 10

            if st.button("✅ Apply Frequency Filter to Pipeline", type="primary", use_container_width=True):
                pipeline.push(freq_result, freq_desc)
                st.rerun()

    with fr_view:
        fv1, fv2, fv3 = st.columns(3)
        with fv1:
            fig_spec = _plot_spectrum_with_notches(spec_disp, notch_points, radius=notch_radius if freq_mode == "Notch Reject Filter" else 0)
            st.pyplot(fig_spec, use_container_width=True)
            plt.close(fig_spec)
        with fv2:
            mask_u8 = np.clip(np.round(freq_mask * 255.0), 0, 255).astype(np.uint8)
            st.image(mask_u8, caption="Frequency Transfer Mask H(u, v)", use_container_width=True)
        with fv3:
            st.image(_apply_cmap(freq_result, cmap_choice), caption=f"Filtered Output: {freq_desc}", use_container_width=True)


# =============================================================================
# TAB 5: ROI Statistical Analysis & Synthetic Noise Lab
# =============================================================================
with tab_roi:
    st.markdown("#### Synthetic Noise Lab & From-Scratch ROI Statistical Inspector")
    st.markdown(
        '<p class="section-caption">Inject Gaussian, Uniform, Salt & Pepper, or Periodic noise to benchmark denoising filters, and extract exact local ROI statistics (Mean, Variance, Std Dev, Median, SNR, Entropy).</p>',
        unsafe_allow_html=True,
    )

    r_noise, r_roi = st.columns([1, 2.3], gap="large")
    with r_noise:
        st.markdown("##### 🧪 Synthetic Noise Generator")
        noise_kind = st.selectbox("Noise Profile", options=["Gaussian", "Uniform", "Salt & Pepper", "Periodic Sinusoidal"])
        use_seed = st.checkbox("Deterministic Seed", value=True)
        seed_val = st.number_input("Seed", min_value=0, max_value=99999, value=42, disabled=not use_seed)
        seed = int(seed_val) if use_seed else None

        if noise_kind == "Gaussian":
            n_mean = st.slider("Mean (μ)", min_value=-50.0, max_value=50.0, value=0.0, step=1.0)
            n_std = st.slider("Std Dev (σ)", min_value=1.0, max_value=80.0, value=20.0, step=1.0)
            if st.button("⚡ Inject Gaussian Noise", use_container_width=True):
                noisy = inject_gaussian_noise(current_img, mean_val=n_mean, std_dev=n_std, seed=seed)
                pipeline.push(noisy, f"Gaussian Noise (μ={n_mean:.0f}, σ={n_std:.0f})")
                st.rerun()
        elif noise_kind == "Uniform":
            n_low, n_high = st.slider("Uniform Range", min_value=-120.0, max_value=120.0, value=(-40.0, 40.0), step=5.0)
            if st.button("⚡ Inject Uniform Noise", use_container_width=True):
                noisy = inject_uniform_noise(current_img, low=n_low, high=n_high, seed=seed)
                pipeline.push(noisy, f"Uniform Noise [{n_low:.0f}, {n_high:.0f}]")
                st.rerun()
        elif noise_kind == "Salt & Pepper":
            sp_amt = st.slider("Corruption Density", min_value=0.01, max_value=0.35, value=0.05, step=0.01)
            sp_ratio = st.slider("Salt vs. Pepper Ratio", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
            if st.button("⚡ Inject Salt & Pepper", use_container_width=True):
                noisy = inject_salt_pepper_noise(current_img, amount=sp_amt, salt_vs_pepper=sp_ratio, seed=seed)
                pipeline.push(noisy, f"Salt & Pepper ({sp_amt*100:.0f}%)")
                st.rerun()
        else:
            p_amp = st.slider("Wave Amplitude", min_value=5.0, max_value=80.0, value=35.0, step=1.0)
            p_u = st.slider("Vertical Frequency (u)", min_value=2.0, max_value=60.0, value=24.0, step=1.0)
            p_v = st.slider("Horizontal Frequency (v)", min_value=2.0, max_value=60.0, value=18.0, step=1.0)
            if st.button("⚡ Inject Periodic Noise", use_container_width=True):
                noisy = inject_periodic_noise(current_img, amplitude=p_amp, freq_u=p_u, freq_v=p_v)
                pipeline.push(noisy, f"Periodic Noise (A={p_amp:.0f}, u={p_u:.0f}, v={p_v:.0f})")
                st.rerun()

    with r_roi:
        st.markdown("##### 🎯 Interactive Region of Interest (ROI)")
        img_h, img_w = current_img.shape
        sc1, sc2 = st.columns(2)
        with sc1:
            x_range = st.slider(
                "Horizontal Bounds (X)",
                min_value=0,
                max_value=img_w,
                value=(img_w // 4, (3 * img_w) // 4),
            )
        with sc2:
            y_range = st.slider(
                "Vertical Bounds (Y)",
                min_value=0,
                max_value=img_h,
                value=(img_h // 4, (3 * img_h) // 4),
            )

        stats = compute_roi_statistics(current_img, x_range[0], y_range[0], x_range[1], y_range[1])

        rv1, rv2 = st.columns([1.2, 1])
        with rv1:
            fig_roi = _plot_roi_overlay(current_img, x_range[0], y_range[0], x_range[1], y_range[1], cmap=cmap_choice)
            st.pyplot(fig_roi, use_container_width=True)
            plt.close(fig_roi)
        with rv2:
            if stats["pixel_count"] > 0:
                st.image(
                    _apply_cmap(stats["roi_pixels"], cmap_choice),
                    caption=f"ROI Crop ({stats['roi_pixels'].shape[1]}×{stats['roi_pixels'].shape[0]}, {stats['pixel_count']:,} px)",
                    use_container_width=True,
                )
            fig_rh = _plot_single_histogram(stats["histogram"], "ROI Local Histogram")
            st.pyplot(fig_rh, use_container_width=True)
            plt.close(fig_rh)

        s1, s2, s3, s4, s5, s6 = st.columns(6)
        s1.metric("Mean", f"{stats['mean']:.2f}")
        s2.metric("Variance", f"{stats['variance']:.2f}")
        s3.metric("Std Dev", f"{stats['std_dev']:.2f}")
        s4.metric("Median", f"{stats['median']:.1f}")
        s5.metric("SNR (μ/σ)", f"{stats['snr']:.2f}")
        s6.metric("Entropy", f"{stats['entropy']:.3f}")


# =============================================================================
# TAB 6: Clinical Morphological Engine
# =============================================================================
with tab_morph:
    st.markdown("#### Binary Thresholding (Manual & Auto-Otsu) & Morphological Operations")
    st.markdown(
        '<p class="section-caption">Segment anatomical structures with global or automatic Otsu thresholding, design Square/Cross/Disk structuring elements, and apply morphological operators.</p>',
        unsafe_allow_html=True,
    )

    m_ctrl, m_view = st.columns([1, 2.5], gap="large")
    with m_ctrl:
        st.markdown("**1. Binarization**")
        otsu_t, otsu_bin = otsu_threshold(current_img)
        thresh_mode = st.radio("Thresholding Mode", options=["Manual Threshold", f"Auto Otsu (T* = {otsu_t})"])
        if thresh_mode == "Manual Threshold":
            thresh_val = st.slider("Threshold (0–255)", min_value=0, max_value=255, value=int(otsu_t))
            bin_img = threshold_image(current_img, thresh_val)
            bin_label = f"Threshold (T={thresh_val})"
        else:
            bin_img = otsu_bin
            bin_label = f"Otsu Threshold (T*={otsu_t})"

        if st.button("Apply Binarization to Pipeline", use_container_width=True):
            pipeline.push(bin_img, bin_label)
            st.rerun()

        st.divider()
        st.markdown("**2. Structuring Element & Operator**")
        se_shape = st.selectbox("SE Shape", options=["disk", "square", "cross"])
        se_size = st.select_slider("SE Size", options=[3, 5, 7, 9, 11], value=5)
        se = build_structuring_element(se_size, shape=se_shape)

        morph_op = st.selectbox(
            "Morphological Operator",
            options=[
                "Opening (Erode → Dilate)",
                "Closing (Dilate → Erode)",
                "Erosion",
                "Dilation",
                "Morphological Gradient (Boundary)",
                "White Top-Hat",
                "Black-Hat",
            ],
        )

        # Apply on binary preview (or current image if already binary)
        is_already_binary = set(np.unique(current_img).tolist()).issubset({0, 255})
        morph_input = current_img if is_already_binary else bin_img

        op_map = {
            "Opening (Erode → Dilate)": (opening, "Opening"),
            "Closing (Dilate → Erode)": (closing, "Closing"),
            "Erosion": (erode, "Erosion"),
            "Dilation": (dilate, "Dilation"),
            "Morphological Gradient (Boundary)": (morphological_gradient, "Morph Gradient"),
            "White Top-Hat": (top_hat, "Top-Hat"),
            "Black-Hat": (black_hat, "Black-Hat"),
        }
        fn, short_name = op_map[morph_op]
        morph_preview = fn(morph_input, se)
        morph_desc = f"{short_name} ({se_shape} {se_size}×{se_size})"

        if st.button("✅ Apply Morphology to Pipeline", type="primary", use_container_width=True):
            pipeline.push(morph_preview, morph_desc)
            st.rerun()

        fig_se = _plot_kernel_heatmap(se.astype(np.float64), f"SE: {se_shape} ({se_size}×{se_size})")
        st.pyplot(fig_se, use_container_width=True)
        plt.close(fig_se)

    with m_view:
        mv1, mv2 = st.columns(2)
        with mv1:
            st.image(
                morph_input,
                caption="Binary Input" + (" (Current)" if is_already_binary else f" ({bin_label})"),
                use_container_width=True,
            )
        with mv2:
            st.image(
                morph_preview,
                caption=f"Preview: {morph_desc}",
                use_container_width=True,
            )

        fg_in = float((morph_input > 0).mean() * 100.0)
        fg_out = float((morph_preview > 0).mean() * 100.0)
        mm1, mm2 = st.columns(2)
        mm1.metric("Input Foreground Area", f"{fg_in:.2f}%")
        mm2.metric("Output Foreground Area", f"{fg_out:.2f}%", delta=f"{fg_out - fg_in:+.2f}%")
