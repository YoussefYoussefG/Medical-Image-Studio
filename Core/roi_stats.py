import numpy as np
from .histogram import compute_histogram


def compute_roi_statistics(image, x1, y1, x2, y2):
    """
    Extracts a rectangular Region of Interest from the image and computes
    local statistics entirely from scratch using the 256-bin histogram
    (no np.mean or np.var).

    Args:
        image: 2D numpy array (grayscale uint8).
        x1, y1: First corner of the ROI (column, row).
        x2, y2: Opposite corner of the ROI (column, row).
    """
    rows, cols = image.shape
    r_start = max(0, min(int(y1), int(y2)))
    r_end = min(rows, max(int(y1), int(y2)))
    c_start = max(0, min(int(x1), int(x2)))
    c_end = min(cols, max(int(x1), int(x2)))

    roi = image[r_start:r_end, c_start:c_end]

    if roi.size == 0:
        return {
            'roi_pixels': roi,
            'histogram': np.zeros(256, dtype=np.int64),
            'mean': 0.0,
            'variance': 0.0,
            'std_dev': 0.0,
            'median': 0.0,
            'entropy': 0.0,
            'snr': 0.0,
            'min_val': 0,
            'max_val': 0,
            'pixel_count': 0,
        }

    hist = compute_histogram(roi)
    total_pixels = int(roi.size)
    levels = np.arange(256, dtype=np.float64)
    hist_f = hist.astype(np.float64)

    # Exact from-scratch mean and variance via intensity histogram
    mean_val = float((hist_f * levels).sum() / total_pixels)
    variance_val = float((hist_f * ((levels - mean_val) ** 2)).sum() / total_pixels)
    std_val = float(np.sqrt(max(variance_val, 0.0)))

    # Exact median via cumulative histogram
    cdf = np.cumsum(hist)
    half = total_pixels / 2.0
    median_idx = int(np.searchsorted(cdf, half))
    median_val = float(min(median_idx, 255))

    # Shannon entropy (bits)
    probs = hist_f / total_pixels
    nz = probs[probs > 0]
    entropy_val = float(-np.sum(nz * np.log2(nz))) if nz.size > 0 else 0.0

    # Signal-to-Noise Ratio (Mean / StdDev)
    snr_val = float(mean_val / std_val) if std_val > 1e-9 else 0.0

    return {
        'roi_pixels': roi,
        'histogram': hist,
        'mean': round(mean_val, 4),
        'variance': round(variance_val, 4),
        'std_dev': round(std_val, 4),
        'median': round(median_val, 4),
        'entropy': round(entropy_val, 4),
        'snr': round(snr_val, 4),
        'min_val': int(roi.min()),
        'max_val': int(roi.max()),
        'pixel_count': total_pixels,
    }
