import numpy as np
from .histogram import compute_histogram


def compute_roi_statistics(image, x1, y1, x2, y2):
    """
    Extracts a rectangular Region of Interest from the image and computes
    local statistics entirely from scratch (no np.mean or np.var).

    Args:
        image: 2D numpy array (grayscale).
        x1, y1: Top-left corner of the ROI (column, row).
        x2, y2: Bottom-right corner of the ROI (column, row).

    Returns:
        dict with keys: 'roi_pixels', 'histogram', 'mean', 'variance',
                        'min_val', 'max_val', 'pixel_count'.
    """
    r_start = max(0, min(y1, y2))
    r_end = max(y1, y2)
    c_start = max(0, min(x1, x2))
    c_end = max(x1, x2)

    roi = image[r_start:r_end, c_start:c_end]

    if roi.size == 0:
        return {
            'roi_pixels': roi,
            'histogram': np.zeros(256, dtype=np.int64),
            'mean': 0.0,
            'variance': 0.0,
            'min_val': 0,
            'max_val': 0,
            'pixel_count': 0,
        }

    hist = compute_histogram(roi)

    total_pixels = roi.size
    flat = roi.ravel().astype(np.float64)

    pixel_sum = 0.0
    for val in flat:
        pixel_sum += val
    mean_val = pixel_sum / total_pixels

    sq_diff_sum = 0.0
    for val in flat:
        sq_diff_sum += (val - mean_val) ** 2
    variance_val = sq_diff_sum / total_pixels

    return {
        'roi_pixels': roi,
        'histogram': hist,
        'mean': round(mean_val, 4),
        'variance': round(variance_val, 4),
        'min_val': int(roi.min()),
        'max_val': int(roi.max()),
        'pixel_count': total_pixels,
    }
