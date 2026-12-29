import numpy as np


def clamp_array(arr, low=0, high=255):
    return np.clip(arr, low, high).astype(np.uint8)


def normalize_to_uint8(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (arr - lo) / (hi - lo) * 255.0
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def apply_window_level(image, window_width, window_center):
    """
    Applies clinical Window Width (WW) and Window Level / Center (WL)
    intensity mapping to an 8-bit grayscale image.
    """
    arr = np.asarray(image, dtype=np.float64)
    ww = max(float(window_width), 1.0)
    wl = float(window_center)
    low = wl - ww / 2.0
    high = wl + ww / 2.0
    mapped = (arr - low) / (high - low) * 255.0
    return np.clip(np.round(mapped), 0, 255).astype(np.uint8)
