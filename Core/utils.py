import numpy as np


def clamp_array(arr, low=0, high=255):
    return np.clip(arr, low, high).astype(np.uint8)


def normalize_to_uint8(arr):
    if arr.max() == arr.min():
        return np.zeros_like(arr, dtype=np.uint8)
    scaled = (arr - arr.min()) / (arr.max() - arr.min()) * 255.0
    return scaled.astype(np.uint8)
