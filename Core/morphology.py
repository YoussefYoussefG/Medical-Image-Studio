import numpy as np
from .histogram import compute_histogram


def threshold_image(image, threshold_value):
    """
    Applies global thresholding to convert a grayscale image into a binary mask.
    Pixels >= threshold become 255 (foreground), below become 0 (background).
    """
    binary = np.zeros_like(image, dtype=np.uint8)
    binary[image >= threshold_value] = 255
    return binary


def otsu_threshold(image):
    """
    Computes Otsu's optimal global threshold from scratch by maximizing
    between-class variance sigma_B^2(t) over the 256-bin intensity histogram.
    Returns (best_threshold: int, binary_image: np.ndarray).
    """
    hist = compute_histogram(image).astype(np.float64)
    total = float(hist.sum())
    if total == 0.0:
        return 0, np.zeros_like(image, dtype=np.uint8)

    prob = hist / total
    levels = np.arange(256, dtype=np.float64)

    omega = np.cumsum(prob)
    mu = np.cumsum(prob * levels)
    mu_total = mu[-1]

    denom = omega * (1.0 - omega)
    with np.errstate(divide='ignore', invalid='ignore'):
        between_var = np.where(denom > 1e-12, ((mu_total * omega - mu) ** 2) / denom, 0.0)

    max_var = float(between_var.max())
    if max_var <= 0.0:
        return 0, np.zeros_like(image, dtype=np.uint8)
    # Plateau midpoint + 1 because omega[t] groups intensities <= t as background
    best_indices = np.flatnonzero(np.isclose(between_var, max_var, rtol=1e-12, atol=1e-12))
    best_t = min(255, int(round(float(best_indices.mean()))) + 1)
    return best_t, threshold_image(image, best_t)


def build_structuring_element(size, shape='square'):
    """
    Constructs a binary Structuring Element (SE) of the given size and shape.
    Supported shapes: 'square', 'cross', and 'disk'.
    """
    size = int(size)
    if size < 1:
        size = 3
    if size % 2 == 0:
        size += 1

    se = np.zeros((size, size), dtype=np.uint8)
    center = size // 2

    if shape == 'square':
        se[:] = 1
    elif shape == 'cross':
        se[center, :] = 1
        se[:, center] = 1
    elif shape == 'disk':
        yy, xx = np.ogrid[:size, :size]
        dist_sq = (yy - center) ** 2 + (xx - center) ** 2
        se[dist_sq <= center ** 2] = 1
    else:
        se[:] = 1

    return se


def erode(binary_image, se):
    """Performs binary Erosion from scratch using vectorized stride windows."""
    img = (binary_image > 0).astype(np.uint8)
    se_mask = (se > 0).astype(np.uint8)
    se_count = int(se_mask.sum())
    if se_count == 0:
        return (img * 255).astype(np.uint8)

    k_h, k_w = se_mask.shape
    half_h, half_w = k_h // 2, k_w // 2
    rows, cols = img.shape

    padded = np.zeros((rows + 2 * half_h, cols + 2 * half_w), dtype=np.uint8)
    padded[half_h:half_h + rows, half_w:half_w + cols] = img

    win_shape = (rows, cols, k_h, k_w)
    win_strides = (padded.strides[0], padded.strides[1],
                   padded.strides[0], padded.strides[1])
    windows = np.lib.stride_tricks.as_strided(padded, shape=win_shape, strides=win_strides)

    matched = (windows * se_mask).reshape(rows, cols, -1).sum(axis=2)

    result = np.zeros((rows, cols), dtype=np.uint8)
    result[matched >= se_count] = 255
    return result


def dilate(binary_image, se):
    """Performs binary Dilation from scratch using vectorized stride windows."""
    img = (binary_image > 0).astype(np.uint8)
    se_mask = (se > 0).astype(np.uint8)
    k_h, k_w = se_mask.shape
    half_h, half_w = k_h // 2, k_w // 2
    rows, cols = img.shape

    padded = np.zeros((rows + 2 * half_h, cols + 2 * half_w), dtype=np.uint8)
    padded[half_h:half_h + rows, half_w:half_w + cols] = img

    win_shape = (rows, cols, k_h, k_w)
    win_strides = (padded.strides[0], padded.strides[1],
                   padded.strides[0], padded.strides[1])
    windows = np.lib.stride_tricks.as_strided(padded, shape=win_shape, strides=win_strides)

    overlap = (windows * se_mask).reshape(rows, cols, -1).sum(axis=2)

    result = np.zeros((rows, cols), dtype=np.uint8)
    result[overlap > 0] = 255
    return result


def opening(binary_image, se):
    """Morphological Opening = Erosion followed by Dilation."""
    return dilate(erode(binary_image, se), se)


def closing(binary_image, se):
    """Morphological Closing = Dilation followed by Erosion."""
    return erode(dilate(binary_image, se), se)


def morphological_gradient(binary_image, se):
    """Morphological Gradient = Dilation - Erosion (extracts structure boundaries)."""
    d = dilate(binary_image, se).astype(np.int16)
    e = erode(binary_image, se).astype(np.int16)
    return np.clip(d - e, 0, 255).astype(np.uint8)


def top_hat(binary_image, se):
    """White Top-Hat = Image - Opening (isolates bright features smaller than SE)."""
    src = (binary_image > 0).astype(np.int16) * 255
    opened = opening(binary_image, se).astype(np.int16)
    return np.clip(src - opened, 0, 255).astype(np.uint8)


def black_hat(binary_image, se):
    """Black-Hat = Closing - Image (isolates dark holes smaller than SE)."""
    src = (binary_image > 0).astype(np.int16) * 255
    closed = closing(binary_image, se).astype(np.int16)
    return np.clip(closed - src, 0, 255).astype(np.uint8)
