import numpy as np
from .convolution import apply_convolution


def _validate_kernel_size(dimension):
    dim = int(dimension)
    if dim < 1 or dim % 2 == 0:
        raise ValueError(f"Kernel dimension must be a positive odd integer, got {dimension}.")
    return dim


def build_average_kernel(dimension):
    """Generates an NxN average smoothing kernel."""
    dim = _validate_kernel_size(dimension)
    total_cells = dim * dim
    return np.ones((dim, dim), dtype=np.float64) / total_cells


def build_gaussian_kernel(dimension, variance):
    """
    Generates an NxN Gaussian smoothing kernel based on the specified variance (sigma^2).
    Calculates weights using the standard 2D Gaussian equation and normalizes them.
    """
    dim = _validate_kernel_size(dimension)
    var = float(variance)
    if var <= 0.0:
        raise ValueError(f"Gaussian variance must be > 0, got {variance}.")

    center = dim // 2
    coords = np.arange(dim, dtype=np.float64) - center
    yy, xx = np.meshgrid(coords, coords, indexing='ij')
    dist_sq = yy ** 2 + xx ** 2
    grid = np.exp(-dist_sq / (2.0 * var)) / (2.0 * np.pi * var)
    grid /= grid.sum()
    return grid


def build_sobel_kernels():
    horizontal = np.array([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]], dtype=np.float64)
    vertical = np.array([[-1, -2, -1],
                         [0,  0,  0],
                         [1,  2,  1]], dtype=np.float64)
    return horizontal, vertical


def build_prewitt_kernels():
    horizontal = np.array([[-1, 0, 1],
                           [-1, 0, 1],
                           [-1, 0, 1]], dtype=np.float64)
    vertical = np.array([[-1, -1, -1],
                         [0,  0,  0],
                         [1,  1,  1]], dtype=np.float64)
    return horizontal, vertical


def build_laplacian_kernel(connectivity=4):
    """Builds a 3x3 4-connected or 8-connected Laplacian sharpening/edge kernel."""
    if connectivity == 8:
        return np.array([[-1, -1, -1],
                         [-1,  8, -1],
                         [-1, -1, -1]], dtype=np.float64)
    return np.array([[0, -1,  0],
                     [-1, 4, -1],
                     [0, -1,  0]], dtype=np.float64)


def apply_smoothing(image, kernel):
    """
    Applies a smoothing convolutional filter (e.g., Average or Gaussian) on the image.
    Uses 'reflect' padding to smoothly handle image borders.
    """
    smoothed = apply_convolution(image, kernel, pad_mode='reflect')
    return np.clip(np.round(smoothed), 0, 255).astype(np.uint8)


def apply_edge_detection(image, operator='sobel'):
    """
    Applies edge detection using Sobel or Prewitt operators.
    Returns three variations: horizontal edges, vertical edges, and combined magnitude.
    """
    if operator == 'sobel':
        mask_h, mask_v = build_sobel_kernels()
    elif operator == 'prewitt':
        mask_h, mask_v = build_prewitt_kernels()
    else:
        raise ValueError(f"Unknown operator: {operator}")

    edges_h = apply_convolution(image.astype(np.float64), mask_h, pad_mode='reflect')
    edges_v = apply_convolution(image.astype(np.float64), mask_v, pad_mode='reflect')

    combined_magnitude = np.sqrt(edges_h ** 2 + edges_v ** 2)

    edges_h_norm = np.clip(np.abs(edges_h), 0, 255).astype(np.uint8)
    edges_v_norm = np.clip(np.abs(edges_v), 0, 255).astype(np.uint8)
    max_mag = float(combined_magnitude.max())
    if max_mag > 0:
        combined_norm = np.clip(np.round(combined_magnitude / max_mag * 255.0), 0, 255).astype(np.uint8)
    else:
        combined_norm = np.zeros_like(image, dtype=np.uint8)

    return edges_h_norm, edges_v_norm, combined_norm


def apply_laplacian(image, connectivity=4, sharpen=False, alpha=0.5):
    """
    Applies a Laplacian operator. When sharpen=True, returns image + alpha * laplacian.
    """
    kernel = build_laplacian_kernel(connectivity=connectivity)
    lap = apply_convolution(image.astype(np.float64), kernel, pad_mode='reflect')
    if sharpen:
        sharpened = image.astype(np.float64) + float(alpha) * lap
        return np.clip(np.round(sharpened), 0, 255).astype(np.uint8)
    abs_lap = np.abs(lap)
    if abs_lap.max() > 0:
        abs_lap = abs_lap / abs_lap.max() * 255.0
    return np.clip(np.round(abs_lap), 0, 255).astype(np.uint8)


def apply_unsharp_mask(image, kernel_size=5, variance=1.5, amount=1.0):
    """
    Sharpens anatomical edges via Unsharp Masking:
    output = original + amount * (original - GaussianBlur(original)).
    """
    kernel = build_gaussian_kernel(kernel_size, variance)
    blurred = apply_convolution(image.astype(np.float64), kernel, pad_mode='reflect')
    detail = image.astype(np.float64) - blurred
    sharpened = image.astype(np.float64) + float(amount) * detail
    return np.clip(np.round(sharpened), 0, 255).astype(np.uint8)


def apply_median_filter(image, window_size):
    """
    Applies a non-linear median filter from scratch natively.
    Utilizes numpy stride configuration to compute moving windows and finds
    the median pixel rapidly, without nested loops.
    """
    win = _validate_kernel_size(window_size)
    if win == 1:
        return image.copy()

    half = win // 2
    rows, cols = image.shape

    extended = np.zeros((rows + 2 * half, cols + 2 * half), dtype=image.dtype)
    extended[half:half + rows, half:half + cols] = image

    for r in range(half):
        extended[r, half:half + cols] = image[0, :]
        extended[half + rows + r, half:half + cols] = image[-1, :]
    for c in range(half):
        extended[:, c] = extended[:, half]
        extended[:, half + cols + c] = extended[:, half + cols - 1]

    shape = (rows, cols, win, win)
    strides = (extended.strides[0], extended.strides[1], extended.strides[0], extended.strides[1])
    windows = np.lib.stride_tricks.as_strided(extended, shape=shape, strides=strides)

    windows_flat = windows.reshape(rows, cols, -1)
    windows_sorted = np.sort(windows_flat, axis=-1)
    return windows_sorted[:, :, (win * win) // 2].copy()
