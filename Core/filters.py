import numpy as np
from .convolution import apply_convolution


def build_average_kernel(dimension):
    """Generates an NxN average smoothing kernel."""
    total_cells = dimension * dimension
    return np.ones((dimension, dimension), dtype=np.float64) / total_cells


def build_gaussian_kernel(dimension, variance):
    """
    Generates an NxN Gaussian smoothing kernel based on the specified variance.
    Calculates weights using the standard 2D Gaussian equation and normalizes them.
    """
    center = dimension // 2
    grid = np.zeros((dimension, dimension), dtype=np.float64)
    coefficient = 1.0 / (2.0 * np.pi * variance)

    for m in range(dimension):
        for n in range(dimension):
            dist_sq = (m - center) ** 2 + (n - center) ** 2
            grid[m, n] = coefficient * np.exp(-dist_sq / (2.0 * variance))

    grid = grid / grid.sum()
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


def apply_smoothing(image, kernel):
    """
    Applies a smoothing convolutional filter (e.g., Average or Gaussian) on the image.
    Uses 'reflect' padding to smoothly handle image borders.
    """
    smoothed = apply_convolution(image, kernel, pad_mode='reflect')
    return np.clip(smoothed, 0, 255).astype(np.uint8)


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
    combined_norm = np.clip(combined_magnitude / combined_magnitude.max() * 255, 0, 255).astype(np.uint8) if combined_magnitude.max() > 0 else np.zeros_like(image, dtype=np.uint8)

    return edges_h_norm, edges_v_norm, combined_norm


def apply_median_filter(image, window_size):
    """
    Applies a non-linear median filter from scratch natively.
    Utilizes numpy stride configuration to compute moving windows and finds
    the median pixel rapidly, without nested loops.
    """
    half = window_size // 2
    rows, cols = image.shape

    extended = np.zeros((rows + 2 * half, cols + 2 * half), dtype=image.dtype)
    extended[half:half + rows, half:half + cols] = image

    for r in range(half):
        extended[r, half:half + cols] = image[0, :]
        extended[half + rows + r, half:half + cols] = image[-1, :]
    for c in range(half):
        extended[:, c] = extended[:, half]
        extended[:, half + cols + c] = extended[:, half + cols - 1]

    shape = (rows, cols, window_size, window_size)
    strides = (extended.strides[0], extended.strides[1], extended.strides[0], extended.strides[1])
    windows = np.lib.stride_tricks.as_strided(extended, shape=shape, strides=strides)

    # Sort each window and take the middle element
    windows_flat = windows.reshape(rows, cols, -1)
    windows_sorted = np.sort(windows_flat, axis=-1)
    
    filtered = windows_sorted[:, :, window_size * window_size // 2]

    return filtered
