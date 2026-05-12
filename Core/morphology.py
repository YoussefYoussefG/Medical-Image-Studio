import numpy as np


def threshold_image(image, threshold_value):
    """
    Applies global thresholding to convert a grayscale image into a binary mask.
    Pixels >= threshold become 255 (white/foreground), below become 0 (black/background).
    """
    binary = np.zeros_like(image, dtype=np.uint8)
    binary[image >= threshold_value] = 255
    return binary


def build_structuring_element(size, shape='square'):
    """
    Constructs a binary Structuring Element (SE) of the given size and shape.
    Supported shapes: 'square' (filled NxN block) and 'cross' (plus-sign pattern).

    Args:
        size: Odd integer specifying the SE dimensions (e.g., 3, 5, 7).
        shape: 'square' or 'cross'.
    """
    if size < 1:
        size = 3
    if size % 2 == 0:
        size += 1

    se = np.zeros((size, size), dtype=np.uint8)

    if shape == 'square':
        se[:] = 1
    elif shape == 'cross':
        center = size // 2
        se[center, :] = 1
        se[:, center] = 1
    else:
        se[:] = 1

    return se


def erode(binary_image, se):
    """
    Performs binary Erosion from scratch using spatial scanning.
    A foreground pixel survives only if ALL pixels under the SE footprint
    are also foreground. Uses stride_tricks for vectorized window extraction.

    This shrinks white regions and removes small isolated noise dots.
    """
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

    se_count = se_mask.sum()

    matched = (windows * se_mask).reshape(rows, cols, -1).sum(axis=2)

    result = np.zeros((rows, cols), dtype=np.uint8)
    result[matched >= se_count] = 255

    return result


def dilate(binary_image, se):
    """
    Performs binary Dilation from scratch using spatial scanning.
    A background pixel becomes foreground if ANY pixel under the SE footprint
    is foreground. Uses stride_tricks for vectorized window extraction.

    This expands white regions and fills small gaps.
    """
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
    """
    Morphological Opening = Erosion followed by Dilation.
    Removes small noise objects while preserving larger structures.
    """
    return dilate(erode(binary_image, se), se)


def closing(binary_image, se):
    """
    Morphological Closing = Dilation followed by Erosion.
    Fills small holes and gaps inside foreground structures.
    """
    return erode(dilate(binary_image, se), se)
