import numpy as np


def _pad_array(source, extra_h, extra_w, strategy='constant'):
    """
    Pads a 2D numpy array with a specified amount of extra rows and columns.

    Args:
        source: The original 2D numpy array.
        extra_h: The number of extra rows to add on top and bottom.
        extra_w: The number of extra columns to add on left and right.
        strategy: Padding strategy ('constant', 'reflect', or 'replicate').
    """
    src_h, src_w = source.shape
    out_h = src_h + 2 * extra_h
    out_w = src_w + 2 * extra_w
    padded = np.zeros((out_h, out_w), dtype=source.dtype)

    padded[extra_h:extra_h + src_h, extra_w:extra_w + src_w] = source

    if strategy == 'reflect':
        for r in range(extra_h):
            padded[extra_h - 1 - r, extra_w:extra_w + src_w] = source[min(r, src_h - 1), :]
            padded[extra_h + src_h + r, extra_w:extra_w + src_w] = source[max(src_h - 1 - r, 0), :]
        for c in range(extra_w):
            padded[:, extra_w - 1 - c] = padded[:, extra_w + min(c, src_w - 1)]
            padded[:, extra_w + src_w + c] = padded[:, extra_w + max(src_w - 1 - c, 0)]
    elif strategy == 'replicate':
        for r in range(extra_h):
            padded[r, extra_w:extra_w + src_w] = source[0, :]
            padded[extra_h + src_h + r, extra_w:extra_w + src_w] = source[-1, :]
        for c in range(extra_w):
            padded[:, c] = padded[:, extra_w]
            padded[:, extra_w + src_w + c] = padded[:, extra_w + src_w - 1]
    elif strategy != 'constant':
        raise ValueError(f"Unsupported padding strategy: {strategy}")

    return padded


def apply_convolution(image, kernel, pad_mode='constant'):
    """
    Applies a 2D convolution operation natively from scratch using numpy stride tricks.

    Args:
        image: 2D numpy array representing the input image.
        kernel: 2D numpy array representing the convolution kernel.
        pad_mode: The padding mode strategy ('constant', 'reflect', 'replicate').
    """
    image = np.asarray(image)
    kernel = np.asarray(kernel, dtype=np.float64)
    if image.ndim != 2 or kernel.ndim != 2:
        raise ValueError("apply_convolution expects 2D image and 2D kernel arrays.")

    flipped_kernel = kernel[::-1, ::-1].copy()

    img_h, img_w = image.shape
    k_h, k_w = flipped_kernel.shape

    half_h = k_h // 2
    half_w = k_w // 2

    work_image = _pad_array(image.astype(np.float64), half_h, half_w, strategy=pad_mode)

    shape = (img_h, img_w, k_h, k_w)
    strides = (work_image.strides[0], work_image.strides[1], work_image.strides[0], work_image.strides[1])
    windows = np.lib.stride_tricks.as_strided(work_image, shape=shape, strides=strides)

    result = np.tensordot(windows, flipped_kernel, axes=((2, 3), (0, 1)))
    return result
