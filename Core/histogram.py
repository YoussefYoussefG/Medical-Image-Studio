import numpy as np


def compute_histogram(image):
    """
    Computes a 256-bin discrete mathematical histogram from a grayscale image natively.
    """
    arr = np.clip(image, 0, 255).astype(np.uint8)
    return np.bincount(arr.ravel(), minlength=256).astype(np.int64)


def _build_cdf(hist_array):
    """Calculates the Cumulative Distribution Function array."""
    return np.cumsum(hist_array).astype(np.float64)


def _clip_and_redistribute(hist, clip_limit):
    """
    Clips histogram bins above clip_limit and redistributes the excess
    uniformly across all 256 bins (CLAHE-style contrast limiting).
    """
    clipped = hist.astype(np.float64).copy()
    excess = np.maximum(clipped - clip_limit, 0.0).sum()
    if excess <= 0.0:
        return clipped
    clipped = np.minimum(clipped, clip_limit)
    clipped += excess / 256.0
    return clipped


def _equalize_single_block(block, clip_limit=None):
    """
    Applies histogram equalization logic securely onto an isolated spatial block.
    Resolves scaling based on block constraints avoiding division by zero.
    """
    h, w = block.shape
    total_pixels = h * w
    if total_pixels == 0:
        return block.copy()

    hist = compute_histogram(block).astype(np.float64)
    if clip_limit is not None and clip_limit > 0:
        limit = max(1.0, float(clip_limit) * (total_pixels / 256.0))
        hist = _clip_and_redistribute(hist, limit)

    cdf = _build_cdf(hist)
    nonzero = cdf[cdf > 0]
    if nonzero.size == 0:
        return block.copy()

    cdf_min = float(nonzero[0])
    denominator = float(cdf[-1]) - cdf_min
    if denominator <= 0.0:
        return block.copy()

    scaled = ((cdf - cdf_min) / denominator) * 255.0
    mapping = np.clip(np.round(scaled), 0, 255).astype(np.uint8)
    return mapping[np.clip(block, 0, 255).astype(np.uint8)]


def global_histogram_equalization(image):
    """
    Performs global histogram equalization across the entire image.
    """
    return _equalize_single_block(image)


def local_histogram_equalization(image, block_size=8, clip_limit=None):
    """
    Executes Local Histogram Equalization with Overlapping Sliding Windows
    and smooth overlap blending (eliminating checkerboard block borders).

    Args:
        image: 2D grayscale uint8 numpy array.
        block_size: Local neighborhood tile size (>= 2).
        clip_limit: Optional CLAHE-style contrast clip multiplier (e.g. 2.0-4.0).
    """
    img = np.clip(image, 0, 255).astype(np.uint8)
    rows, cols = img.shape
    blk = max(2, int(block_size))

    pad = blk // 2
    padded_img = np.pad(img, pad, mode='reflect')

    result = np.zeros((rows, cols), dtype=np.float64)
    weight_sum = np.zeros((rows, cols), dtype=np.float64)

    step = max(blk // 4, 1)

    for start_r in range(0, rows, step):
        end_r = min(start_r + blk, rows)
        center_r = (start_r + end_r) // 2
        pr_start = center_r
        pr_end = center_r + blk

        for start_c in range(0, cols, step):
            end_c = min(start_c + blk, cols)
            center_c = (start_c + end_c) // 2
            pc_start = center_c
            pc_end = center_c + blk

            tile = padded_img[pr_start:pr_end, pc_start:pc_end]
            total_pixels = tile.size
            if total_pixels == 0:
                continue

            hist = compute_histogram(tile).astype(np.float64)
            if clip_limit is not None and clip_limit > 0:
                limit = max(1.0, float(clip_limit) * (total_pixels / 256.0))
                hist = _clip_and_redistribute(hist, limit)

            cdf = _build_cdf(hist)
            nonzero = cdf[cdf > 0]
            cdf_min = float(nonzero[0]) if nonzero.size > 0 else 0.0
            denom = float(cdf[-1]) - cdf_min

            sub_img = img[start_r:end_r, start_c:end_c]
            if denom > 0.0:
                mapping = np.clip(np.round(((cdf - cdf_min) / denom) * 255.0), 0, 255)
                eq_sub = mapping[sub_img]
            else:
                # Flat uniform region: preserve original intensity instead of zeroing out
                eq_sub = sub_img.astype(np.float64)

            result[start_r:end_r, start_c:end_c] += eq_sub
            weight_sum[start_r:end_r, start_c:end_c] += 1.0

    valid = weight_sum > 0
    output = img.astype(np.float64)
    output[valid] = result[valid] / weight_sum[valid]
    return np.clip(np.round(output), 0, 255).astype(np.uint8)


def contrast_stretch(image, low_percentile=2.0, high_percentile=98.0):
    """
    Linearly stretches image intensity between the specified low and high percentiles.
    """
    arr = np.asarray(image, dtype=np.float64)
    lo = float(np.percentile(arr, low_percentile))
    hi = float(np.percentile(arr, high_percentile))
    if hi <= lo:
        return np.clip(arr, 0, 255).astype(np.uint8)
    stretched = (arr - lo) / (hi - lo) * 255.0
    return np.clip(np.round(stretched), 0, 255).astype(np.uint8)


def gamma_correction(image, gamma=1.0):
    """
    Applies power-law (gamma) intensity transformation: s = 255 * (r / 255)^gamma.
    """
    g = float(gamma)
    if g <= 0.0:
        raise ValueError(f"Gamma must be > 0, got {gamma}.")
    lut = np.clip(np.round(((np.arange(256, dtype=np.float64) / 255.0) ** g) * 255.0), 0, 255).astype(np.uint8)
    return lut[np.clip(image, 0, 255).astype(np.uint8)]
