import numpy as np


def compute_histogram(image):
    """
    Computes a 256-bin discrete mathematical histogram from a grayscale image natively.
    """
    return np.bincount(image.ravel(), minlength=256).astype(np.int64)


def _build_cdf(hist_array):
    """Calculates the Cumulative Distribution Function array."""
    return np.cumsum(hist_array).astype(np.float64)


def _equalize_single_block(block):
    """
    Applies histogram equalization logic securely onto an isolated spatial block.
    Resolves scaling based on block constraints avoiding division by zeroes.
    """
    h, w = block.shape
    total_pixels = h * w
    if total_pixels == 0:
        return block.copy()

    hist = compute_histogram(block)
    cdf = _build_cdf(hist)

    cdf_min = 0.0
    for val in cdf:
        if val > 0:
            cdf_min = val
            break

    mapping = np.zeros(256, dtype=np.uint8)
    denominator = total_pixels - cdf_min
    if denominator <= 0:
        return block.copy()

    scaled = ((cdf - cdf_min) / denominator) * 255.0
    mapping = np.clip(np.round(scaled), 0, 255).astype(np.uint8)

    equalized = mapping[block]

    return equalized


def local_histogram_equalization(image, block_size=8):
    """
    Executes Local Histogram Equalization with Overlapping Sliding Windows mapping smoothing
    (Adaptive/Contrast Adaptive Interpolation approach).
    This eliminates the harsh block border boundaries (checkerboard artifact).
    """
    rows, cols = image.shape
    
    # Pad image to handle borders
    pad = block_size // 2
    padded_img = np.pad(image, pad, mode='reflect')
    
    result = np.zeros_like(image, dtype=np.float64)
    weight_sum = np.zeros_like(image, dtype=np.float64)
    
    # Sliding window step (overlapping blocks). 
    # Using a step size smaller than the block size creates the smooth overlap blending.
    step = max(block_size // 4, 1) 
    
    for start_r in range(0, rows, step):
        for start_c in range(0, cols, step):
            # Coordinates in the padded image
            pr = start_r + pad
            pc = start_c + pad
            
            # The block surrounding the current pixel
            tile = padded_img[pr - pad : pr + pad + (block_size%2), 
                              pc - pad : pc + pad + (block_size%2)]
            
            # Boundaries in the original image space
            end_r = min(start_r + block_size, rows)
            end_c = min(start_c + block_size, cols)
            
            # Calculate equalization for this localized window
            h, w = tile.shape
            hist = compute_histogram(tile)
            cdf = _build_cdf(hist)
            
            cdf_min = np.min(cdf[cdf > 0]) if np.any(cdf > 0) else 0
            denom = (h * w) - cdf_min
            
            if denom > 0:
                mapping = np.clip(np.round(((cdf - cdf_min) / denom) * 255.0), 0, 255)
                # Map the subset of the original image inside this block
                sub_img = image[start_r:end_r, start_c:end_c]
                eq_sub = mapping[sub_img]
                
                # Accumulate the results (blending)
                result[start_r:end_r, start_c:end_c] += eq_sub
                weight_sum[start_r:end_r, start_c:end_c] += 1
                
    # Average overlapping mappings
    valid = weight_sum > 0
    result[valid] = result[valid] / weight_sum[valid]
    
    return np.clip(result, 0, 255).astype(np.uint8)
