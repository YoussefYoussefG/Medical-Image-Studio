import numpy as np


def _validate_factor(factor):
    f = float(factor)
    if f <= 0.0:
        raise ValueError(f"Zoom factor must be > 0, got {factor}.")
    return f


def zoom_nearest_neighbor(image, factor):
    """
    Applies explicit array indices resizing using Nearest Neighbor evaluation natively.
    """
    f = _validate_factor(factor)
    src_h, src_w = image.shape
    dst_h = max(1, int(round(src_h * f)))
    dst_w = max(1, int(round(src_w * f)))

    row_indices = np.arange(dst_h)
    col_indices = np.arange(dst_w)

    src_rows = np.clip((row_indices / f).astype(np.intp), 0, src_h - 1)
    src_cols = np.clip((col_indices / f).astype(np.intp), 0, src_w - 1)

    return image[np.ix_(src_rows, src_cols)].copy()


def zoom_bilinear(image, factor):
    """
    Interpolates spatial grid intensities applying continuous Bilinear formulas
    from scratch using surrounding fraction evaluations.
    """
    f = _validate_factor(factor)
    src_h, src_w = image.shape
    dst_h = max(1, int(round(src_h * f)))
    dst_w = max(1, int(round(src_w * f)))

    src_float = image.astype(np.float64)

    mapped_rows = np.arange(dst_h, dtype=np.float64) / f
    mapped_cols = np.arange(dst_w, dtype=np.float64) / f

    r_floor = np.floor(mapped_rows).astype(np.intp)
    c_floor = np.floor(mapped_cols).astype(np.intp)

    r_low = np.clip(r_floor, 0, src_h - 1)
    c_low = np.clip(c_floor, 0, src_w - 1)
    r_high = np.clip(r_floor + 1, 0, src_h - 1)
    c_high = np.clip(c_floor + 1, 0, src_w - 1)

    frac_r = np.clip(mapped_rows - r_floor, 0.0, 1.0).reshape(-1, 1)
    frac_c = np.clip(mapped_cols - c_floor, 0.0, 1.0).reshape(1, -1)

    top_left = src_float[np.ix_(r_low, c_low)]
    top_right = src_float[np.ix_(r_low, c_high)]
    bot_left = src_float[np.ix_(r_high, c_low)]
    bot_right = src_float[np.ix_(r_high, c_high)]

    top_interp = top_left * (1.0 - frac_c) + top_right * frac_c
    bot_interp = bot_left * (1.0 - frac_c) + bot_right * frac_c
    result = top_interp * (1.0 - frac_r) + bot_interp * frac_r

    return np.clip(np.round(result), 0, 255).astype(np.uint8)


def zoom_image(image, factor, method='nearest'):
    if method == 'nearest':
        return zoom_nearest_neighbor(image, factor)
    elif method == 'bilinear':
        return zoom_bilinear(image, factor)
    else:
        raise ValueError(f"Unsupported interpolation method: {method}")
