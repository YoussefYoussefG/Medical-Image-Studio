import numpy as np


def compute_spectrum(image):
    """
    Transforms a spatial-domain grayscale image into its frequency-domain
    representation using the 2D Fast Fourier Transform.
    Returns the shifted complex spectrum (DC component centered).
    """
    f_transform = np.fft.fft2(image.astype(np.float64))
    shifted = np.fft.fftshift(f_transform)
    return shifted


def spectrum_to_display(spectrum):
    """
    Converts a complex frequency spectrum into a viewable 8-bit image
    by applying logarithmic scaling to compress the dynamic range.
    Formula: display = c * log(1 + |F(u,v)|), then normalized to [0, 255].
    """
    magnitude = np.abs(spectrum)
    log_scaled = np.log1p(magnitude)

    lo = float(log_scaled.min())
    hi = float(log_scaled.max())
    if hi <= lo:
        return np.zeros(log_scaled.shape, dtype=np.uint8)

    normalized = (log_scaled - lo) / (hi - lo)
    return np.clip(np.round(normalized * 255.0), 0, 255).astype(np.uint8)


def _distance_grid(rows, cols, center_r, center_c):
    """Builds a 2D Euclidean distance map from a given center point."""
    r_coords = np.arange(rows, dtype=np.float64).reshape(-1, 1) - float(center_r)
    c_coords = np.arange(cols, dtype=np.float64).reshape(1, -1) - float(center_c)
    return np.sqrt(r_coords ** 2 + c_coords ** 2)


def _ideal_notch_pair(shape, u, v, radius):
    """Ideal Notch Reject filter contribution for one point and its conjugate mirror."""
    rows, cols = shape
    center_r, center_c = rows // 2, cols // 2

    mirror_u = 2 * center_r - u
    mirror_v = 2 * center_c - v

    d1 = _distance_grid(rows, cols, u, v)
    d2 = _distance_grid(rows, cols, mirror_u, mirror_v)

    mask = np.ones(shape, dtype=np.float64)
    mask[d1 <= radius] = 0.0
    mask[d2 <= radius] = 0.0
    return mask


def _butterworth_notch_pair(shape, u, v, radius, order=2):
    """Butterworth Notch Reject filter contribution for one point and its conjugate mirror."""
    rows, cols = shape
    center_r, center_c = rows // 2, cols // 2

    mirror_u = 2 * center_r - u
    mirror_v = 2 * center_c - v

    d1 = _distance_grid(rows, cols, u, v)
    d2 = _distance_grid(rows, cols, mirror_u, mirror_v)

    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        ratio1 = np.where(d1 > 1e-10, radius / d1, np.inf)
        ratio2 = np.where(d2 > 1e-10, radius / d2, np.inf)
        term1 = np.where(np.isfinite(ratio1), 1.0 / (1.0 + np.power(ratio1, 2 * order)), 0.0)
        term2 = np.where(np.isfinite(ratio2), 1.0 / (1.0 + np.power(ratio2, 2 * order)), 0.0)

    return np.nan_to_num(term1 * term2, nan=0.0, posinf=1.0, neginf=0.0)


def _gaussian_notch_pair(shape, u, v, radius):
    """Gaussian Notch Reject filter contribution for one point and its conjugate mirror."""
    rows, cols = shape
    center_r, center_c = rows // 2, cols // 2

    mirror_u = 2 * center_r - u
    mirror_v = 2 * center_c - v

    d1 = _distance_grid(rows, cols, u, v)
    d2 = _distance_grid(rows, cols, mirror_u, mirror_v)

    safe_r2 = max(float(radius) ** 2, 1e-10)
    term1 = 1.0 - np.exp(-(d1 ** 2) / (2.0 * safe_r2))
    term2 = 1.0 - np.exp(-(d2 ** 2) / (2.0 * safe_r2))

    return term1 * term2


def build_notch_reject_mask(shape, center_points, radius, filter_type='ideal', order=2):
    """
    Constructs the complete Notch Reject filter mask by combining
    individual notch pairs for every coordinate (u, v).
    """
    combined_mask = np.ones(shape, dtype=np.float64)

    for (u, v) in center_points:
        if filter_type == 'ideal':
            pair_mask = _ideal_notch_pair(shape, u, v, radius)
        elif filter_type == 'butterworth':
            pair_mask = _butterworth_notch_pair(shape, u, v, radius, order)
        elif filter_type == 'gaussian':
            pair_mask = _gaussian_notch_pair(shape, u, v, radius)
        else:
            raise ValueError(f"Unknown notch filter type: {filter_type}")

        combined_mask *= pair_mask

    return combined_mask


def build_frequency_filter_mask(shape, cutoff, filter_type='butterworth', mode='lowpass', order=2):
    """
    Builds a radially symmetric Low-Pass or High-Pass frequency filter mask
    centered on the shifted FFT DC component.
    """
    rows, cols = shape
    d = _distance_grid(rows, cols, rows // 2, cols // 2)
    d0 = max(float(cutoff), 1e-6)

    if filter_type == 'ideal':
        lp = (d <= d0).astype(np.float64)
    elif filter_type == 'butterworth':
        with np.errstate(over='ignore', invalid='ignore'):
            lp = 1.0 / (1.0 + np.power(d / d0, 2 * order))
        lp = np.nan_to_num(lp, nan=0.0, posinf=0.0, neginf=0.0)
    elif filter_type == 'gaussian':
        lp = np.exp(-(d ** 2) / (2.0 * (d0 ** 2)))
    else:
        raise ValueError(f"Unknown frequency filter type: {filter_type}")

    if mode == 'lowpass':
        return lp
    elif mode == 'highpass':
        return 1.0 - lp
    else:
        raise ValueError(f"Unknown frequency filter mode: {mode}")


def detect_periodic_peaks(spectrum, num_peaks=3, exclude_dc_radius=14, min_separation=10):
    """
    Automatically detects the strongest non-DC periodic noise spikes in the
    centered FFT magnitude spectrum. Returns unique (u, v) coordinates
    (one per conjugate pair).
    """
    rows, cols = spectrum.shape
    center_r, center_c = rows // 2, cols // 2

    log_mag = np.log1p(np.abs(spectrum))
    d_dc = _distance_grid(rows, cols, center_r, center_c)

    # Suppress DC region and work on upper half-plane to avoid duplicate conjugate mirrors
    score = log_mag.copy()
    score[d_dc <= exclude_dc_radius] = -np.inf
    score[center_r + 1:, :] = -np.inf
    score[center_r, center_c:] = -np.inf

    peaks = []
    for _ in range(max(1, int(num_peaks))):
        flat_idx = int(np.argmax(score))
        u, v = divmod(flat_idx, cols)
        if not np.isfinite(score[u, v]):
            break
        peaks.append((int(u), int(v)))
        # Suppress neighborhood around chosen peak
        d_peak = _distance_grid(rows, cols, u, v)
        score[d_peak <= min_separation] = -np.inf

    return peaks


def apply_notch_filter(spectrum, mask, preserve_range=True):
    """
    Multiplies the shifted spectrum by the frequency mask,
    then inverse-transforms back to the spatial domain.
    When preserve_range=True, preserves radiometric [0, 255] intensity scale
    (so an all-ones mask reproduces the original image).
    """
    filtered_spectrum = spectrum * mask
    unshifted = np.fft.ifftshift(filtered_spectrum)
    spatial = np.fft.ifft2(unshifted)
    real_part = np.real(spatial)

    if preserve_range:
        return np.clip(np.round(real_part), 0, 255).astype(np.uint8)

    lo = float(real_part.min())
    hi = float(real_part.max())
    if hi > lo:
        normalized = (real_part - lo) / (hi - lo) * 255.0
    else:
        normalized = np.zeros_like(real_part)

    return np.clip(np.round(normalized), 0, 255).astype(np.uint8)
