import numpy as np


def compute_spectrum(image):
    """
    Transforms a spatial-domain grayscale image into its frequency-domain
    representation using the 2D Fast Fourier Transform.
    Returns the shifted complex spectrum (DC component centered).
    fft2 and fftshift are permitted built-in functions per project rules.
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

    if log_scaled.max() == log_scaled.min():
        return np.zeros(log_scaled.shape, dtype=np.uint8)

    normalized = (log_scaled - log_scaled.min()) / (log_scaled.max() - log_scaled.min())
    return (normalized * 255.0).astype(np.uint8)


def _distance_grid(rows, cols, center_r, center_c):
    """
    Builds a 2D Euclidean distance map from a given center point.
    Used internally by all notch filter shape generators.
    """
    r_coords = np.arange(rows).reshape(-1, 1) - center_r
    c_coords = np.arange(cols).reshape(1, -1) - center_c
    return np.sqrt(r_coords ** 2 + c_coords ** 2)


def _ideal_notch_pair(shape, u, v, radius):
    """
    Generates an Ideal Notch Reject filter contribution for one
    point and its conjugate mirror. Pixels inside the radius are
    set to 0 (rejected), everything else remains 1.
    """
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
    """
    Generates a Butterworth Notch Reject filter contribution for one
    point and its conjugate mirror using the standard Butterworth formula.
    H = 1 / (1 + (D0/D)^(2n)) applied to both the point and its mirror.
    """
    rows, cols = shape
    center_r, center_c = rows // 2, cols // 2

    mirror_u = 2 * center_r - u
    mirror_v = 2 * center_c - v

    d1 = _distance_grid(rows, cols, u, v)
    d2 = _distance_grid(rows, cols, mirror_u, mirror_v)

    d1 = np.maximum(d1, 1e-10)
    d2 = np.maximum(d2, 1e-10)

    term1 = 1.0 / (1.0 + (radius / d1) ** (2 * order))
    term2 = 1.0 / (1.0 + (radius / d2) ** (2 * order))

    return term1 * term2


def _gaussian_notch_pair(shape, u, v, radius):
    """
    Generates a Gaussian Notch Reject filter contribution for one
    point and its conjugate mirror using the Gaussian decay formula.
    H = 1 - exp(-D^2 / (2*D0^2)) applied to both the point and its mirror.
    """
    rows, cols = shape
    center_r, center_c = rows // 2, cols // 2

    mirror_u = 2 * center_r - u
    mirror_v = 2 * center_c - v

    d1 = _distance_grid(rows, cols, u, v)
    d2 = _distance_grid(rows, cols, mirror_u, mirror_v)

    safe_r2 = max(radius * radius, 1e-10)

    term1 = 1.0 - np.exp(-(d1 ** 2) / (2.0 * safe_r2))
    term2 = 1.0 - np.exp(-(d2 ** 2) / (2.0 * safe_r2))

    return term1 * term2


def build_notch_reject_mask(shape, center_points, radius, filter_type='ideal', order=2):
    """
    Constructs the complete Notch Reject filter mask by combining
    individual notch pairs for every user-clicked coordinate.
    The mask is element-wise multiplied so all notch regions stack.

    Args:
        shape: (rows, cols) of the image/spectrum.
        center_points: list of (u, v) tuples where the user clicked on the spectrum.
        radius: the cutoff radius for each notch.
        filter_type: 'ideal', 'butterworth', or 'gaussian'.
        order: Butterworth order (only used when filter_type is 'butterworth').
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


def apply_notch_filter(spectrum, mask):
    """
    Multiplies the shifted spectrum by the notch reject mask,
    then inverse-transforms back to the spatial domain.
    ifftshift and ifft2 are permitted built-in functions.
    Returns a real-valued uint8 image.
    """
    filtered_spectrum = spectrum * mask
    unshifted = np.fft.ifftshift(filtered_spectrum)
    spatial = np.fft.ifft2(unshifted)
    real_part = np.real(spatial)

    if real_part.max() > real_part.min():
        normalized = (real_part - real_part.min()) / (real_part.max() - real_part.min()) * 255.0
    else:
        normalized = np.zeros_like(real_part)

    return np.clip(normalized, 0, 255).astype(np.uint8)
