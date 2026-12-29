import numpy as np
from .histogram import compute_histogram


def compute_mse(reference, processed):
    """Computes Mean Squared Error between two same-shaped grayscale images."""
    if reference.shape != processed.shape:
        return None
    diff = reference.astype(np.float64) - processed.astype(np.float64)
    return float(np.mean(diff ** 2))


def compute_mae(reference, processed):
    """Computes Mean Absolute Error between two same-shaped grayscale images."""
    if reference.shape != processed.shape:
        return None
    diff = np.abs(reference.astype(np.float64) - processed.astype(np.float64))
    return float(np.mean(diff))


def compute_psnr(reference, processed):
    """Computes Peak Signal-to-Noise Ratio (dB) between two same-shaped 8-bit images."""
    mse = compute_mse(reference, processed)
    if mse is None:
        return None
    if mse <= 1e-12:
        return float('inf')
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def compute_entropy(image):
    """Computes Shannon entropy (bits) of an 8-bit grayscale image."""
    hist = compute_histogram(image).astype(np.float64)
    total = float(hist.sum())
    if total == 0.0:
        return 0.0
    probs = hist / total
    nz = probs[probs > 0]
    return float(-np.sum(nz * np.log2(nz)))


def compute_image_metrics(reference, processed):
    """Returns a dictionary of quantitative quality metrics comparing processed vs reference."""
    mse = compute_mse(reference, processed)
    psnr = compute_psnr(reference, processed)
    mae = compute_mae(reference, processed)
    entropy_ref = compute_entropy(reference)
    entropy_proc = compute_entropy(processed)
    return {
        'mse': round(mse, 4) if mse is not None else None,
        'psnr_db': round(psnr, 2) if (psnr is not None and np.isfinite(psnr)) else psnr,
        'mae': round(mae, 4) if mae is not None else None,
        'entropy_original': round(entropy_ref, 4),
        'entropy_current': round(entropy_proc, 4),
    }
