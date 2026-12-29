import numpy as np


def _get_rng(seed=None):
    return np.random.default_rng(seed)


def inject_gaussian_noise(image, mean_val=0.0, std_dev=25.0, seed=None):
    """Adds synthetic Gaussian (Normal) noise to a grayscale image."""
    rng = _get_rng(seed)
    noise_field = rng.normal(loc=float(mean_val), scale=max(float(std_dev), 0.0), size=image.shape)
    noisy = image.astype(np.float64) + noise_field
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def inject_uniform_noise(image, low=-50.0, high=50.0, seed=None):
    """Adds synthetic Uniform distribution noise to a grayscale image."""
    rng = _get_rng(seed)
    lo, hi = float(low), float(high)
    if lo > hi:
        lo, hi = hi, lo
    noise_field = rng.uniform(low=lo, high=hi, size=image.shape)
    noisy = image.astype(np.float64) + noise_field
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def inject_salt_pepper_noise(image, amount=0.05, salt_vs_pepper=0.5, seed=None):
    """
    Adds synthetic Salt-and-Pepper (impulse) noise to a grayscale image.
    Ideal for demonstrating non-linear Median filtering.
    """
    rng = _get_rng(seed)
    out = image.copy()
    prob = float(np.clip(amount, 0.0, 1.0))
    ratio = float(np.clip(salt_vs_pepper, 0.0, 1.0))
    rand_map = rng.random(image.shape)
    out[rand_map < prob * ratio] = 255
    out[(rand_map >= prob * ratio) & (rand_map < prob)] = 0
    return out


def inject_periodic_noise(image, amplitude=35.0, freq_u=20.0, freq_v=20.0):
    """
    Injects deterministic 2D sinusoidal periodic interference into a grayscale image.
    Produces clean conjugate spikes in the 2D FFT spectrum for Notch Filter testing.
    """
    rows, cols = image.shape
    y = np.arange(rows, dtype=np.float64).reshape(-1, 1) / max(rows, 1)
    x = np.arange(cols, dtype=np.float64).reshape(1, -1) / max(cols, 1)
    wave = float(amplitude) * np.sin(2.0 * np.pi * (float(freq_u) * y + float(freq_v) * x))
    noisy = image.astype(np.float64) + wave
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)
