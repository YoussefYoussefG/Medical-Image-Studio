import numpy as np


def inject_gaussian_noise(image, mean_val=0.0, std_dev=25.0):
    """
    Adds synthetic Gaussian (Normal distribution) noise to a grayscale image.
    The noise is generated from scratch using numpy's random number generator.

    Args:
        image: 2D numpy array (uint8).
        mean_val: Mean of the Gaussian distribution (typically 0 for additive noise).
        std_dev: Standard deviation controlling noise intensity.
    """
    noise_field = np.random.normal(loc=mean_val, scale=std_dev, size=image.shape)
    noisy = image.astype(np.float64) + noise_field
    return np.clip(noisy, 0, 255).astype(np.uint8)


def inject_uniform_noise(image, low=-50.0, high=50.0):
    """
    Adds synthetic Uniform distribution noise to a grayscale image.
    Each pixel receives a random offset sampled uniformly from [low, high].

    Args:
        image: 2D numpy array (uint8).
        low: Lower bound of uniform noise range.
        high: Upper bound of uniform noise range.
    """
    noise_field = np.random.uniform(low=low, high=high, size=image.shape)
    noisy = image.astype(np.float64) + noise_field
    return np.clip(noisy, 0, 255).astype(np.uint8)
