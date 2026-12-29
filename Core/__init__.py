from .image_io import (
    load_image,
    load_image_from_bytes,
    extract_metadata,
    extract_metadata_from_bytes,
    save_processed_image,
    image_to_png_bytes,
)
from .utils import clamp_array, normalize_to_uint8, apply_window_level
from .convolution import apply_convolution
from .filters import (
    build_average_kernel,
    build_gaussian_kernel,
    build_sobel_kernels,
    build_prewitt_kernels,
    build_laplacian_kernel,
    apply_smoothing,
    apply_edge_detection,
    apply_laplacian,
    apply_unsharp_mask,
    apply_median_filter,
)
from .interpolation import zoom_image, zoom_nearest_neighbor, zoom_bilinear
from .histogram import (
    compute_histogram,
    global_histogram_equalization,
    local_histogram_equalization,
    contrast_stretch,
    gamma_correction,
)
from .pipeline import PipelineManager
from .frequency import (
    compute_spectrum,
    spectrum_to_display,
    build_notch_reject_mask,
    build_frequency_filter_mask,
    detect_periodic_peaks,
    apply_notch_filter,
)
from .noise import (
    inject_gaussian_noise,
    inject_uniform_noise,
    inject_salt_pepper_noise,
    inject_periodic_noise,
)
from .roi_stats import compute_roi_statistics
from .morphology import (
    threshold_image,
    otsu_threshold,
    build_structuring_element,
    erode,
    dilate,
    opening,
    closing,
    morphological_gradient,
    top_hat,
    black_hat,
)
from .metrics import (
    compute_mse,
    compute_mae,
    compute_psnr,
    compute_entropy,
    compute_image_metrics,
)
