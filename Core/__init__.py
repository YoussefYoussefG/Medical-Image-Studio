from .image_io import load_image, extract_metadata, save_processed_image
from .convolution import apply_convolution
from .filters import (
    build_average_kernel,
    build_gaussian_kernel,
    build_sobel_kernels,
    build_prewitt_kernels,
    apply_smoothing,
    apply_edge_detection,
    apply_median_filter,
)
from .interpolation import zoom_image
from .histogram import local_histogram_equalization, compute_histogram
from .pipeline import PipelineManager
from .frequency import (
    compute_spectrum,
    spectrum_to_display,
    build_notch_reject_mask,
    apply_notch_filter,
)
from .noise import inject_gaussian_noise, inject_uniform_noise
from .roi_stats import compute_roi_statistics
from .morphology import (
    threshold_image,
    build_structuring_element,
    erode,
    dilate,
    opening,
    closing,
)
