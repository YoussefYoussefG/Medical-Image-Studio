import os
import unittest
import numpy as np

from Core.convolution import apply_convolution
from Core.filters import (
    apply_edge_detection,
    apply_laplacian,
    apply_median_filter,
    apply_smoothing,
    apply_unsharp_mask,
    build_average_kernel,
    build_gaussian_kernel,
)
from Core.frequency import (
    apply_notch_filter,
    build_frequency_filter_mask,
    build_notch_reject_mask,
    compute_spectrum,
    detect_periodic_peaks,
    spectrum_to_display,
)
from Core.histogram import (
    compute_histogram,
    contrast_stretch,
    gamma_correction,
    global_histogram_equalization,
    local_histogram_equalization,
)
from Core.image_io import (
    extract_metadata,
    extract_metadata_from_bytes,
    image_to_png_bytes,
    load_image,
    load_image_from_bytes,
)
from Core.interpolation import zoom_image
from Core.metrics import compute_entropy, compute_image_metrics, compute_mse, compute_psnr
from Core.morphology import (
    black_hat,
    build_structuring_element,
    closing,
    dilate,
    erode,
    morphological_gradient,
    opening,
    otsu_threshold,
    threshold_image,
    top_hat,
)
from Core.noise import (
    inject_gaussian_noise,
    inject_periodic_noise,
    inject_salt_pepper_noise,
    inject_uniform_noise,
)
from Core.pipeline import PipelineManager
from Core.roi_stats import compute_roi_statistics
from Core.utils import apply_window_level, normalize_to_uint8

ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")


class TestMedicalImageStudioCore(unittest.TestCase):
    def setUp(self):
        # Deterministic 64x64 synthetic phantom with anatomical-like circular structure
        yy, xx = np.ogrid[:64, :64]
        self.phantom = np.full((64, 64), 30, dtype=np.uint8)
        self.phantom[(yy - 32) ** 2 + (xx - 32) ** 2 <= 18 ** 2] = 180
        self.phantom[(yy - 32) ** 2 + (xx - 32) ** 2 <= 6 ** 2] = 240

    def test_dicom_and_standard_assets_loading(self):
        for fname in sorted(os.listdir(ASSETS_DIR)):
            path = os.path.join(ASSETS_DIR, fname)
            img = load_image(path)
            meta = extract_metadata(path)
            self.assertEqual(img.ndim, 2)
            self.assertEqual(img.dtype, np.uint8)
            self.assertGreater(img.size, 0)
            if fname.lower().endswith((".dcm", ".ima")):
                self.assertEqual(meta["Format"], "DICOM")
                self.assertNotEqual(meta["Modality"], "N/A")

            # Verify in-memory bytes loading matches disk loading
            with open(path, "rb") as f:
                raw = f.read()
            img_b = load_image_from_bytes(raw, filename=fname)
            meta_b = extract_metadata_from_bytes(raw, filename=fname)
            np.testing.assert_array_equal(img, img_b)
            self.assertEqual(meta["Format"], meta_b["Format"])

    def test_png_serialization_roundtrip(self):
        png_bytes = image_to_png_bytes(self.phantom)
        decoded = load_image_from_bytes(png_bytes, filename="test.png")
        np.testing.assert_array_equal(self.phantom, decoded)

    def test_window_level_and_normalize(self):
        const = np.full((16, 16), 42.0)
        self.assertEqual(normalize_to_uint8(const).max(), 0)
        wl = apply_window_level(self.phantom, window_width=100, window_center=180)
        self.assertEqual(wl.dtype, np.uint8)
        self.assertEqual(wl[0, 0], 0)
        self.assertEqual(wl[32, 32], 255)

    def test_convolution_and_spatial_filters(self):
        # Identity 3x3 convolution preserves image exactly
        identity = np.zeros((3, 3), dtype=np.float64)
        identity[1, 1] = 1.0
        conv = apply_convolution(self.phantom, identity, pad_mode="reflect")
        np.testing.assert_allclose(conv, self.phantom.astype(np.float64), atol=1e-9)

        avg_k = build_average_kernel(5)
        self.assertAlmostEqual(avg_k.sum(), 1.0, places=6)
        gauss_k = build_gaussian_kernel(5, 1.5)
        self.assertAlmostEqual(gauss_k.sum(), 1.0, places=6)

        with self.assertRaises(ValueError):
            build_gaussian_kernel(4, 1.0)
        with self.assertRaises(ValueError):
            build_gaussian_kernel(5, 0.0)

        smoothed = apply_smoothing(self.phantom, gauss_k)
        self.assertEqual(smoothed.shape, self.phantom.shape)

        eh, ev, em = apply_edge_detection(self.phantom, operator="sobel")
        self.assertEqual(em.shape, self.phantom.shape)
        self.assertGreater(int(em.max()), 0)

        _, _, em_p = apply_edge_detection(self.phantom, operator="prewitt")
        self.assertGreater(int(em_p.max()), 0)

        lap_sharp = apply_laplacian(self.phantom, connectivity=8, sharpen=True, alpha=0.5)
        unsharp = apply_unsharp_mask(self.phantom, kernel_size=5, variance=1.5, amount=1.0)
        self.assertEqual(lap_sharp.shape, self.phantom.shape)
        self.assertEqual(unsharp.shape, self.phantom.shape)

        # Median filter removes isolated impulse spike
        spiky = self.phantom.copy()
        spiky[10, 10] = 255
        med = apply_median_filter(spiky, 3)
        self.assertEqual(int(med[10, 10]), 30)

    def test_histogram_and_contrast_operations(self):
        hist = compute_histogram(self.phantom)
        self.assertEqual(int(hist.sum()), self.phantom.size)

        geq = global_histogram_equalization(self.phantom)
        self.assertEqual(geq.shape, self.phantom.shape)

        # Flat constant image must NOT turn black under local histogram equalization
        flat = np.full((32, 32), 120, dtype=np.uint8)
        leq_flat = local_histogram_equalization(flat, block_size=8)
        np.testing.assert_array_equal(leq_flat, flat)

        leq = local_histogram_equalization(self.phantom, block_size=16, clip_limit=3.0)
        self.assertEqual(leq.shape, self.phantom.shape)

        cs = contrast_stretch(self.phantom, 2.0, 98.0)
        self.assertEqual(cs.shape, self.phantom.shape)

        gm = gamma_correction(self.phantom, gamma=0.5)
        self.assertGreater(float(gm.mean()), float(self.phantom.mean()))

    def test_frequency_and_notch_filtering(self):
        spec = compute_spectrum(self.phantom)
        disp = spectrum_to_display(spec)
        self.assertEqual(disp.shape, self.phantom.shape)

        # Identity mask preserves original image accurately
        ones_mask = np.ones(self.phantom.shape, dtype=np.float64)
        recon = apply_notch_filter(spec, ones_mask, preserve_range=True)
        np.testing.assert_array_equal(recon, self.phantom)

        # Periodic noise injection + auto peak detection + notch removal improves PSNR
        noisy = inject_periodic_noise(self.phantom, amplitude=40.0, freq_u=16.0, freq_v=12.0)
        noisy_spec = compute_spectrum(noisy)
        peaks = detect_periodic_peaks(noisy_spec, num_peaks=1, exclude_dc_radius=8, min_separation=6)
        self.assertEqual(len(peaks), 1)

        mask = build_notch_reject_mask(noisy.shape, peaks, radius=4, filter_type="butterworth", order=2)
        cleaned = apply_notch_filter(noisy_spec, mask, preserve_range=True)
        self.assertGreater(compute_psnr(self.phantom, cleaned), compute_psnr(self.phantom, noisy))

        lp_mask = build_frequency_filter_mask(self.phantom.shape, cutoff=15, filter_type="gaussian", mode="lowpass")
        hp_mask = build_frequency_filter_mask(self.phantom.shape, cutoff=15, filter_type="gaussian", mode="highpass")
        np.testing.assert_allclose(lp_mask + hp_mask, 1.0, atol=1e-9)

    def test_interpolation(self):
        z_nn = zoom_image(self.phantom, 2.0, method="nearest")
        z_bl = zoom_image(self.phantom, 0.5, method="bilinear")
        self.assertEqual(z_nn.shape, (128, 128))
        self.assertEqual(z_bl.shape, (32, 32))
        with self.assertRaises(ValueError):
            zoom_image(self.phantom, 0.0, method="nearest")

    def test_roi_statistics_exactness(self):
        stats = compute_roi_statistics(self.phantom, 10, 10, 50, 50)
        roi = self.phantom[10:50, 10:50]
        self.assertEqual(stats["pixel_count"], roi.size)
        self.assertAlmostEqual(stats["mean"], float(np.mean(roi)), places=3)
        self.assertAlmostEqual(stats["variance"], float(np.var(roi)), places=3)
        self.assertAlmostEqual(stats["std_dev"], float(np.std(roi)), places=3)
        self.assertEqual(stats["min_val"], int(roi.min()))
        self.assertEqual(stats["max_val"], int(roi.max()))
        self.assertGreater(stats["entropy"], 0.0)

        # Out-of-bounds empty ROI returns safe zeroed dict
        empty = compute_roi_statistics(self.phantom, 100, 100, 120, 120)
        self.assertEqual(empty["pixel_count"], 0)

    def test_morphology_and_otsu(self):
        t_opt, otsu_bin = otsu_threshold(self.phantom)
        self.assertGreater(t_opt, 30)
        self.assertLess(t_opt, 240)
        self.assertTrue(set(np.unique(otsu_bin).tolist()).issubset({0, 255}))

        se_disk = build_structuring_element(5, shape="disk")
        self.assertEqual(se_disk.shape, (5, 5))
        self.assertEqual(int(se_disk[0, 0]), 0)
        self.assertEqual(int(se_disk[2, 2]), 1)

        er = erode(otsu_bin, se_disk)
        di = dilate(otsu_bin, se_disk)
        self.assertLess(int(er.sum()), int(otsu_bin.sum()))
        self.assertGreater(int(di.sum()), int(otsu_bin.sum()))

        op = opening(otsu_bin, se_disk)
        cl = closing(otsu_bin, se_disk)
        gr = morphological_gradient(otsu_bin, se_disk)
        th = top_hat(otsu_bin, se_disk)
        bh = black_hat(otsu_bin, se_disk)
        for arr in (op, cl, gr, th, bh):
            self.assertEqual(arr.shape, self.phantom.shape)

    def test_noise_and_pipeline_and_metrics(self):
        g = inject_gaussian_noise(self.phantom, 0.0, 15.0, seed=7)
        u = inject_uniform_noise(self.phantom, -20.0, 20.0, seed=7)
        sp = inject_salt_pepper_noise(self.phantom, 0.05, 0.5, seed=7)
        for arr in (g, u, sp):
            self.assertEqual(arr.shape, self.phantom.shape)
            self.assertEqual(arr.dtype, np.uint8)

        pm = PipelineManager()
        pm.set_original(self.phantom, "Original")
        pm.push(g, "Gaussian Noise")
        pm.push(u, "Uniform Noise")
        self.assertEqual(pm.depth(), 3)
        self.assertTrue(pm.can_undo())
        self.assertFalse(pm.can_redo())

        pm.undo()
        self.assertEqual(pm.depth(), 2)
        self.assertTrue(pm.can_redo())
        pm.redo()
        self.assertEqual(pm.depth(), 3)

        pm.jump_to(0)
        self.assertEqual(pm.depth(), 1)
        np.testing.assert_array_equal(pm.current_image(), self.phantom)

        m = compute_image_metrics(self.phantom, self.phantom)
        self.assertEqual(m["mse"], 0.0)
        self.assertEqual(m["psnr_db"], float("inf"))
        self.assertGreater(compute_entropy(self.phantom), 0.0)


if __name__ == "__main__":
    unittest.main()
