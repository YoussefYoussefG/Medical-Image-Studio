import io
import os
import numpy as np
from PIL import Image
import pydicom

DICOM_EXTENSIONS = ('.dcm', '.dicom', '.ima')
STANDARD_EXTENSIONS = ('.jpg', '.jpeg', '.bmp', '.png', '.tif', '.tiff')


def _extract_dicom_pixels(ds, slice_index=None):
    pixel_data = ds.pixel_array.astype(np.float64)

    # Handle multi-frame / 3D or RGB DICOM volumes safely
    if pixel_data.ndim == 3:
        if pixel_data.shape[-1] in (3, 4):
            # RGB/RGBA DICOM -> luminance grayscale
            pixel_data = (
                0.299 * pixel_data[..., 0]
                + 0.587 * pixel_data[..., 1]
                + 0.114 * pixel_data[..., 2]
            )
        else:
            idx = pixel_data.shape[0] // 2 if slice_index is None else int(
                np.clip(slice_index, 0, pixel_data.shape[0] - 1)
            )
            pixel_data = pixel_data[idx]
    elif pixel_data.ndim > 3:
        while pixel_data.ndim > 2:
            pixel_data = pixel_data[pixel_data.shape[0] // 2]

    # Apply DICOM RescaleSlope / RescaleIntercept (e.g., CT Hounsfield Units)
    slope = float(getattr(ds, 'RescaleSlope', 1.0) or 1.0)
    intercept = float(getattr(ds, 'RescaleIntercept', 0.0) or 0.0)
    pixel_data = pixel_data * slope + intercept

    # Normalize safely (handles negative HU and constant images)
    p_min = float(pixel_data.min())
    p_max = float(pixel_data.max())
    if p_max > p_min:
        pixel_data = (pixel_data - p_min) / (p_max - p_min) * 255.0
    else:
        pixel_data = np.zeros_like(pixel_data)

    # Invert MONOCHROME1 so brighter = denser tissue (standard clinical view)
    photometric = str(getattr(ds, 'PhotometricInterpretation', '')).upper()
    if photometric == 'MONOCHROME1':
        pixel_data = 255.0 - pixel_data

    return np.clip(np.round(pixel_data), 0, 255).astype(np.uint8)


def _read_dicom(filepath, slice_index=None):
    ds = pydicom.dcmread(filepath, force=True)
    return _extract_dicom_pixels(ds, slice_index=slice_index)


def _read_standard(filepath):
    img = Image.open(filepath)
    if img.mode != 'L':
        img = img.convert('L')
    return np.array(img, dtype=np.uint8)


def load_image(filepath, slice_index=None):
    """
    Universal loading function acting as a multi-format adapter.
    Parses paths securely and directs to explicit loading protocols for
    standard images (PNG/BMP/JPG/TIFF) or medical DICOM (.dcm/.dicom/.IMA).
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Cannot locate file: {filepath}")

    extension = os.path.splitext(filepath)[1].lower()

    if extension in DICOM_EXTENSIONS:
        return _read_dicom(filepath, slice_index=slice_index)
    elif extension in STANDARD_EXTENSIONS:
        return _read_standard(filepath)
    else:
        try:
            return _read_standard(filepath)
        except Exception:
            try:
                return _read_dicom(filepath, slice_index=slice_index)
            except Exception as exc:
                raise ValueError(f"Unable to read the file: {filepath}") from exc


def load_image_from_bytes(data, filename="", slice_index=None):
    """Loads a standard or DICOM image directly from in-memory bytes."""
    extension = os.path.splitext(filename)[1].lower()

    if extension in DICOM_EXTENSIONS:
        ds = pydicom.dcmread(io.BytesIO(data), force=True)
        return _extract_dicom_pixels(ds, slice_index=slice_index)

    if extension in STANDARD_EXTENSIONS:
        img = Image.open(io.BytesIO(data))
        if img.mode != 'L':
            img = img.convert('L')
        return np.array(img, dtype=np.uint8)

    try:
        img = Image.open(io.BytesIO(data))
        if img.mode != 'L':
            img = img.convert('L')
        return np.array(img, dtype=np.uint8)
    except Exception:
        try:
            ds = pydicom.dcmread(io.BytesIO(data), force=True)
            return _extract_dicom_pixels(ds, slice_index=slice_index)
        except Exception as exc:
            raise ValueError(f"Unable to decode uploaded image: {filename}") from exc


def _extract_dicom_metadata(ds):
    def _safe_str(attr, default='N/A'):
        val = getattr(ds, attr, None)
        if val is None or str(val).strip() == '':
            return default
        return str(val)

    def _safe_int(attr, default='N/A'):
        val = getattr(ds, attr, None)
        if val is None:
            return default
        try:
            return int(val)
        except (TypeError, ValueError):
            return str(val)

    return {
        'Format': 'DICOM',
        'Width': _safe_int('Columns'),
        'Height': _safe_int('Rows'),
        'Bit Depth': _safe_int('BitsAllocated'),
        'Modality': _safe_str('Modality'),
        'Patient Name': _safe_str('PatientName'),
        'Patient Age': _safe_str('PatientAge'),
        'Body Part': _safe_str('BodyPartExamined'),
        'Study Description': _safe_str('StudyDescription'),
        'Photometric': _safe_str('PhotometricInterpretation'),
        'Pixel Spacing': _safe_str('PixelSpacing'),
        'Slice Thickness': _safe_str('SliceThickness'),
    }


def _extract_standard_metadata(img):
    return {
        'Format': img.format or 'Standard Image',
        'Width': img.width,
        'Height': img.height,
        'Bit Depth': {'L': 8, 'RGB': 24, 'RGBA': 32, '1': 1, 'P': 8, 'I;16': 16}.get(img.mode, 'N/A'),
        'Modality': 'N/A',
        'Patient Name': 'N/A',
        'Patient Age': 'N/A',
        'Body Part': 'N/A',
    }


def extract_metadata(filepath):
    """
    Extracts relevant DICOM headers natively (including .dcm, .dicom, .IMA)
    or returns structured metadata for standard graphical formats.
    """
    extension = os.path.splitext(filepath)[1].lower()

    if extension in DICOM_EXTENSIONS:
        try:
            ds = pydicom.dcmread(filepath, stop_before_pixels=True, force=True)
            return _extract_dicom_metadata(ds)
        except Exception:
            pass

    try:
        with Image.open(filepath) as img:
            return _extract_standard_metadata(img)
    except Exception:
        try:
            ds = pydicom.dcmread(filepath, stop_before_pixels=True, force=True)
            return _extract_dicom_metadata(ds)
        except Exception:
            return {'Width': 'N/A', 'Height': 'N/A', 'Bit Depth': 'N/A'}


def extract_metadata_from_bytes(data, filename=""):
    """Extracts metadata from in-memory bytes for uploaded files."""
    extension = os.path.splitext(filename)[1].lower()

    if extension in DICOM_EXTENSIONS:
        try:
            ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True, force=True)
            return _extract_dicom_metadata(ds)
        except Exception:
            pass

    try:
        with Image.open(io.BytesIO(data)) as img:
            return _extract_standard_metadata(img)
    except Exception:
        try:
            ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True, force=True)
            return _extract_dicom_metadata(ds)
        except Exception:
            return {'Width': 'N/A', 'Height': 'N/A', 'Bit Depth': 'N/A'}


def save_processed_image(pixel_array, destination_path):
    arr = np.clip(pixel_array, 0, 255).astype(np.uint8)
    img_out = Image.fromarray(arr, mode='L')
    img_out.save(destination_path)


def image_to_png_bytes(pixel_array):
    """Serializes a 2D grayscale array to PNG bytes for download."""
    arr = np.clip(pixel_array, 0, 255).astype(np.uint8)
    img_out = Image.fromarray(arr, mode='L')
    buf = io.BytesIO()
    img_out.save(buf, format='PNG')
    return buf.getvalue()
