import numpy as np
from PIL import Image
import pydicom
import os


def _read_dicom(filepath):
    ds = pydicom.dcmread(filepath)
    pixel_data = ds.pixel_array.astype(np.float64)
    if pixel_data.max() > 0:
        pixel_data = (pixel_data - pixel_data.min()) / (pixel_data.max() - pixel_data.min()) * 255.0
    return pixel_data.astype(np.uint8)


def _read_standard(filepath):
    img = Image.open(filepath)
    if img.mode != 'L':
        img = img.convert('L')
    return np.array(img, dtype=np.uint8)


def load_image(filepath):
    """
    Universal loading function acting as a multi-format adapter.
    Parses paths securely and directs to explicit loading protocols for PNG/BMP/JPG or DICOM.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Cannot locate file: {filepath}")

    extension = os.path.splitext(filepath)[1].lower()

    if extension == '.dcm' or extension == '.dicom':
        return _read_dicom(filepath)
    elif extension in ('.jpg', '.jpeg', '.bmp', '.png', '.tif', '.tiff'):
        return _read_standard(filepath)
    else:
        try:
            return _read_standard(filepath)
        except Exception:
            try:
                return _read_dicom(filepath)
            except Exception:
                raise ValueError(f"Unable to read the file: {filepath}")


def extract_metadata(filepath):
    """
    Extracts relevant DICOM headers natively or returns fallback metadata for graphical arrays.
    Crucial specific medical fields (Age, Patient, Modality, Body Part) are included safely.
    """
    info = {}
    extension = os.path.splitext(filepath)[1].lower()

    if extension in ('.dcm', '.dicom'):
        ds = pydicom.dcmread(filepath)
        info['Width'] = int(ds.Columns) if hasattr(ds, 'Columns') else 'N/A'
        info['Height'] = int(ds.Rows) if hasattr(ds, 'Rows') else 'N/A'
        info['Bit Depth'] = int(ds.BitsAllocated) if hasattr(ds, 'BitsAllocated') else 'N/A'
        info['Modality'] = str(ds.Modality) if hasattr(ds, 'Modality') else 'N/A'
        info['Patient Name'] = str(ds.PatientName) if hasattr(ds, 'PatientName') else 'N/A'
        info['Patient Age'] = str(ds.PatientAge) if hasattr(ds, 'PatientAge') else 'N/A'
        info['Body Part'] = str(ds.BodyPartExamined) if hasattr(ds, 'BodyPartExamined') else 'N/A'
    else:
        try:
            img = Image.open(filepath)
            info['Width'] = img.width
            info['Height'] = img.height
            info['Bit Depth'] = {'L': 8, 'RGB': 24, 'RGBA': 32, '1': 1, 'P': 8}.get(img.mode, 'N/A')
            info['Modality'] = 'N/A'
            info['Patient Name'] = 'N/A'
            info['Patient Age'] = 'N/A'
            info['Body Part'] = 'N/A'
        except Exception:
            info['Width'] = 'N/A'
            info['Height'] = 'N/A'
            info['Bit Depth'] = 'N/A'

    return info


def save_processed_image(pixel_array, destination_path):
    arr = np.clip(pixel_array, 0, 255).astype(np.uint8)
    img_out = Image.fromarray(arr, mode='L')
    img_out.save(destination_path)
