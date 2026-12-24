"""Standalone copy of the original ReMIND DICOM conversion and label-grid transforms."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import pydicom
from pydicom.pixel_data_handlers.util import apply_modality_lut

# Limit the header read to identity, geometry, and layout fields.
TAGS = (
    "PatientID", "SeriesInstanceUID", "Rows", "Columns", "NumberOfFrames",
    "ImageOrientationPatient", "ImagePositionPatient", "PixelSpacing", "SliceThickness",
    "SamplesPerPixel",
)
RAS_FROM_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])
GEOMETRY_TOLERANCE_MM = 0.02


@dataclass(frozen=True)
class Series:
    """A regular scalar DICOM stack in physical slice order."""

    members: tuple[str, ...]
    shape: tuple[int, int, int]
    affine: np.ndarray
    spacing: tuple[float, float, float]
    thickness: float | None
    max_position_error: float


def read_geometry(archive: Path, subject: str, uid: str) -> Series:
    """Derive RAS geometry from DICOM positions, orientation and pixel spacing."""
    # Read the slice headers before allocating the volume or decoding pixels.
    with ZipFile(archive) as zipped:
        names = [name for name in zipped.namelist() if name.lower().endswith(".dcm")]
        headers = []
        for name in names:
            with zipped.open(name) as stream:
                headers.append(pydicom.dcmread(stream, stop_before_pixels=True, specific_tags=TAGS))
    # Require a single scalar stack with consistent patient, series, and matrix size.
    if len(headers) < 2:
        raise ValueError("a regular stack requires at least two DICOM files")
    first = headers[0]
    rows, columns = int(first.Rows), int(first.Columns)
    if any(
        str(item.PatientID) != subject or str(item.SeriesInstanceUID) != uid
        or (item.Rows, item.Columns) != (rows, columns)
        or int(item.get("NumberOfFrames", 1)) != 1 or int(item.get("SamplesPerPixel", 1)) != 1
        for item in headers
    ):
        raise ValueError("DICOM identity, dimensions or frame layout varies within the stack")

    # Check that the slices share finite geometry and consistent in-plane axes.
    orientations = np.asarray([item.ImageOrientationPatient for item in headers], dtype=float)
    in_plane = np.asarray([item.PixelSpacing for item in headers], dtype=float)
    positions = np.asarray([item.ImagePositionPatient for item in headers], dtype=float)
    if not all(np.isfinite(value).all() for value in (orientations, in_plane, positions)):
        raise ValueError("non-finite physical geometry")
    if np.any(in_plane <= 0) or not np.allclose(in_plane, in_plane[0], rtol=0, atol=1e-4):
        raise ValueError("inconsistent pixel spacing")
    if not np.allclose(orientations, orientations[0], rtol=0, atol=1e-4):
        raise ValueError("inconsistent image orientation")
    directions = orientations[0].reshape(2, 3)
    if not np.allclose(np.einsum("ij,kj->ik", directions, directions), np.eye(2), rtol=0, atol=1e-4):
        raise ValueError("non-orthonormal DICOM orientation")
    # Sort slices by signed distance along the slice normal, regardless of archive order.
    normal = np.cross(*directions)
    normal /= np.linalg.norm(normal)
    projections = np.sum(positions * normal, axis=1)
    order = np.argsort(projections)
    origins = positions[order]
    steps = np.diff(projections[order])
    # Check the observed origins against a regular grid while retaining the full slice step vector.
    delta = (origins[-1] - origins[0]) / (len(origins) - 1)
    expected = origins[0] + np.arange(len(origins))[:, None] * delta
    position_error = float(np.linalg.norm(expected - origins, axis=1).max())
    if np.any(steps <= 0) or position_error > GEOMETRY_TOLERANCE_MM:
        raise ValueError(f"irregular slice positions (max stack fit error {position_error:.4g} mm)")
    # Build the voxel-to-world transform and convert DICOM LPS coordinates to RAS.
    row_mm, col_mm = in_plane[0]
    affine_lps = np.eye(4)
    affine_lps[:3, :3] = np.column_stack((directions[0] * col_mm, directions[1] * row_mm, delta))
    affine_lps[:3, 3] = origins[0]
    thickness = first.get("SliceThickness")
    return Series(
        tuple(names[index] for index in order), (columns, rows, len(names)),
        RAS_FROM_LPS @ affine_lps, (float(col_mm), float(row_mm), float(np.linalg.norm(delta))),
        float(thickness) if thickness is not None else None, position_error,
    )


def convert_series(archive: Path, series: Series, path: Path) -> None:
    """Decode the selected DICOM images using their modality intensity mapping."""
    # Decode slices in physical order and transpose DICOM rows and columns into the NIfTI axis order.
    volume = np.empty(series.shape, dtype=np.float32, order="F")
    with ZipFile(archive) as zipped:
        for index, name in enumerate(series.members):
            with zipped.open(name) as stream:
                item = pydicom.dcmread(stream)
            image = apply_modality_lut(item.pixel_array, item)
            volume[:, :, index] = image.T
    # Write both spatial transforms and confirm the saved file preserves the derived geometry.
    header = nib.Nifti1Header()
    header.set_xyzt_units("mm")
    header["descrip"] = b"ReMIND TCIA v1; original DICOM patient geometry"
    header.set_sform(series.affine, code=1)
    header.set_qform(series.affine, code=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    export_nifti(volume, series.affine, header, path)
    saved = nib.load(path)
    if saved.shape != series.shape or not np.allclose(saved.affine, series.affine, atol=1e-4, rtol=0):
        raise ValueError(f"converted NIfTI geometry differs from source for {path}")


def export_nifti(
    volume: np.ndarray,
    affine: np.ndarray,
    header: nib.Nifti1Header | nib.Nifti2Header,
    output_path: str | Path,
) -> Path:
    """Save a finite 3D volume as float32 NIfTI on the supplied dense grid.

    ``affine`` must describe the output volume's dense grid, including any
    crop or resampling offset. The source header is copied; its intensity
    scaling and scalar intent are reset for the float32 output. Compatible
    metadata such as units and description is retained. A shear is stored
    exactly in the sform; because qforms cannot represent shear, that qform is
    disabled. The output parent directory must exist; an existing file is
    replaced. NIfTI-1 stores affine fields at float32 precision.
    """
    # Validate the voxel array and make sure it can be written as float32.
    if not isinstance(volume, np.ndarray):
        raise TypeError("volume must be a NumPy ndarray")
    if volume.ndim != 3 or any(size == 0 for size in volume.shape):
        raise ValueError("volume must be a non-empty 3D array")
    if volume.dtype.kind not in "iuf":
        raise TypeError("volume must have a real numeric dtype")
    if not np.isfinite(volume).all():
        raise ValueError("volume must contain only finite values")
    limit = np.finfo(np.float32).max
    if np.any(volume > limit) or np.any(volume < -limit):
        raise ValueError("volume values must fit in float32")

    # Require a finite, invertible transform in homogeneous coordinates.
    if not isinstance(affine, np.ndarray) or affine.shape != (4, 4):
        raise ValueError("affine must be a 4x4 NumPy array")
    if affine.dtype.kind not in "iuf" or not np.isfinite(affine).all():
        raise ValueError("affine must contain finite real numeric values")
    affine_copy = affine.astype(np.float64, copy=True)
    if not np.allclose(affine_copy[3], (0.0, 0.0, 0.0, 1.0), rtol=0, atol=1e-7):
        raise ValueError("affine must have homogeneous bottom row [0, 0, 0, 1]")
    if np.linalg.slogdet(affine_copy[:3, :3])[0] == 0:
        raise ValueError("affine spatial transform must be nonsingular")

    # Check the source header and destination before constructing the image.
    if not isinstance(header, (nib.Nifti1Header, nib.Nifti2Header)):
        raise TypeError("header must be a NIfTI-1 or NIfTI-2 header")
    path = Path(output_path)
    if not path.name.endswith((".nii", ".nii.gz")):
        raise ValueError(f"Unsupported NIfTI extension: {path}")
    if not path.parent.exists():
        raise FileNotFoundError(f"Output parent directory does not exist: {path.parent}")
    if not path.parent.is_dir():
        raise NotADirectoryError(f"Output parent is not a directory: {path.parent}")
    if path.exists() and path.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {path}")

    # Preserve compatible metadata and set intensity fields for the new voxel data.
    output_header = header.copy()
    image_type = nib.Nifti2Image if isinstance(header, nib.Nifti2Header) else nib.Nifti1Image
    data = volume.astype(np.float32, copy=True)
    image = image_type(data, affine_copy, header=output_header)
    image.set_data_dtype(np.float32)
    image.header.set_intent("none")
    image.header.set_slope_inter(1.0, 0.0)
    image.header["cal_min"] = float(data.min())
    image.header["cal_max"] = float(data.max())
    # Store the full output-grid transform in the sform.
    sform_code = int(header["sform_code"])
    qform_code = int(header["qform_code"])
    if sform_code <= 0:
        sform_code = qform_code if qform_code > 0 else 2
    image.set_sform(affine_copy, code=sform_code)
    # Store the qform only when it can represent the transform without dropping shear.
    try:
        image.set_qform(
            affine_copy,
            code=qform_code if qform_code > 0 else sform_code,
            strip_shears=False,
        )
    except nib.spatialimages.HeaderDataError:
        image.set_qform(None, code=0)

    # Write the image after both spatial transforms are finalized.
    nib.save(image, str(path))
    return path


def native_mask(ds) -> nib.Nifti1Image:
    """Decode a single binary SEG with uniformly spaced, ordered frame positions."""
    # DICOM pixel storage is frame, row, column. The first direction follows columns.
    if ds.SegmentationType != 'BINARY' or len(ds.SegmentSequence)!=1:
        raise ValueError('Single binary SEG required')
    shared = ds.SharedFunctionalGroupsSequence[0]
    x,y = np.asarray(shared.PlaneOrientationSequence[0].ImageOrientationPatient,float).reshape(2,3)
    dy,dx = map(float,shared.PixelMeasuresSequence[0].PixelSpacing)
    positions = np.array([f.PlanePositionSequence[0].ImagePositionPatient
                          for f in ds.PerFrameFunctionalGroupsSequence],dtype=float)
    # Retain the sign of the inter-frame vector and fail on skipped frames.
    delta = (positions[-1]-positions[0])/(len(positions)-1)
    if not np.allclose(positions,np.linspace(positions[0],positions[-1],len(positions)),atol=1e-3):
        raise ValueError('Irregular slice positions')
    if not np.isclose(np.linalg.norm(delta),float(shared.PixelMeasuresSequence[0].SliceThickness),atol=.001):
        raise ValueError('Unexpected spacing')
    affine = np.eye(4)
    affine[:3] = np.column_stack((x*dx,y*dy,delta,positions[0]))
    ras = np.diag([-1.,-1.,1.,1.]) @ affine
    return nib.Nifti1Image(ds.pixel_array.transpose(2,1,0).astype('u1'),ras)


def on_grid(ds, ref: nib.Nifti1Image) -> np.ndarray:
    """Require a nonempty planning region retained within the preoperative field."""
    # Keep segmentation labels categorical and inspect relative volume changes.
    native = native_mask(ds)
    count = int(np.count_nonzero(native.dataobj))
    if not count:
        raise ValueError('empty SEG')
    roi = np.asarray(resample_from_to(native,(ref.shape,ref.affine),order=0,mode='grid-constant').dataobj)>0
    fraction = roi.sum()*abs(np.linalg.det(ref.affine[:3,:3]))/(count*abs(np.linalg.det(native.affine[:3,:3])))
    if not .85 <= fraction <= 1.15:
        raise ValueError(f'volume changed after mapping: {fraction:.4f}')
    if np.mean(ref.get_fdata(dtype='f4')[roi]>0)<.95:
        raise ValueError('low overlap with nonzero MRI')
    return roi
