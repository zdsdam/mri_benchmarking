"""ReMIND pilot, in native XYZ voxel order."""
import csv
import hashlib
import json
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.ndimage import convolve1d

MODES = ('thick', 'skip')


def digest(path: Path) -> str:
    # Compare the original file bytes, including the NIfTI header.
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohort(cfg: dict) -> dict:
    """Use manifest labels even when the directory name differs."""
    # Check the seed for provenance. The saved assignments determine membership.
    root = Path(cfg['data'])
    summary = json.loads((root / 'cohort_summary.json').read_text())
    if summary['seed'] != cfg['seed']:
        raise ValueError('Unexpected split seed')

    # Exclude the separate native low-resolution case from the paired benchmark.
    splits = ('train','validation','test')
    expected = {'ReMIND-' + n: s for s in splits for n in cfg[s]}
    if len(expected) != sum(len(cfg[s]) for s in splits) or not all(cfg[s] for s in splits):
        raise ValueError('Patient assignments must be unique and splits nonempty')
    with (root / 'cohort.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['split'] != 'native_inference']

    # Check counts as well as IDs so duplicate rows cannot disappear in a dictionary.
    if len(rows) != len(expected) or {
            r['subject_id']: r['split'] for r in rows} != expected:
        raise ValueError('Pilot assignment mismatch')
    return {r['subject_id']: r for r in rows}


def kernel(sigma: float = 1.) -> np.ndarray:
    """Sample the added Gaussian blur at integer slice offsets."""
    # Truncate at four standard deviations and normalize to preserve constant intensities.
    x = np.arange(-np.ceil(4*sigma), np.ceil(4*sigma)+1)
    w = np.exp(-0.5*(x/sigma)**2)
    return w/w.sum()


def first_center(depth: int) -> int:
    """Keep both endpoints for 3k+1 planes and center all other pilot triplets."""
    return 0 if depth % 3 == 1 else 1


def sampling_grid(depth: int) -> np.ndarray:
    """Map sparse voxel coordinates into the original grid."""
    # Scale the Z coordinate by three and offset it to the first retained plane.
    transform = np.eye(4)
    transform[2, 2], transform[2, 3] = 3, first_center(depth)
    return transform


def degrade(x: np.ndarray, mode: str) -> np.ndarray:
    """Take the center of each triplet, with optional through-plane blur."""
    # Require enough sparse observations to identify a through-plane axis.
    if mode not in MODES or x.ndim != 3 or x.shape[2] < 5:
        raise ValueError('Expected a supported pilot shape and protocol')

    # Only the thick protocol blurs along Z. Both sample the same centers.
    y = convolve1d(x, kernel(), axis=2, mode='reflect') if mode == 'thick' else x
    return y[:, :, first_center(y.shape[2])::3].copy()


def save(x: np.ndarray, ref: nib.Nifti1Image, path: Path, sparse: bool = False) -> None:
    """Preserve coded spatial transforms including slice center displacement."""
    # Map sparse centers back to their original world positions.
    transform = sampling_grid(ref.shape[2]) if sparse else np.eye(4)

    # Store fractional intensities even when the source header specifies integers.
    img = nib.Nifti1Image(x.astype('f4'), ref.affine @ transform, ref.header.copy())
    img.set_data_dtype('f4')

    # Update each spatial transform independently and preserve its original code.
    for name in ('qform','sform'):
        a, code = getattr(ref, 'get_'+name)(coded=True)
        getattr(img, 'set_'+name)(None if not code else a @ transform, int(code))
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, path)


def prepare(cfg: dict, out: Path) -> None:
    """Verify original files and materialize both sparse NIfTIs."""
    record = {}

    # Verify each source against the original manifest before generating inputs.
    for sid, row in cohort(cfg).items():
        path = Path(cfg['data']) / row['path']
        if digest(path) != row['nifti_sha256']:
            raise ValueError(f'Checksum mismatch: {sid}')

        # The simulator assumes a finite volume with the axial direction along Z.
        ref = nib.load(path)
        x = ref.get_fdata(dtype='f4')
        if not np.isfinite(x).all() or np.ptp(x) == 0 or nib.aff2axcodes(ref.affine)[2] not in ('I','S'):
            raise ValueError(sid)

        # Derive both observations from the same HR array to keep their grids matched.
        for mode in MODES:
            save(degrade(x, mode), ref, out/mode/'inputs'/f'{sid}.nii.gz', True)
        record[sid] = [row['split'], x.shape, row['nifti_sha256']]

    # Record the source identity and split for later audits.
    (out/'manifest.json').write_text(json.dumps(record, indent=2))


def pair(cfg: dict, row: dict, folder: Path) -> tuple:
    # Read the HR reference and its protocol-specific observation by subject ID.
    ref = nib.load(Path(cfg['data'])/row['path'])
    x = sparse_input(ref, folder/'inputs'/(row['subject_id']+'.nii.gz'))
    return ref, x, ref.get_fdata(dtype='f4')


def sparse_input(ref: nib.Nifti1Image, path: Path) -> np.ndarray:
    """Use only the reference grid during inference."""
    low = nib.load(path)

    # Check both spacing and slice offset in world coordinates before pairing.
    expected = (*ref.shape[:2], len(range(first_center(ref.shape[2]), ref.shape[2], 3)))
    if low.shape != expected or not np.allclose(
            low.affine, ref.affine @ sampling_grid(ref.shape[2]), atol=1e-4):
        raise ValueError('Sparse grid mismatch')
    # Check that the sparse image can be normalized before model inference.
    x = low.get_fdata(dtype='f4')
    if not np.isfinite(x).all() or np.ptp(x) == 0 or x.max() <= 0:
        raise ValueError('Sparse input cannot be normalized')
    return x
