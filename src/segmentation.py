"""Run the official v1 CLI on the simulated input directory and audit labels."""
import json
from pathlib import Path
import subprocess
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from .anatomy import LATERAL
from .data import digest


def record(folder: Path, subjects: list, allow_empty: bool = False) -> None:
    """Bind masks to exact inputs and check lateral ventricle coverage."""
    root = folder/'synthseg'
    # Record the exact SynthSeg weights used to generate the masks.
    info = dict(weights=digest(Path('.synthseg/models/synthseg_1.0.h5')), cases={})
    for sid in subjects:
        source = folder/'inputs'/f'{sid}.nii.gz'
        output = root/f'{sid}_synthseg.nii.gz'
        low,seg = nib.load(source), nib.load(output)
        # Check ventricular coverage at physically observed slice centers.
        aligned = resample_from_to(seg,(low.shape,low.affine),order=0)
        labels = np.asarray(aligned.dataobj)
        counts = [int((labels==k).sum()) for k in LATERAL]
        if not all(counts) and not (allow_empty and sum(counts)==0):
            raise ValueError(f'Missing ventricular label for {sid}: {counts}')
        info['cases'][sid] = dict(source=digest(source),mask=digest(output),counts=counts)
    # Save source and mask hashes so later feature extraction can detect stale inputs.
    (root/'qc.json').write_text(json.dumps(info,indent=2))


def segment(folder: Path, subjects: list, allow_empty: bool = False) -> None:
    """Segment LR inputs only in the isolated TensorFlow environment."""
    root = folder/'synthseg'
    root.mkdir(exist_ok=True)
    # The centered crop bounds memory on the pilot Mac. Only ventricles are used.
    subprocess.run(['.seg-env/bin/python','-u','-m', 'reproduction.synthseg_compat',
                    '--i',str(folder/'inputs'),'--o',str(root),'--v1','--cpu','--fast',
                    '--crop','160','--threads','4'],check=True)
    record(folder, subjects, allow_empty=allow_empty)
