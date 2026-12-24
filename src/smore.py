"""Official SMORE, isolated dependencies and explicit world-grid alignment."""
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Optional
import torch
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from .data import kernel, save


def smore(folder: Path, sid: str, ref: nib.Nifti1Image, patches: int, probe: bool,
          seed: Optional[int] = None, gpu_id: int = -1) -> None:
    # The supplied blur kernel is valid only for the thick-slice experiment.
    if folder.name != 'thick':
        raise ValueError('No verified zero-blur SMORE protocol')

    # Avoid silently fitting on CPU when a CUDA job was requested.
    if gpu_id < -1 or gpu_id >= torch.cuda.device_count():
        raise ValueError('Use -1 for CPU or a visible CUDA device index')
    if not probe and (patches < 128 or patches % 32):
        raise ValueError('Use at least four whole SMORE batches of 32 patches')

    # Keep each patient’s self-supervised weights and probe artifacts separate.
    source = folder/'inputs'/f'{sid}.nii.gz'
    run = folder/('smore_probe' if probe else 'smore')/sid
    run.mkdir(exist_ok=True, parents=True)

    # SMORE learns from the two fine axes and requires similar in-plane spacing.
    a, b, z = nib.load(source).header.get_zooms()
    if not np.isclose(a,b,atol=.01) or z <= a:
        raise ValueError('Unsupported SMORE grid')

    # Express one HR slice of Gaussian sigma in units of in-plane pixels.
    np.save(run/'profile.npy', kernel(z/(3*a)))

    # Expose the pinned checkout and its older NumPy only to the child processes.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(['.smore','.deps']), OMP_NUM_THREADS='2')
    # Keep the upstream native-grid output separate from the aligned benchmark volume.
    raw = run/'raw.nii.gz'

    # Official training seeds PyTorch but samples patch centers with NumPy.
    # Preserve legacy runs when no seed is requested and record the actual budget.
    budget = 128 if probe else patches
    settings = dict(patches=budget, numpy_seed=seed, probe=probe, gpu_id=gpu_id)
    (run/'settings.json').write_text(json.dumps(settings, indent=2))
    init = '' if seed is None else f'import numpy as np; np.random.seed({int(seed)}); '

    # Train and infer on the same sparse scan without passing HR intensities to SMORE.
    for stage, options in [
        ('train', ['--n-patches', str(budget),
                   '--blur-kernel-fpath', str(run/'profile.npy')]),
        ('test', ['--out-fpath', str(raw)])]:
        subprocess.run([sys.executable, '-c', init + f'from smore.{stage} import main; main()',
                        '--gpu-id', str(gpu_id), '--in-fpath', str(source), '--weight-dir', str(run), *options],
                       check=True, env=env)

    # Map the native SMORE output to the reference grid before voxelwise evaluation.
    image = nib.load(raw)
    aligned = resample_from_to(image, (ref.shape,ref.affine),order=1,mode='nearest')
    save(aligned.get_fdata(dtype='f4'), ref, run.parent/f'{sid}.nii.gz')
