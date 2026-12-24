"""Regenerate image and segmentation agreement on the standalone output tree."""
import json
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from src.data import cohort, pair, save
from src.evaluate import metrics as image_metrics
from src.reconstruct import interpolate

from . import MODES, NETWORKS, ROOT
from .geometry_report import STRUCTURES, summarize
from .prepare import convert
from .report import write
from .run import predictions


def segment_pairs(directory, pairs):
    """Run the pinned fast SynthSeg v1 model on explicit input/output pairs."""
    # Reuse completed segmentations and submit the remaining cases in batches.
    pending = [(source, target) for source, target in pairs if not target.exists()]
    for start in range(0, len(pending), 40):
        batch = pending[start:start+40]
        for _, target in batch:
            target.parent.mkdir(parents=True, exist_ok=True)
        # Pass paired absolute paths to the isolated SynthSeg process.
        for index, name in enumerate(('inputs.txt', 'labels.txt')):
            (directory/name).write_text(''.join(f'{paths[index].resolve()}\n' for paths in batch))
        subprocess.run([
            '.seg-env/bin/python', '-u', '-m', 'reproduction.synthseg_compat',
            '--i', str(directory/'inputs.txt'), '--o', str(directory/'labels.txt'),
            '--cpu', '--fast', '--v1', '--crop', '160', '--threads', '5',
        ], check=True)
        # Check that the process produced a readable segmentation for every input.
        for _, target in batch:
            nib.load(target)


def labels(path, ref):
    """Map categorical segmentation labels to the native HR grid."""
    image = nib.load(path)
    # Use nearest-neighbor resampling so integer label identities stay intact.
    if image.shape != ref.shape or not np.allclose(image.affine, ref.affine, rtol=0, atol=1e-5):
        image = resample_from_to(image, (ref.shape, ref.affine), order=0)
    return np.asarray(image.dataobj)


def bilateral(array, ids):
    """Require both left and right labels before scoring their union."""
    mask = np.isin(array, ids)
    if not all(np.any(array == value) for value in ids):
        raise ValueError(f'Missing required SynthSeg labels {ids}')
    return mask


def mask_metrics(a, b, affine):
    """Compute Dice and the larger directed surface distance percentile in mm."""
    if a.shape != b.shape or not a.any() or not b.any():
        raise ValueError('Require nonempty masks on the same grid')
    dice = 2 * np.count_nonzero(a & b) / (np.count_nonzero(a) + np.count_nonzero(b))
    # Extract mask surfaces and convert their coordinates to physical millimeters.
    points = [nib.affines.apply_affine(affine, np.argwhere(m & ~binary_erosion(m))) for m in (a, b)]
    # Take the larger of the two directed 95th-percentile nearest-surface distances.
    hd95 = max(np.percentile(cKDTree(y).query(x)[0], 95) for x, y in (points, points[::-1]))
    return dice, hd95


def crop_margins(hr_label):
    """Measure foreground clearance from the original central 160-voxel crop."""
    array = np.asarray(nib.as_closest_canonical(nib.load(hr_label)).dataobj)
    # Locate the centered crop in canonical axis order for margin checks.
    low = (np.array(array.shape) - 160) // 2
    result = {}
    for name, ids in {**STRUCTURES, 'white_matter': (2, 41)}.items():
        indices = np.argwhere(np.isin(array, ids))
        result[name] = int(np.minimum(indices.min(0)-low, low+159-indices.max(0)).min())
    return result


def reconstruction_path(out, case, mode, name, seed):
    # Encode the case, protocol, method, and seed in each reconstruction filename.
    return out/'images'/f'{case:02d}_{mode}_{name}_{seed}.nii'


def label_path(out, image):
    # Pair each reconstruction with its corresponding SynthSeg output.
    return out/'labels'/(image.stem+'.nii.gz')


def evaluate(root, cases, modes, generate):
    """Write derived geometry and agreement rows for the selected cases."""
    out = root/'geometry'
    out.mkdir(parents=True, exist_ok=True)
    mask_rows, margin_rows, input_rows, scores = [], [], [], []
    # Use numbered cases in exported scores and keep subject identifiers in local paths.
    for case, row in enumerate(cases, 1):
        sid = row['subject_id']
        reference_path = root/'data'/row['path']
        ref = nib.load(reference_path)
        reference = ref.get_fdata(dtype='f4')
        # Segment the high-resolution scan once for use as the reference across all methods.
        hr_label = out/'hr'/f'{case:02d}.nii.gz'
        segment_pairs(out, [(reference_path, hr_label)])
        hr = labels(hr_label, ref)
        masks = {name: bilateral(hr, ids) for name, ids in STRUCTURES.items()}
        margin_rows.append(dict(case=case, **crop_margins(hr_label)))
        # Measure how the planning mask agrees with the high-resolution SynthSeg result.
        planning = np.asarray(nib.load(root/'reference'/f'{sid}_ventricle.nii.gz').dataobj) > 0
        dice, hd95 = mask_metrics(masks['ventricle'], planning, ref.affine)
        input_rows.append(dict(case=case, versus_hr_synthseg='planning', dice=dice, hd95_mm=hd95))

        # Measure agreement for the sparse input before evaluating its reconstructions.
        for mode in modes:
            low = root/mode/'inputs'/f'{sid}.nii.gz'
            low_label = root/mode/'synthseg'/f'{sid}_synthseg.nii.gz'
            segment_pairs(out, [(low, low_label)])
            dice, hd95 = mask_metrics(masks['ventricle'],
                                      bilateral(labels(low_label, ref), STRUCTURES['ventricle']),
                                      ref.affine)
            input_rows.append(dict(case=case, versus_hr_synthseg=mode, dice=dice, hd95_mm=hd95))

            # Save each reconstruction and compute its image metrics before segmentation.
            pending = []
            for name, seed, volume in generate(row, ref, mode):
                image = reconstruction_path(out, case, mode, name, seed)
                save(volume, ref, image)
                pending.append((image, label_path(out, image), name, seed))
                for scope, result in image_metrics(reference, volume).items():
                    scores.append(dict(case=case, variant='original', protocol=mode, method=name, seed=seed,
                                       scope=scope, **result))
            # Compare reconstructed segmentations on the reference grid for each fitted seed.
            segment_pairs(out, [(image, target) for image, target, _, _ in pending])
            for _, target, name, seed in pending:
                result = dict(case=case, protocol=mode, method=name, seed=seed)
                pred = labels(target, ref)
                for structure, ids in STRUCTURES.items():
                    dice, hd95 = mask_metrics(masks[structure], bilateral(pred, ids), ref.affine)
                    result.update({structure+'_dice': dice, structure+'_hd95_mm': hd95})
                mask_rows.append(result)
        print(f'Geometry case {case}/{len(cases)}', flush=True)
    # Write the case-level measurements used by the summary workflow.
    for filename, rows in [('masks.csv', mask_rows), ('crop_margins.csv', margin_rows),
                           ('input_masks.csv', input_rows), ('image_scores.csv', scores)]:
        write(out/filename, rows)


def run(gpu):
    """Compute geometry for the original seeds used in the two-seed analysis."""
    cfg = json.loads((ROOT/'config.json').read_text())
    cases = [row for row in cohort(cfg).values() if row['split'] == 'test']
    if len(cases) != 20:
        raise ValueError('Geometry requires the full held-out roster')

    # Use the two matched U-Net seeds and include SMORE only for thick slices.
    def generate(row, ref, mode):
        names = ['E0', *NETWORKS]
        if mode == 'thick':
            names.append('SMORE')
        return predictions(cfg, mode, 'original', names, ref, row['subject_id'], gpu, seeds=(42, 43))

    # Summarize the image scores and geometry generated by this run.
    evaluate(ROOT, cases, MODES, generate)
    out = ROOT/'geometry'
    summarize(out/'summary', (out/'image_scores.csv',), out)


def smoke(source, root=Path('outputs/smoke')):
    """Check the real data path with one train, validation and test case."""
    convert(source, root, subset=True)
    cfg = json.loads((root/'config.json').read_text())
    cases = [row for row in cohort(cfg).values() if row['split'] == 'test']

    # Use cubic interpolation to exercise the image workflow without model fitting.
    def generate(row, ref, mode):
        _, sparse, _ = pair(cfg, row, root/mode)
        yield 'cubic', '', interpolate(sparse, ref.shape[2], 'cubic')

    evaluate(root, cases, MODES, generate)
