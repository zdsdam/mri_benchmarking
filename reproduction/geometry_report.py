"""Replay segmentation agreement with NumPy and case-indexed scores."""
import csv

import numpy as np

from . import BASE, MODES, NETWORKS
from .report import CASES, methods, write

STRUCTURES = {'ventricle': (4, 43), 'thalamus': (10, 49)}
GEOMETRY = tuple(f'{s}_{m}' for s in STRUCTURES for m in ('dice', 'hd95_mm'))


def matched_seeds(method):
    """Return the original fits included in geometric evaluation."""
    if method in NETWORKS:
        return ('42', '43')
    return ('42',) if method == 'SMORE' else ('',)


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def summarize(out, image_paths=(BASE/'scores.csv',), geometry_dir=BASE):
    """Rebuild the image and shape table and the paired and crop analyses."""
    out.mkdir(parents=True, exist_ok=True)
    image_scores = {}
    for path in image_paths:
        for row in read_rows(path):
            if row['variant'] == 'original':
                key = (row['protocol'], row['method'], row['seed'], int(row['case']), row['scope'])
                image_scores[key] = row

    mask_rows = read_rows(geometry_dir/'masks.csv')
    masks = {(r['protocol'], r['method'], r['seed'], int(r['case'])): r for r in mask_rows}
    expected = {(mode, method, seed, case) for mode in MODES for method in methods(mode)
                for seed in matched_seeds(method) for case in CASES}
    if len(mask_rows) != len(masks) or masks.keys() != expected:
        raise ValueError('Incomplete or duplicated geometry scores')

    margins = read_rows(geometry_dir/'crop_margins.csv')
    if sorted(int(r['case']) for r in margins) != list(CASES):
        raise ValueError('Invalid crop-margin roster')
    keep = [int(r['case']) - 1 for r in sorted(margins, key=lambda r: int(r['case']))
            if int(r['ventricle']) > 0]

    keys = ('full_psnr', 'full_ssim', 'missing_psnr', 'missing_ssim', *GEOMETRY)
    precision = (2, 4, 2, 4, 4, 2, 4, 2)
    summary, pairs, sensitivity, tex = [], [], [], []
    selections = np.random.default_rng(42).integers(0, len(CASES), (20000, len(CASES)))
    for mode in MODES:
        arrays = {}
        for method in methods(mode):
            patients = []
            for case in CASES:
                fits = []
                for seed in matched_seeds(method):
                    key = (mode, method, seed, case)
                    values = [float(image_scores[(*key, scope)][metric])
                              for scope in ('full', 'missing') for metric in ('psnr', 'ssim')]
                    fits.append(values + [float(masks[key][metric]) for metric in GEOMETRY])
                patients.append(np.mean(fits, axis=0))
            arrays[method] = np.array(patients)
        for method, array in arrays.items():
            if not np.isfinite(array).all():
                raise ValueError(f'Invalid results for {mode} {method}')
            mean = array.mean(0)
            summary.append(dict(protocol=mode, method=method, **dict(zip(keys, mean))))
            if method != 'E1':
                delta = array - arrays['E1']
                lo, hi = np.percentile(delta[selections].mean(1), (2.5, 97.5), axis=0)
                pairs.extend(dict(protocol=mode, method=method, metric=metric, delta_vs_E1=value,
                                  low=lower, high=upper)
                             for metric, value, lower, upper in zip(keys, delta.mean(0), lo, hi))
            dice, hd95 = array[keep, 4:6].mean(0)
            sensitivity.append(dict(protocol=mode, method=method, n=len(keep), dice=dice, hd95_mm=hd95))
            cells = [mode.title(), method.capitalize() if method.islower() else method]
            tex.append(' & '.join(cells + [f'{x:.{p}f}' for x, p in zip(mean, precision)]) + r' \\')
        tex.append(r'\hline')

    input_masks = read_rows(geometry_dir/'input_masks.csv')
    comparisons = []
    for comparator in ('planning', *MODES):
        rows = [r for r in input_masks if r['versus_hr_synthseg'] == comparator]
        if sorted(int(r['case']) for r in rows) != list(CASES):
            raise ValueError(f'Invalid input-mask roster for {comparator}')
        for metric in ('dice', 'hd95_mm'):
            values = [float(r[metric]) for r in rows]
            q1, median, q3 = np.percentile(values, (25, 50, 75))
            comparisons.append(dict(comparator=comparator, metric=metric, q1=q1, median=median, q3=q3))
    write(out/'geometry_summary.csv', summary)
    write(out/'geometry_paired.csv', pairs)
    write(out/'crop_sensitivity.csv', sensitivity)
    write(out/'input_agreement.csv', comparisons)
    (out/'reconstruction.tex').write_text('\n'.join(tex) + '\n')
