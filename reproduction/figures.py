"""Draw the draft's image illustrations from regenerated thick-slice predictions."""
import json

import nibabel as nib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from src.data import cohort, first_center

from . import ROOT
from .geometry import bilateral, label_path, labels, reconstruction_path


def missing_plane(mask):
    missing = np.arange(mask.shape[2]) % 3 != first_center(mask.shape[2])
    return int(np.argmax(mask.sum(axis=(0, 1)) * missing))


def draw():
    cfg = json.loads((ROOT/'config.json').read_text())
    row = next(row for row in cohort(cfg).values() if row['split'] == 'test')
    ref = nib.load(ROOT/'data'/row['path'])
    hr = ref.get_fdata(dtype='f4')
    geometry = ROOT/'geometry'
    paths = {name: reconstruction_path(geometry, 1, 'thick', name, 42)
             for name in ('E1', 'E2', 'E3', 'E4', 'SMORE')}
    images = {name: nib.load(path).get_fdata(dtype='f4') for name, path in paths.items()}
    figures = ROOT/'figures'
    figures.mkdir(exist_ok=True)

    planning = np.asarray(nib.load(ROOT/'reference'/f"{row['subject_id']}_ventricle.nii.gz").dataobj) > 0
    z = missing_plane(planning)
    i, j = np.rint(np.argwhere(planning[:, :, z].T).mean(0)).astype(int)
    crop = np.s_[max(0, i-62):i+62, max(0, j-62):j+62]
    fig = Figure(figsize=(6.35, 3.48), layout='constrained')
    axes = fig.subplots(2, 5)
    for k, name in enumerate(('Reference', 'E1', 'E3', 'E4', 'SMORE')):
        image = images.get(name, hr)
        axes[0, k].set_title(name, fontsize=10)
        axes[0, k].imshow(image[:, :, z].T[crop], cmap='gray', vmin=0, vmax=.65*hr.max())
        if k:
            error = abs(hr[:, :, z] - image[:, :, z]).T[crop] * 100 / np.ptp(hr)
            scale = axes[1, k].imshow(error, cmap='inferno', vmin=0, vmax=8)
        else:
            axes[1, k].imshow(hr[:, :, z].T[crop], cmap='gray', vmin=0, vmax=.65*hr.max())
            axes[1, k].contour(planning[:, :, z].T[crop], levels=[.5], colors=['#44ece3'], linewidths=.65)
        for ax in axes[:, k]:
            ax.axis('off')
    fig.colorbar(scale, ax=axes[1, 1:], orientation='horizontal', fraction=.16, aspect=45,
                 label='Absolute error (% of reference range)')
    fig.savefig(figures/'Fig2.pdf', dpi=650)

    thalamus = bilateral(labels(geometry/'hr'/'01.nii.gz', ref), (10, 49))
    z = missing_plane(thalamus)
    i, j = np.rint(np.argwhere(thalamus[:, :, z]).mean(0)).astype(int)
    crop = np.s_[max(0, i-38):i+38, max(0, j-32):j+32, z]
    fig = Figure(figsize=(6.35, 1.62))
    fig.subplots_adjust(left=.003, right=.997, bottom=.205, top=.855, wspace=.035)
    colors = ('#38e7ff', '#ffb445')
    for ax, name in zip(fig.subplots(1, 5), ('Reference', 'E1', 'E2', 'E3', 'E4')):
        ax.imshow(images.get(name, hr)[crop].T, cmap='gray', vmin=0, vmax=.65*hr.max())
        ax.contour(thalamus[crop].T, levels=[.5], colors=[colors[0]], linewidths=1)
        if name in paths:
            pred = bilateral(labels(label_path(geometry, paths[name]), ref), (10, 49))
            ax.contour(pred[crop].T, levels=[.5], colors=[colors[1]], linewidths=1,
                       linestyles=[(0, (2, 1.6))])
        ax.set_title(name, fontsize=9, pad=3)
        ax.axis('off')
    fig.legend([Line2D([], [], color=c, lw=1.6, ls=style)
                for c, style in zip(colors, ('solid', 'dashed'))],
               ['Full-resolution SynthSeg', 'Reconstruction SynthSeg'], loc='lower center',
               ncol=2, fontsize=8, frameon=False)
    fig.savefig(figures/'Fig3.pdf', dpi=600)


if __name__ == '__main__':
    draw()
