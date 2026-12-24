"""Patient-level reconstruction metrics and matched orthogonal views."""
import csv
from pathlib import Path
import nibabel as nib
import numpy as np
from skimage.metrics import structural_similarity
from matplotlib.figure import Figure
from .data import first_center


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """Use the same HR intensity range for both regions. SSIM is axial."""
    # Require matching arrays and a nonzero HR range shared by both scoring regions.
    if y.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError('Bad prediction')
    peak = float(np.ptp(y))
    if peak <= 0:
        raise ValueError('Constant reference')

    # Reduce X and Y first so the same slice errors can serve both masks.
    error = y-pred
    mse = np.mean(error**2,axis=(0,1),dtype='f8')
    mae = np.mean(abs(error),axis=(0,1),dtype='f8')

    # Transposing XYZ to ZYX lets SSIM process one axial plane at a time.
    ss = np.array([structural_similarity(a,b,data_range=peak)
                   for a,b in zip(y.T,pred.T)])

    # Exclude the measured slice centers from the missing-slice comparison.
    result = {}
    for name,mask in [('full',slice(None)),('missing',np.arange(len(ss))%3 != first_center(len(ss)))]:
        # Score each requested region using the same reference intensity range.
        # Compute PSNR from pooled MSE before converting to decibels.
        m = mse[mask].mean()
        result[name] = dict(psnr=10*np.log10(peak**2/m) if m else np.inf,
                            ssim=ss[mask].mean(),mae=mae[mask].mean())
    return result


def figure(y: np.ndarray, pred: np.ndarray, path: Path) -> None:
    """Central orthogonal sections, with a fixed 10% error scale."""
    # Arrange reference, prediction and error side by side for each anatomical view.
    fig = Figure(figsize=(9,9),layout='constrained')
    axes = fig.subplots(3,3)

    # Take matching center planes in axial, sagittal and coronal order.
    for row,axis in enumerate([2,0,1]):
        a,b = [np.take(v,v.shape[axis]//2,axis=axis).T for v in (y,pred)]

        # Use shared grayscale limits and a narrower error range to reveal small differences.
        for j,img in enumerate([a,b,abs(a-b)]):
            ax = axes[row,j]
            ax.imshow(img,origin='lower',cmap='gray' if j<2 else 'inferno',
                      vmin=0,vmax=y.max()*(.1 if j==2 else 1))
            ax.set_xticks([])
            ax.set_yticks([])
            if not row:
                ax.set_title(['Reference','Prediction','Absolute error'][j])
        axes[row,0].set_ylabel(['Axial','Sagittal','Coronal'][row])
    fig.savefig(path,dpi=100)


def evaluate(folder: Path, cases: dict, methods: list, split: str) -> None:
    """Require complete coverage of the requested methods and split."""
    # Keep validation and held-out reports in separate directories.
    rows = []
    report = folder/split
    report.mkdir(exist_ok=True)
    for method in methods:
        for sid,ref in cases.items():
            # Confirm grid alignment before comparing intensities at corresponding voxels.
            img = nib.load(folder/method/f'{sid}.nii.gz')
            if not np.allclose(img.affine,ref.affine,atol=1e-4):
                raise ValueError('Prediction grid mismatch')

            # Score in native voxel order so the sampling mask still indexes the original Z axis.
            y,p = [v.get_fdata(dtype='f4',caching='unchanged') for v in (ref,img)]
            for region,values in metrics(y,p).items():
                rows.append(dict(method=method,subject=sid,region=region,**values))

            # Reorient both arrays for display only, using the same reference transform.
            orientation = nib.orientations.io_orientation(ref.affine)
            yr, pr = [nib.orientations.apply_orientation(v,orientation) for v in (y,p)]
            figure(yr,pr,report/f'{sid}_{method}.png')

        # Give each patient equal weight regardless of volume depth.
        for region in ('full','missing'):
            group = [r for r in rows if r['method']==method and r['region']==region]
            rows.append(dict(method=method,subject='mean',region=region,
                             **{k:np.mean([r[k] for r in group]) for k in ('psnr','ssim','mae')}))

    # Include method names so subset reports can coexist with the full comparison.
    with (report/('scores_'+'_'.join(methods)+'.csv')).open('w') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
