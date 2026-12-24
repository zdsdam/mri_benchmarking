"""LR-only ventricular features and an HR-supervised directional gradient loss."""
from pathlib import Path
import json
from .data import digest
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy.ndimage import distance_transform_edt
import torch

GUIDED = ('e2', 'e3', 'e4', 'uniform', 'band')
LATERAL = (4, 43)


def distances(mask: np.ndarray, spacing: tuple, radius: float = 10.) -> np.ndarray:
    """Truncated signed distances on each observed plane, negative inside."""
    # Compute each distance map in-plane because the observations are sparse along Z.
    out = np.empty(mask.shape, dtype='f4')
    for k in range(mask.shape[2]):
        plane = mask[:,:,k].astype(bool)
        # An absent class has no edge. Saturate rather than inventing a boundary.
        if not plane.any() or plane.all():
            out[:,:,k] = -1. if plane.all() else 1.
            continue
        d = distance_transform_edt(~plane, sampling=spacing) - distance_transform_edt(plane, sampling=spacing)
        out[:,:,k] = np.clip(d/radius, -1., 1.)
    return out


def triplets(field: np.ndarray) -> np.ndarray:
    """Interpolate only prior features at offsets -1, 0, +1 from sparse centers."""
    # Repeat the endpoint priors and interpolate one-third of the way toward each neighbor.
    padded = np.pad(field, ((0,0),(0,0),(1,1)), mode='edge')
    before = (2*field + padded[:,:,:-2])/3
    after = (2*field + padded[:,:,2:])/3
    return np.stack((before,field,after),axis=-1).astype('f4')


def translate_mask(mask: np.ndarray, axis: int, offset: int) -> np.ndarray:
    """Move the prior in-plane without wrapping labels across the image."""
    if axis not in (0,1) or abs(offset) >= mask.shape[axis]:
        raise ValueError('Expected an in-plane translation smaller than the field of view')
    # Discard labels shifted outside the grid and fill newly exposed voxels with background.
    moved = np.roll(mask, offset, axis=axis)
    edge = [slice(None)] * 3
    edge[axis] = slice(0,offset) if offset >= 0 else slice(offset,None)
    moved[tuple(edge)] = False
    return moved


def features(folder: Path, sid: str, method: str, x: np.ndarray, shift: tuple = ()) -> np.ndarray:
    """Append three geometry channels to normalized sparse intensities."""
    # Keep inference intensity-only for E1 and the training-only guidance variant.
    if method in ('e1','loss_only'):
        return x
    if method in ('capacity','plain_grad'):
        return np.pad(x[...,None], ((0,0),(0,0),(0,0),(0,3)))
    if method not in GUIDED:
        raise ValueError(method)

    # Sample SynthSeg's 1 mm predictions only at physically acquired slice centers.
    source = folder/'inputs'/f'{sid}.nii.gz'
    mask_path = folder/'synthseg'/f'{sid}_synthseg.nii.gz'
    qc = json.loads((folder/'synthseg/qc.json').read_text())['cases'][sid]
    if digest(source) != qc['source'] or digest(mask_path) != qc['mask']:
        raise ValueError('Stale mask or input. Regenerate SynthSeg features.')
    low, seg = nib.load(source), nib.load(mask_path)
    labels = resample_from_to(seg, (low.shape,low.affine),order=0)
    mask = np.isin(np.asarray(labels.dataobj),LATERAL)
    # Perturb the sparse label map only, before computing signed distances.
    if shift:
        mask = translate_mask(mask, *shift)
    # A verified empty E3/E4 mask carries no boundary. Distances saturate at +10 mm.
    absent = method in ('e3','e4') and not shift and qc.get('counts')==[0,0]
    if (not mask.any() and not absent) or mask.all():
        raise ValueError(f'Check segmentation for {sid}')
    # Use occupancy for the legacy experiment and signed distance for the guided benchmark arms.
    field = mask.astype('f4') if method == 'e2' else distances(mask,low.header.get_zooms()[:2])
    return np.concatenate([x[...,None], triplets(field)], axis=-1)


def directional_loss(pred: torch.Tensor, target: torch.Tensor, inputs: torch.Tensor,
                     spacing: torch.Tensor, mode: str = 'e4') -> torch.Tensor:
    """Weighted normal derivative error in a 2 mm band, excluding patch edges."""
    # Restore signed millimetres and interleave phases on the output grid.
    d = inputs[:,1:4].movedim(1,-1).flatten(-2)*10
    err = (pred-target)[:,0]
    def grad(v: torch.Tensor) -> torch.Tensor:
        # Central differences in the three physical directions for each subject.
        dv = torch.stack([v[:,2:,1:-1,1:-1]-v[:,:-2,1:-1,1:-1],
                          v[:,1:-1,2:,1:-1]-v[:,1:-1,:-2,1:-1],
                          v[:,1:-1,1:-1,2:]-v[:,1:-1,1:-1,:-2]],dim=1)
        return dv/(2*spacing[:,:,None,None,None])

    # Compare the same physical gradient magnitude across uniform and band weighting.
    error_gradient = grad(err)
    if mode in ('uniform','plain_grad'):
        return error_gradient.norm(dim=1).mean()
    if mode not in ('band','e4'):
        raise ValueError(mode)

    # Only penalize directional errors where a valid normal exists.
    g = grad(d)
    length = g.square().sum(1).sqrt()
    weight = (1-d[:,1:-1,1:-1,1:-1].abs()/2).relu()*(length>1e-6)
    # Keep the E4 support but remove the projection onto the estimated normal.
    if mode == 'band':
        return (weight*error_gradient.norm(dim=1)).sum()/weight.sum().clamp_min(1e-6)
    directional = (error_gradient*g).sum(1).abs()/length.clamp_min(1e-6)
    return (weight*directional).sum()/weight.sum().clamp_min(1e-6)
