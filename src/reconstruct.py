"""Independent classical and learned reconstruction paths."""
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
import torch
from .models.unet3d import UNet
from .anatomy import features
from .train import device
from .data import first_center


def interpolate(x: np.ndarray, depth: int, method: str) -> np.ndarray:
    """Interpolate through plane with constant boundary extension."""
    # Locate observations on the HR grid and repeat endpoints outside their support.
    z = np.arange(x.shape[-1])*3 + first_center(depth)
    target = np.clip(np.arange(depth), z[0], z[-1])

    # Fit each Z column independently using degree one or three.
    spline = make_interp_spline(z,x,k={'linear':1,'cubic':3}[method],axis=-1)
    return spline(target).astype('f4')


@torch.inference_mode()
def predict(x: np.ndarray, depth: int, checkpoint: Path, width: int, sid: str = '', method: str = 'e1', shift: tuple = (), input_root: Path = None) -> np.ndarray:
    """Tile along X with a 16-voxel context halo on both sides."""
    # Load the selected weights on CPU before transferring to the available device.
    dev = device()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    # Preserve compatibility with the original pilot even after changing the default config.
    net = UNet(width, bias='head.bias' in state, channels=state['enc.0.weight'].shape[1],
               decoder_slope=float(state.get('decoder_slope',0.)))
    net.load_state_dict(state)
    net.to(dev).eval()

    # Use one intensity scale for the whole scan to avoid tile-dependent contrast.
    scale = float(x.max())
    # Seed-specific checkpoints share the same protocol-level LR masks.
    root = checkpoint.parent.parent
    if root.name.startswith('seed_'):
        root = root.parent
    x = features(input_root or root, sid, method, x/scale, shift)
    trim = 1 - first_center(depth)
    result = np.empty((*x.shape[:2],depth),dtype='f4')

    # Predict overlapping slabs along Z to control inference memory.
    # Include neighboring voxels so convolutions see context across internal tile edges.
    for i in range(0,len(x),48):
        lo,hi = max(i-16,0),min(i+64,len(x))
        slab = x[lo:hi]
        slab = slab[None] if slab.ndim==3 else np.moveaxis(slab,-1,0)
        tile = torch.from_numpy(np.ascontiguousarray(slab))[None].to(dev)

        # Keep only the central slab, trim unsupported edge positions and restore native intensities.
        y = net(tile)[0,0,i-lo:i-lo+48,:,trim:trim+depth].cpu().numpy()
        result[i:i+48] = y*scale
    return result
