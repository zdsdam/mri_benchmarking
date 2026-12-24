"""Patient-balanced training and fixed validation crops."""
import json
from pathlib import Path
import resource
import time
import numpy as np
import torch
from .models.unet3d import UNet
from .anatomy import features, directional_loss
from .data import cohort, pair, first_center


def device() -> str:
    # Prefer CUDA on a GPU host, then Metal on a Mac, with CPU as the fallback.
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def crop(x: np.ndarray, y: np.ndarray, size: list, rng: np.random.Generator) -> tuple:
    """Sample corresponding blocks, excluding incomplete terminal triplets."""
    # Centered triplets at either endpoint may extend outside the reference.
    h,w,d = size
    trim = 1 - first_center(y.shape[2])
    last = (y.shape[2] + trim) // 3 - d
    i,j,k = rng.integers([0,0,trim], [x.shape[0]-h+1,x.shape[1]-w+1,last+1])

    # Pair each sparse center with one target plane on either side.
    start = 3*k - trim
    return x[i:i+h,j:j+w,k:k+d], y[i:i+h,j:j+w,start:start+3*d]


def train(cfg: dict, folder: Path, steps: int, probe: bool, method: str = 'e1', *, destination: Path = None) -> dict:
    """Select by mean L1 on fixed patches of the validation scans."""
    # Reset model initialization and crop sampling for each independent protocol.
    # Initialization and training draws can vary without changing the locked split or validation patches.
    seed = cfg.get('training_seed',cfg['seed'])
    torch.manual_seed(seed)
    rng = np.random.default_rng(cfg['seed'])
    dev = device()

    # Optimize absolute intensity error over all output slices, including observed positions.
    model = UNet(cfg['width'], bias=cfg.get('bias', True), channels=1 if method in ('e1','loss_only') else 4,
                 decoder_slope=cfg.get('decoder_slope',0.)).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    # Decay only for the longer validation experiments. Keep the pilot reproducible.
    scheduler = None
    if cfg.get('cosine'):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=steps, eta_min=cfg['lr'] * 0.02)
    criterion = torch.nn.L1Loss()

    # Build fixed validation patches and retain only development data for fitting.
    # Keep test patients out of both optimization and checkpoint selection.
    samples = []
    val = []
    for row in cohort(cfg).values():
        if row['split'] == 'test':
            continue
        # Map normalized training volumes from disk to bound RAM on larger cohorts.
        cache = None
        if row['split']=='train' and 'cache' in cfg:
            cache = Path(cfg['cache'])/folder.name/method/row['subject_id']
            cache.mkdir(parents=True,exist_ok=True)
            if (cache/'spacing.json').exists():
                samples.append((np.load(cache/'x.npy',mmap_mode='r'),np.load(cache/'y.npy',mmap_mode='r'),
                                json.loads((cache/'spacing.json').read_text())))
                continue
        ref,x,y = pair(cfg,row,folder)

        # Use the sparse maximum for both arrays so inference can reproduce the scale.
        scale = float(x.max())
        x /= scale
        y /= scale
        # Auxiliary distances accompany training crops only. Validation reads MRI alone.
        head = 'band' if method=='loss_only' and row['split']=='train' else method
        # An empty training segmentation contributes no boundary loss, even on a cache rebuild.
        fallback = folder/'synthseg/intensity_only.json'
        if method=='loss_only' and head=='band' and fallback.exists() and row['subject_id'] in json.loads(fallback.read_text()):
            field = np.ones((*x.shape,4),dtype='f4')
            field[...,0] = x
            x = field
        else:
            x = features(folder,row['subject_id'],head,x)

        # Keep training volumes for random crops but draw validation patches only once.
        if row['split'] == 'train':
            spacing = list(map(float,ref.header.get_zooms()[:3]))
            if cache:
                np.save(cache/'x.npy',x)
                np.save(cache/'y.npy',y)
                (cache/'spacing.json').write_text(json.dumps(spacing))
                x,y = (np.load(cache/name,mmap_mode='r') for name in ('x.npy','y.npy'))
            samples.append((x,y,spacing))
        else:
            val.extend(tuple(v.copy() for v in crop(x,y,cfg['patch'],rng)) for _ in range(8))

    # Crops share a spatial index. Geometry is channels-last until batching.
    def batch(patches: list) -> tuple:
        x,y = (np.stack(t) for t in zip(*patches))
        x = x[:,None] if x.ndim==4 else np.moveaxis(x,-1,1)
        return torch.from_numpy(np.ascontiguousarray(x)).to(dev), torch.from_numpy(y[:,None]).to(dev)

    # Keep the original intensity-only validation criterion for every arm.
    vx,vy = batch(val)
    if 'training_seed' in cfg:
        rng = np.random.default_rng(seed)
        if destination is None:
            folder = folder/f'seed_{seed}'
            folder.mkdir(exist_ok=True)
    # Public runs use benchmark IDs while legacy runs keep their existing checkpoint paths.
    dest = destination or folder/('probe' if probe and method=='e1' else method+'_probe' if probe else method)
    dest.mkdir(exist_ok=True,parents=True)
    stats = dict(method=method, device=dev, steps=steps, config=cfg, validation={})
    best = float('inf')

    # Time the training loop after loading and preparing the volumes.
    interval = cfg.get('interval', max(1,steps//5))
    start = time.perf_counter()
    for step in range(1,steps+1):
        # Draw patients uniformly before choosing locations so larger scans get no extra weight.
        patches, spacing = [], []
        for _ in range(cfg['batch']):
            x, y, voxels = samples[rng.integers(len(samples))]
            patches.append(crop(x,y,cfg['patch'],rng))
            spacing.append(voxels)
        a,b = batch(patches)

        # Clear previous gradients and take one Adam step on the current batch.
        optimizer.zero_grad(set_to_none=True)
        # Never expose the auxiliary distance field to the loss-only network.
        pred = model(a[:,:1] if method=='loss_only' else a)
        loss = criterion(pred,b)
        if method in ('e4','uniform','band','plain_grad','loss_only'):
            mm = torch.from_numpy(np.asarray(spacing,dtype='f4')).to(dev)
            loss = loss + cfg['boundary_weight_mm'] * directional_loss(pred,b,a,mm,'band' if method=='loss_only' else method)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        # Check the first and last updates plus the configured validation cadence.
        if step == 1 or step % interval == 0 or step == steps:
            with torch.no_grad():
                score = criterion(model(vx),vy).item()
            if not np.isfinite(score):
                raise ValueError('Nonfinite validation loss')
            stats['validation'][step] = score

            # Keep optional milestones for convergence audits.
            if cfg.get('snapshots') and step % 1000 == 0:
                torch.save(model.state_dict(), dest/f'step_{step}.pt')

            # Select weights by validation MAE alone, even when training continues.
            if score < best:
                best = score
                stats['best_step'] = step
                torch.save(model.state_dict(),dest/'model.pt')
            print(folder.name, dev, step, score, flush=True)

    # Record loop time and process high-water RSS in platform-native units.
    stats['seconds'] = time.perf_counter()-start
    stats['peak_rss_raw'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (dest/'training.json').write_text(json.dumps(stats,indent=2))
    return stats
