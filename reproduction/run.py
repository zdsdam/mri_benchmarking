"""Train and score models under benchmark IDs, isolated from the pilot and reference runs."""
import json
import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt
from src.data import cohort, first_center, sparse_input
from src.train import train
from src.evaluate import metrics
from src.reconstruct import predict, interpolate
from src.segmentation import segment
from src.smore import smore
from . import ROOT, NETWORKS, SEEDS
from .report import write


def model_path(variant,mode,name,seed):
    # Give each protocol, variant, method, and seed its own checkpoint directory.
    return ROOT/'models'/variant/mode/name/str(seed)


def settings(cfg,variant,seed):
    # A separate namespace prevents accidental mixing of decoder variants.
    opts = dict(cfg,training_seed=seed,cache=str(ROOT/'cache'))
    if variant=='revised':
        opts['decoder_slope'] = .01
    return opts


def fit(cfg,variant,mode,name,seed):
    dest = model_path(variant,mode,name,seed)
    # Protect existing fit artifacts from accidental overwrite.
    if dest.exists():
        raise FileExistsError(f'Preserving previous fit at {dest}')
    train(settings(cfg,variant,seed),ROOT/mode,cfg['steps'],False,NETWORKS[name],destination=dest)


def regions(ref,sid):
    # Measure a fixed physical band from planning labels, independent of SynthSeg.
    result = {}
    for label in ('ventricle','glioma'):
        path = ROOT/'reference'/f'{sid}_{label}.nii.gz'
        if label=='glioma' and not path.exists():
            continue
        img = nib.load(path)
        if img.shape!=ref.shape or not np.allclose(img.affine,ref.affine,atol=1e-4):
            raise ValueError(path)
        mask = img.get_fdata()>0
        # Use physical voxel spacing to form a band on both sides of the ventricular boundary.
        if label=='ventricle':
            spacing = ref.header.get_zooms()
            mask = (distance_transform_edt(mask,sampling=spacing)+distance_transform_edt(~mask,sampling=spacing))<=2.
        result[label] = mask
    return result


def predictions(cfg,mode,variant,names,ref,sid,gpu,seeds=SEEDS):
    # The test HR grid supplies dimensions and alignment only during inference.
    folder = ROOT/mode
    x = sparse_input(ref,folder/'inputs'/f'{sid}.nii.gz')
    for name in names:
        # Produce both deterministic interpolation baselines under E0.
        if name=='E0':
            for kind in ('linear','cubic'):
                yield kind,'',interpolate(x,ref.shape[2],kind)
        # Reuse a per-scan SMORE result only if its settings and grid match the benchmark.
        elif name=='SMORE':
            path = folder/'smore'/f'{sid}.nii.gz'
            if not path.exists():
                smore(folder,sid,ref,cfg['smore_patches'],False,cfg['smore_seed'],gpu)
            info = json.loads((path.parent/sid/'settings.json').read_text())
            image = nib.load(path)
            if (info['patches']!=832000 or info['numpy_seed']!=42 or image.shape!=ref.shape
                    or not np.allclose(image.affine,ref.affine,atol=1e-4)):
                raise ValueError(path)
            yield name,42,image.get_fdata(dtype='f4')
        else:
            # Validate each checkpoint configuration before running inference.
            for seed in seeds:
                dest = model_path(variant,mode,name,seed)
                stats = json.loads((dest/'training.json').read_text())
                if stats['method']!=NETWORKS[name] or stats['config']!=settings(cfg,variant,seed):
                    raise ValueError(dest)
                yield name,seed,predict(x,ref.shape[2],dest/'model.pt',cfg['width'],sid,NETWORKS[name],input_root=folder)


def score(cfg,mode,variant,names,gpu):
    # Keep raw per-seed results, including zero predictions. Publish only complete files.
    cases = [r for r in cohort(cfg).values() if r['split']=='test']
    rows = {name:[] for name in names}
    for index,case in enumerate(cases,1):
        sid = case['subject_id']
        ref = nib.load(ROOT/'data'/case['path'])
        y = ref.get_fdata(dtype='f4')
        # Use the sampling offset to isolate the planes absent from the sparse input.
        missing = np.arange(y.shape[2])%3!=first_center(y.shape[2])
        masks = regions(ref,sid)
        for name,seed,p in predictions(cfg,mode,variant,names,ref,sid,gpu):
            err = abs(y-p)
            for scope,values in metrics(y,p).items():
                row = dict(case=index,variant=variant,method=name,protocol=mode,scope=scope,seed=seed,
                           **values,ventricle='',glioma='')
                # Normalize regional MAE by the reference scan intensity range.
                for label,mask in masks.items():
                    region = mask if scope=='full' else mask & missing
                    row[label] = 100*err[region].mean(dtype='f8')/np.ptp(y)
                rows['E0' if name in ('linear','cubic') else name].append(row)
    # Write one score file per method after the held-out cases finish.
    (ROOT/'scores').mkdir(exist_ok=True)
    for name,results in rows.items():
        write(ROOT/'scores'/f'{variant}_{mode}_{name}.csv',results)


def guidance(cfg,mode):
    # A scan with neither lateral label gets no boundary penalty, as in the frozen study.
    folder = ROOT/mode
    segment(folder,list(cohort(cfg)),allow_empty=True)
    qc = json.loads((folder/'synthseg/qc.json').read_text())
    absent = [s for s,r in qc['cases'].items() if sum(r['counts'])==0]
    (folder/'synthseg/intensity_only.json').write_text(json.dumps(absent))
    print(mode,len(absent),'empty masks')
