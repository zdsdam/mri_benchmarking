"""Summarize per-case benchmark scores without MRI data or training libraries."""
import csv
import numpy as np
from . import BASE, MODES, NETWORKS, SEEDS
from .inference import paired, exact_p

METRICS = ('ventricle','mae','psnr','ssim','glioma')
CONTRASTS = [('E2','E1'),('E3','E1'),('E3','E2'),('E4','E1')]
CASES = range(1,21)


def write(path, rows):
    # Use the first record to determine the output column order.
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def methods(mode):
    # SMORE is available for the thick protocol. Interpolation and U-Nets cover both protocols.
    return ['linear','cubic']+(['SMORE'] if mode=='thick' else [])+list(NETWORKS)


def seeds(name):
    # Use an empty seed for deterministic interpolation and the recorded seed for SMORE.
    return SEEDS if name in NETWORKS else ((42,) if name=='SMORE' else ('',))


def load(paths):
    # Reject incomplete, mixed or duplicated runs instead of averaging available seeds.
    data = {}
    for path in paths:
        with path.open() as f:
            for r in csv.DictReader(f):
                key = (r['variant'],r['protocol'],r['scope'],r['method'],r['seed'],int(r['case']))
                if key in data:
                    raise ValueError(f'Duplicate score {key}')
                vals = [float(r[k]) for k in METRICS[:-1]]
                if not np.isfinite(vals).all():
                    raise ValueError(key)
                data[key] = vals+[float(r['glioma']) if r['glioma'] else np.nan]
    # Check protocol, region, method, seed, and case coverage for the original and revised fits.
    expected = {(v,m,s,a,str(t),i) for v in ('original','revised') for m in MODES
                for s in ('full','missing') for a in (methods(m) if v=='original' else ('E2','E3'))
                for t in seeds(a) for i in CASES}
    if set(data)!=expected:
        raise ValueError(f'Invalid roster, e.g. {next(iter(expected.symmetric_difference(data)))}')
    # Require the same planning-annotated tumor subset in every comparison.
    tumor = {k[-1] for k,x in data.items() if np.isfinite(x[-1])}
    if len(tumor)!=10 or any((k[-1] in tumor)!=np.isfinite(x[-1]) for k,x in data.items()):
        raise ValueError('Inconsistent glioma subset')
    return data


def summarize(out, paths=(BASE/'scores.csv',)):
    data = load(paths)
    out.mkdir(parents=True,exist_ok=True)
    means, differences = [], []
    # Keep each patient equally weighted. Revised fits never replace primary results.
    for mode in MODES:
        for scope in ('full','missing'):
            for group in ('42+43','42+43+44','42','43','44','revised'):
                scores = {}
                key = dict(protocol=mode,scope=scope,group=group)
                for name in methods(mode):
                    # Use revised weights only for the two guided models that were refitted.
                    variant = 'revised' if group=='revised' and name in ('E2','E3') else 'original'
                    chosen = group.split('+') if name in NETWORKS and group!='revised' else list(map(str,seeds(name)))
                    values = np.array([[data[variant,mode,scope,name,t,i] for t in chosen] for i in CASES])
                    scores[name] = values.mean(axis=1)
                    means.append(dict(**key,method=name,**dict(zip(METRICS,np.nanmean(scores[name],axis=0)))))
                # Test only the four original three-seed thick-slice band comparisons.
                for a,b in CONTRASTS:
                    for j,metric in enumerate(('ventricle','mae')):
                        delta = scores[a][:,j]-scores[b][:,j]
                        test = (mode,scope,group,j)==('thick','full','42+43+44',0)
                        differences.append(dict(**key,a=a,b=b,metric=metric,**paired(delta,metric),
                                                p=exact_p(delta) if test else '',holm=''))
    # Adjust within the original family of four tests.
    tests = sorted((r for r in differences if r['p']!=''),key=lambda r:r['p'])
    adjusted = 0.
    for rank,row in enumerate(tests):
        adjusted = max(adjusted,min(1.,(len(tests)-rank)*row['p']))
        row['holm'] = adjusted
    write(out/'means.csv', means)
    write(out/'paired.csv', differences)
