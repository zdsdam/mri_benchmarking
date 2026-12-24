"""Rebuild the published split from user-supplied TCIA v1 series ZIPs."""
import csv
import json
from collections import defaultdict
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile
import nibabel as nib
import pydicom
from src.data import digest,prepare
from . import BASE, ROOT
from .dicom import read_geometry, convert_series, on_grid
from .report import write


def check(path, expected):
    # Check the converted file against the frozen roster before reusing it.
    if digest(path)!=expected:
        raise ValueError(f'Frozen NIfTI checksum mismatch for {path}')


def series_archives(source, required, destination):
    """Find series ZIPs or stage selected series from an NBIA DICOM download."""
    if not source.is_dir():
        raise ValueError(f'Data directory does not exist: {source}')
    # Use existing archives whenever their filenames match the required series.
    archives = {sha256(p.name.encode()).hexdigest(): p for p in source.rglob('*.zip')}
    missing = required - archives.keys()
    if not missing:
        return archives
    destination.mkdir(parents=True, exist_ok=True)
    # For loose DICOMs, read the series UID from a header in each series directory.
    directories = {p.parent for p in source.rglob('*') if p.suffix.lower() == '.dcm' and p.is_file()}
    staged = {}
    for directory in sorted(directories):
        slices = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == '.dcm')
        header = pydicom.dcmread(slices[0], stop_before_pixels=True, specific_tags=['SeriesInstanceUID'])
        name = f'{header.SeriesInstanceUID}.zip'
        key = sha256(name.encode()).hexdigest()
        if key not in missing:
            continue
        if key in staged:
            raise ValueError(f'Series appears in multiple download folders: {name}')
        staged[key] = (name, slices)
    # Require every missing series before writing archives.
    if missing - staged.keys():
        raise ValueError(f'Missing {len(missing - staged.keys())} series. Download the ReMIND v1 MR and SEG data.')
    for key, (name, slices) in staged.items():
        path = destination / name
        # Write to a temporary path and publish the archive after it closes successfully.
        temporary = path.with_suffix('.tmp')
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as archive:
            for member in slices:
                archive.write(member, member.name)
        temporary.replace(path)
        archives[key] = path
    return archives


def convert(source, root=ROOT, *, subset=False):
    # Match the TCIA release by hashed series filenames, preserving training row order.
    with (BASE/'roster.csv').open() as f:
        roster = list(csv.DictReader(f))
    # Select one frozen case from each split for the small image check.
    if subset:
        roster = [next(row for row in roster if row['split'] == split)
                  for split in ('train', 'validation', 'test')]
    required = {r[k] for r in roster for k in ('source','ventricle','glioma') if r[k]}
    archives = series_archives(source, required, root/'series_archives')
    data = root/'data'
    refs = root/'reference'
    refs.mkdir(parents=True,exist_ok=True)
    rows, splits = [],defaultdict(list)
    for r in roster:
        # Read source identity only from locally supplied DICOM data.
        path = archives[r['source']]
        with ZipFile(path) as z:
            first = next(n for n in z.namelist() if n.lower().endswith('.dcm'))
            mr = pydicom.dcmread(z.open(first),stop_before_pixels=True)
        sid = str(mr.PatientID)
        if len(sid)!=10 or not sid.startswith('ReMIND-') or not sid[7:].isdigit():
            raise ValueError('Unexpected subject identifier')
        splits[r['split']].append(sid[7:])
        # Reuse verified volumes. Convert missing volumes using geometry read from DICOM headers.
        target = data/'hr'/f'{sid}.nii.gz'
        if not target.exists():
            convert_series(path,read_geometry(path,sid,mr.SeriesInstanceUID),target)
        check(target,r['hr'])
        rows.append(dict(subject_id=sid,split=r['split'],path=str(target.relative_to(data)),nifti_sha256=r['hr']))

        # Load only reviewed test labels. No planning masks are used during training.
        for region,label in [('ventricle','Brain ventricle'),('glioma','Glioma')]:
            if not r[region]:
                continue
            out = refs/f'{sid}_{region}.nii.gz'
            if not out.exists():
                with ZipFile(archives[r[region]]) as z:
                    for name in z.namelist():
                        if not name.lower().endswith('.dcm'):
                            continue
                        ds = pydicom.dcmread(z.open(name))
                        if (ds.PatientID==sid and ds.SegmentSequence[0].SegmentLabel==label
                                and ds.FrameOfReferenceUID==mr.FrameOfReferenceUID
                                and ds.StudyInstanceUID==mr.StudyInstanceUID):
                            # Resample the matched SEG onto the MRI grid before verifying its checksum.
                            ref = nib.load(target)
                            roi = on_grid(ds,ref)
                            nib.save(nib.Nifti1Image(roi.astype('u1'),ref.affine),out)
                            break
            check(out,r[region+'_sha'])
    # Build fresh LR inputs and verify hashes against the frozen references.
    cfg = dict(json.loads((BASE/'settings.json').read_text()),data=str(data),**splits)
    write(data/'cohort.csv',rows)
    (data/'cohort_summary.json').write_text(json.dumps({'seed':cfg['seed']}))
    prepare(cfg,root)
    (root/'config.json').write_text(json.dumps(cfg,indent=2))
